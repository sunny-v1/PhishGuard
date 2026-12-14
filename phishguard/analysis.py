"""URL, visual, and text analysis tracks and score fusion."""

from __future__ import annotations

import ipaddress
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

try:
    import torch
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except Exception:  # noqa: BLE001 - any import failure means "no torch"
    TORCH_AVAILABLE = False

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except Exception:  # noqa: BLE001
    TRANSFORMERS_AVAILABLE = False

from .config import (
    BRAND_REFS_DIR, BRANDS, DEFAULT_PRIOR, GALLERY_FULL_SIMILARITY,
    GALLERY_MIN_SIMILARITY, NEUTRAL, PHISHTANK_EVIDENCE, RISKY_LABEL_HINTS,
    SUSPICIOUS_TLDS, SUSPICIOUS_URL_WORDS, TEXT_MODEL_NAME,
    TEXT_MODEL_RISKY_LABELS, TEXT_MODEL_WEIGHT, URL_DATASET_CSV,
    URGENCY_PATTERNS,
)

@dataclass
class TrackResult:
    """Output of one analysis track."""
    name: str
    probability: float = NEUTRAL          # P(phishing) from this modality
    available: bool = False               # False -> neutral placeholder only
    flags: list[str] = field(default_factory=list)
    note: str = ""                        # short human-readable explanation
    brand: str | None = None              # vision track: detected brand


@dataclass
class Report:
    """Everything the dashboard needs to render one analysis."""
    url: str | None
    tracks: dict[str, TrackResult]
    posterior: float
    prior: float
    phishtank: dict
    image: Image.Image | None = None
    image_source: str = ""
    sandbox_report_url: str | None = None
    urlscan_flags: list[str] = field(default_factory=list)
    fallback_message: str | None = None


def logit(p: np.ndarray | float) -> np.ndarray | float:
    """Log-odds: log(p / (1 - p)). Caller must clip p away from 0 and 1."""
    return np.log(p) - np.log1p(-p)


def validate_url(raw: str) -> tuple[bool, str, str]:
    """Check that `raw` looks like a web URL.

    Returns (ok, normalised_url, error_message). A missing scheme is
    treated as http:// so 'evil.xyz/login' is accepted.
    """
    raw = (raw or "").strip()
    if not raw:
        return False, "", "Please paste a URL."
    if " " in raw:
        return False, "", "URLs cannot contain spaces."
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "http://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        return False, "", "Only http:// and https:// URLs are supported."
    host = parsed.hostname or ""
    if "." not in host and not _is_ip(host):
        return False, "", "That does not look like a valid domain name."
    return True, raw, ""


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def registered_domain(host: str) -> str:
    """Approximate the registrable domain (e.g. 'login.paypal.co.uk' -> 'paypal.co.uk').

    A simple rule instead of the full Public Suffix List: keep the last two
    labels, or three when the second-to-last is a generic SLD like 'co'.
    """
    parts = host.lower().strip(".").split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net", "ac", "gov", "edu"} \
            and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def is_official_domain(host: str, brand: str) -> bool:
    """True if `host` is (a subdomain of) one of the brand's official domains."""
    host = host.lower()
    return any(host == d or host.endswith("." + d) for d in BRANDS[brand]["domains"])


def brands_in_host(host: str) -> list[str]:
    """Brands whose keyword appears in the hostname.

    Long keywords (6+ chars, e.g. 'paypal') match anywhere, so 'paypalsecure'
    is caught. Short ones (e.g. 'chase', 'dhl') must be a whole label or
    hyphen-separated token, so 'purchase.com' is not mistaken for Chase.
    """
    host = host.lower()
    compact = re.sub(r"[.\-]", "", host)
    tokens = set(re.split(r"[.\-]", host))
    found = []
    for brand, info in BRANDS.items():
        for kw in (k.replace(" ", "") for k in info["keywords"] + [brand]):
            if (len(kw) >= 6 and kw in compact) or kw in tokens:
                found.append(brand)
                break
    return found


def brands_in_text(text: str) -> list[str]:
    """Brands mentioned by name in free text."""
    low = (text or "").lower()
    return [b for b, info in BRANDS.items()
            if any(re.search(r"\b" + re.escape(k) + r"\b", low) for k in info["keywords"])]


# =============================================================================
# Track 1 - URL lexical features + Random Forest
# =============================================================================

URL_FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "num_dots", "num_hyphens",
    "num_digits", "has_at_symbol", "uses_https", "is_ip_host", "num_subdomains",
    "suspicious_tld", "brand_in_unofficial_domain", "suspicious_word_count",
    "host_entropy", "num_query_params",
]


def extract_url_features(url: str) -> dict[str, float]:
    """Turn a URL into the 15 numeric lexical features the classifier uses."""
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = (parsed.hostname or "").lower()
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    low_url = url.lower()

    # Shannon entropy of the hostname: random-looking hosts score high.
    if host:
        counts = np.array([host.count(c) for c in set(host)], dtype=float)
        probs = counts / counts.sum()
        entropy = float(-(probs * np.log2(probs)).sum())
    else:
        entropy = 0.0

    unofficial_brand = any(not is_official_domain(host, b) for b in brands_in_host(host))

    return {
        "url_length": len(url),
        "host_length": len(host),
        "path_length": len(parsed.path),
        "num_dots": url.count("."),
        "num_hyphens": host.count("-"),
        "num_digits": sum(ch.isdigit() for ch in url),
        "has_at_symbol": float("@" in url),
        "uses_https": float(parsed.scheme == "https"),
        "is_ip_host": float(_is_ip(host)),
        "num_subdomains": max(0, host.count(".") - 1),
        "suspicious_tld": float(tld in SUSPICIOUS_TLDS),
        "brand_in_unofficial_domain": float(unofficial_brand),
        "suspicious_word_count": sum(w in low_url for w in SUSPICIOUS_URL_WORDS),
        "host_entropy": entropy,
        "num_query_params": len(parse_qs(parsed.query)),
    }


def _synthetic_url_dataset(n_per_class: int = 2000, seed: int = 7) -> tuple[list[str], list[int]]:
    """Generate a labelled toy dataset of benign and phishing-style URLs.

    This lets the Random Forest work out of the box with no downloads. To train
    with PhishTank and Tranco data, run
    `python -m phishguard.prepare_training_data`.
    """
    rng = np.random.default_rng(seed)
    pick = lambda seq: seq[rng.integers(len(seq))]  # noqa: E731 - tiny helper

    benign_domains = ["google.com", "wikipedia.org", "github.com", "paypal.com", "amazon.com",
                      "microsoft.com", "nytimes.com", "bbc.co.uk", "stackoverflow.com",
                      "reddit.com", "apple.com", "netflix.com", "linkedin.com", "chase.com",
                      "python.org", "medium.com", "weather.gov", "harvard.edu", "spotify.com",
                      "dropbox.com", "zoom.us", "adobe.com", "ebay.com", "yahoo.com", "cnn.com"]
    benign_words = ["account", "help", "docs", "news", "about", "products", "search", "blog",
                    "support", "pricing", "login", "settings", "article", "store", "careers",
                    "guide", "faq", "en-us", "2024"]
    brands = list(BRANDS)
    letters = list("abcdefghijklmnopqrstuvwxyz0123456789")

    def benign() -> str:
        scheme = "https" if rng.random() < 0.9 else "http"
        sub = pick(["", "www.", "www.", "docs.", "mail.", "shop.", "en."])
        path = "/".join(pick(benign_words) for _ in range(rng.integers(0, 4)))
        query = f"?id={rng.integers(1, 9999)}&ref=home" if rng.random() < 0.2 else ""
        return f"{scheme}://{sub}{pick(benign_domains)}/{path}{query}"

    def phish() -> str:
        scheme = "http" if rng.random() < 0.6 else "https"
        brand, w1, w2 = pick(brands), pick(SUSPICIOUS_URL_WORDS), pick(SUSPICIOUS_URL_WORDS)
        tld = pick(sorted(SUSPICIOUS_TLDS)) if rng.random() < 0.7 else pick(["com", "net", "org"])
        rand = "".join(pick(letters) for _ in range(rng.integers(6, 14)))
        tactic = rng.integers(6)
        if tactic == 0:    # brand-word-word.xyz
            host = f"{brand}-{w1}-{w2}.{tld}"
        elif tactic == 1:  # paypal.com.verify-login.info
            host = f"{brand}.com.{w1}-{w2}.{tld}"
        elif tactic == 2:  # raw IP address
            host = ".".join(str(rng.integers(1, 255)) for _ in range(4))
        elif tactic == 3:  # user@host trick
            host = f"{brand}.com@{rand}.{tld}"
        elif tactic == 4:  # typosquat
            host = f"{brand.replace('a', '4').replace('o', '0').replace('l', '1')}.{tld}"
        else:              # random-looking host
            host = f"{w1}.{rand}.{tld}"
        path = "/".join([w1, w2, pick(["index.php", "auth", "signin.html", "webscr", ""])])
        query = f"?session={''.join(pick(letters) for _ in range(24))}" if rng.random() < 0.4 else ""
        return f"{scheme}://{host}/{path}{query}"

    urls = [benign() for _ in range(n_per_class)] + [phish() for _ in range(n_per_class)]
    labels = [0] * n_per_class + [1] * n_per_class
    # Flip 3% of labels so the model is not unrealistically over-confident.
    labels = [1 - y if rng.random() < 0.03 else y for y in labels]
    return urls, labels


@st.cache_resource(show_spinner=False)
def load_url_model() -> tuple[RandomForestClassifier, str]:
    """Train (once per process) the Random Forest used by the URL track."""
    if URL_DATASET_CSV.exists():
        df = pd.read_csv(URL_DATASET_CSV)
        urls, labels = df["url"].astype(str).tolist(), df["label"].astype(int).tolist()
        source = f"trained on {len(urls):,} URLs from {URL_DATASET_CSV.name}"
    else:
        urls, labels = _synthetic_url_dataset()
        source = ("trained on built-in synthetic URLs (run "
                  "python -m phishguard.prepare_training_data to use PhishTank + Tranco)")

    X = pd.DataFrame([extract_url_features(u) for u in urls])[URL_FEATURE_NAMES]
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=0, n_jobs=-1)
    model.fit(X, labels)
    return model, f"Random Forest {source}"


def score_url(url: str | None, model: RandomForestClassifier) -> TrackResult:
    """Track 1: probability of phishing from the URL string alone."""
    result = TrackResult(name="URL")
    if not url:
        result.note = "No URL supplied - neutral."
        return result

    feats = extract_url_features(url)
    X = pd.DataFrame([feats])[URL_FEATURE_NAMES]
    result.probability = float(model.predict_proba(X)[0][1])
    result.available = True
    result.note = "Random Forest over 15 lexical features."

    # Human-readable red flags derived from the same features.
    host = (urlparse(url).hostname or "").lower()
    for brand in brands_in_host(host):
        if not is_official_domain(host, brand):
            result.flags.append(f"Brand keyword '{brand}' found in non-official domain "
                                f"'{registered_domain(host)}'")
    if feats["has_at_symbol"]:
        result.flags.append("URL contains '@' - text before it is ignored by browsers")
    if feats["is_ip_host"]:
        result.flags.append("URL uses a raw IP address instead of a domain name")
    if not feats["uses_https"]:
        result.flags.append("Connection is not encrypted (http, not https)")
    if feats["suspicious_tld"]:
        result.flags.append(f"Top-level domain '.{host.rsplit('.', 1)[-1]}' is often abused")
    if feats["num_hyphens"] >= 2:
        result.flags.append(f"Domain has {int(feats['num_hyphens'])} hyphens (keyword stuffing)")
    if feats["num_subdomains"] >= 3:
        result.flags.append(f"Unusually deep subdomain chain ({int(feats['num_subdomains'])} levels)")
    if feats["suspicious_word_count"] >= 2:
        words = [w for w in SUSPICIOUS_URL_WORDS if w in url.lower()]
        result.flags.append("Credential-themed words in URL: " + ", ".join(words))
    if feats["url_length"] > 100:
        result.flags.append(f"Very long URL ({int(feats['url_length'])} characters)")
    return result


# =============================================================================
# Track 2 - Visual brand impersonation (MobileNetV3 + brand colours)
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_vision_model() -> tuple[dict | None, str]:
    """Load MobileNetV3-Small (ImageNet weights) as an image feature extractor."""
    if not TORCH_AVAILABLE:
        return None, "PyTorch/torchvision not installed - colour heuristic only."
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights).eval()
    except Exception as exc:  # noqa: BLE001 - e.g. no internet on first run
        return None, f"MobileNetV3 weights unavailable ({type(exc).__name__}) - colour heuristic only."
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),  # screenshot -> 224x224 as the CNN expects
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return {"model": model, "preprocess": preprocess}, "MobileNetV3-Small feature extractor"


def embed_image(bundle: dict, image: Image.Image) -> np.ndarray:
    """Return an L2-normalised 576-d embedding of the image."""
    tensor = bundle["preprocess"](image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        pooled = bundle["model"].avgpool(bundle["model"].features(tensor)).flatten(1)
    vec = pooled[0].numpy()
    return vec / (np.linalg.norm(vec) + 1e-9)


def _gallery_signature() -> str:
    """Fingerprint of brand_refs/ so the gallery cache refreshes when files change."""
    if not BRAND_REFS_DIR.exists():
        return ""
    files = sorted(p for p in BRAND_REFS_DIR.glob("*/*")
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    return "|".join(f"{p}:{p.stat().st_mtime_ns}" for p in files)


@st.cache_resource(show_spinner=False)
def load_brand_gallery(signature: str, _bundle: dict | None) -> dict[str, np.ndarray]:
    """Embed every reference screenshot in brand_refs/<brand>/*.png.

    `signature` is only used as the cache key; `_bundle` is excluded from
    hashing by its leading underscore.
    """
    gallery: dict[str, np.ndarray] = {}
    if not signature or _bundle is None:
        return gallery
    for brand_dir in sorted(p for p in BRAND_REFS_DIR.iterdir() if p.is_dir()):
        vecs = []
        for img_path in brand_dir.iterdir():
            if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                try:
                    vecs.append(embed_image(_bundle, Image.open(img_path)))
                except Exception:  # noqa: BLE001 - skip unreadable images
                    continue
        if vecs:
            gallery[brand_dir.name.lower()] = np.stack(vecs)
    return gallery


def _hex_to_rgb(hex_color: str) -> np.ndarray:
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def brand_color_coverage(image: Image.Image) -> dict[str, float]:
    """Fraction of the screenshot's pixels close to each brand's signature colours."""
    pixels = np.asarray(image.convert("RGB").resize((128, 128)), dtype=float).reshape(-1, 3)
    # Ignore near-white, near-black and grey pixels: they say nothing about brand.
    colourful = (pixels.max(axis=1) - pixels.min(axis=1)) > 30
    pixels = pixels[colourful]
    total = 128 * 128
    coverage = {}
    for brand, info in BRANDS.items():
        if not info["colors"] or len(pixels) == 0:
            continue
        palette = np.stack([_hex_to_rgb(c) for c in info["colors"]])
        dists = np.linalg.norm(pixels[:, None, :] - palette[None, :, :], axis=2)
        coverage[brand] = float((dists.min(axis=1) < 45).sum() / total)
    return coverage


def score_vision(image: Image.Image | None, url: str | None, page_text: str,
                 bundle: dict | None, gallery: dict[str, np.ndarray]) -> TrackResult:
    """Track 2: does the page *look like* a known brand on a domain it doesn't own?

    Step 1 - which brand does it resemble, and how confidently (0..1)?
             a) MobileNet embedding vs. reference screenshots (if any), else
             b) signature-colour coverage, restricted to brands the page or
                URL actually mentions (colours alone are ambiguous).
    Step 2 - compare with the domain: look-alike + unofficial domain = high risk;
             look-alike + official domain = low risk; no look-alike = neutral.
    """
    result = TrackResult(name="Vision")
    if image is None:
        result.note = "No screenshot available - neutral."
        return result
    result.available = True

    brand, confidence, method = None, 0.0, ""

    # (a) Reference-gallery similarity.
    if bundle is not None and gallery:
        query = embed_image(bundle, image)
        best_brand, best_sim = max(((b, float((vecs @ query).max())) for b, vecs in gallery.items()),
                                   key=lambda item: item[1])
        if best_sim >= GALLERY_MIN_SIMILARITY:
            brand, method = best_brand, f"{best_sim:.0%} similar to reference screenshots"
            confidence = min(1.0, (best_sim - GALLERY_MIN_SIMILARITY)
                             / (GALLERY_FULL_SIMILARITY - GALLERY_MIN_SIMILARITY))

    # (b) Colour heuristic, only for brands named in the URL or page text.
    if brand is None:
        host = (urlparse(url).hostname or "") if url else ""
        mentioned = set(brands_in_text(page_text)) | set(brands_in_host(host))
        coverage = brand_color_coverage(image)
        candidates = {b: c for b, c in coverage.items() if b in mentioned and c >= 0.03}
        if candidates:
            brand = max(candidates, key=candidates.get)
            # Colour evidence is weaker than embeddings: cap confidence at 0.7.
            confidence = min(0.7, 0.3 + candidates[brand] / 0.15 * 0.4)
            method = f"{candidates[brand]:.0%} of the page uses {brand} brand colours"

    if brand is None:
        result.note = ("No known brand look-alike detected."
                       + ("" if gallery else " Add reference screenshots to brand_refs/ "
                          "for stronger visual matching."))
        return result

    result.brand = brand
    host = (urlparse(url).hostname or "") if url else ""
    if not host:
        result.probability = NEUTRAL + 0.30 * confidence
        result.note = f"Looks like {brand} ({method}); domain unknown."
        result.flags.append(f"Page visually resembles {brand.title()} - "
                            "check the real domain before trusting it")
    elif is_official_domain(host, brand):
        result.probability = NEUTRAL - 0.40 * confidence
        result.note = f"Looks like {brand} and is hosted on an official {brand} domain."
    else:
        result.probability = NEUTRAL + 0.48 * confidence
        result.note = f"Looks like {brand} ({method}) but domain is '{registered_domain(host)}'."
        result.flags.append(f"Visual brand impersonation: page mimics {brand.title()} "
                            f"but is hosted on '{registered_domain(host)}'")
    return result


# =============================================================================
# Track 3 - Social-engineering text (DistilBERT + urgency cues)
# =============================================================================

@st.cache_resource(show_spinner=False)
def load_text_model():
    """Load the Hugging Face DistilBERT text-classification pipeline."""
    if not TRANSFORMERS_AVAILABLE:
        return None, "transformers not installed - keyword heuristic only."
    try:
        device = 0 if TORCH_AVAILABLE and torch.cuda.is_available() else -1
        clf = hf_pipeline("text-classification", model=TEXT_MODEL_NAME, top_k=None, device=device)
        return clf, f"DistilBERT ({TEXT_MODEL_NAME})"
    except Exception as exc:  # noqa: BLE001 - offline, disk full, etc.
        return None, f"DistilBERT unavailable ({type(exc).__name__}) - keyword heuristic only."


def _model_phish_probability(clf, text: str) -> float:
    """Sum the probabilities of all 'risky' labels the model outputs."""
    scores = clf(text, truncation=True, max_length=512)
    if scores and isinstance(scores[0], list):  # some versions nest one level deeper
        scores = scores[0]
    risky = 0.0
    for item in scores:
        label = str(item["label"])
        if label in TEXT_MODEL_RISKY_LABELS or any(h in label.lower() for h in RISKY_LABEL_HINTS):
            risky += float(item["score"])
    return min(1.0, risky)


def score_text(title: str, body: str, clf) -> TrackResult:
    """Track 3: probability of phishing from the page title + visible text."""
    result = TrackResult(name="Text")
    text = f"{title or ''}\n{body or ''}".strip()
    if len(text) < 5:
        result.note = "No page text available - neutral."
        return result
    result.available = True

    # Keyword heuristic: each matched cue adds weight; squash into 0.1..0.95.
    low = text.lower()
    weight = 0.0
    for pattern, explanation, w in URGENCY_PATTERNS:
        if re.search(pattern, low):
            weight += w
            result.flags.append(f"Social-engineering cue: {explanation}")
    heuristic = 0.10 + 0.85 * (1 - math.exp(-weight))

    if clf is not None:
        try:
            model_p = _model_phish_probability(clf, text[:4000])
            result.probability = TEXT_MODEL_WEIGHT * model_p + (1 - TEXT_MODEL_WEIGHT) * heuristic
            result.note = f"DistilBERT {model_p:.0%}, urgency cues {heuristic:.0%}."
            return result
        except Exception:  # noqa: BLE001 - fall through to heuristic
            pass
    result.probability = heuristic
    result.note = f"Keyword heuristic only ({len(result.flags)} cues found)."
    return result


# =============================================================================
# Bayesian log-odds fusion
# =============================================================================

def bayesian_fusion(probabilities, prior: float = DEFAULT_PRIOR,
                    weights=None, eps: float = 1e-4) -> float:
    """Combine independent per-modality probabilities into one posterior.

    Each P_i is read as evidence relative to a neutral 0.5, so its log-odds
    logit(P_i) acts as a log-likelihood ratio. Assuming the modalities are
    conditionally independent (naive Bayes):

        logit(posterior) = logit(prior) + sum_i  w_i * logit(P_i)

    Properties:
      * P_i = 0.5 adds nothing, so missing modalities are passed as 0.5.
      * 0.0 / 1.0 are clipped to [eps, 1 - eps] so log-odds stay finite.
      * NaN entries are ignored.

    Example: prior 0.10, P = (0.85, 0.92, 0.78)  ->  posterior ~ 0.963.
    """
    p = np.asarray(probabilities, dtype=float)
    w = np.ones_like(p) if weights is None else np.asarray(weights, dtype=float)
    keep = ~np.isnan(p)
    p, w = np.clip(p[keep], eps, 1 - eps), w[keep]
    prior = float(np.clip(prior, eps, 1 - eps))

    posterior_logit = logit(prior) + float(np.sum(w * logit(p)))
    posterior_logit = float(np.clip(posterior_logit, -50, 50))  # avoid exp overflow
    return 1.0 / (1.0 + math.exp(-posterior_logit))


# =============================================================================
# Orchestration
# =============================================================================

def analyze(url: str | None, image: Image.Image | None, title: str, body: str,
            phishtank: dict, prior: float, models_: dict) -> Report:
    """Run the three tracks in parallel and fuse them into a Report."""
    page_text = f"{title}\n{body}"
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_url = pool.submit(score_url, url, models_["url"])
        f_vis = pool.submit(score_vision, image, url, page_text,
                            models_["vision"], models_["gallery"])
        f_txt = pool.submit(score_text, title, body, models_["text"])
        tracks = {"URL": f_url.result(), "Vision": f_vis.result(), "Text": f_txt.result()}

    evidence = [t.probability for t in tracks.values()]
    evidence.append(PHISHTANK_EVIDENCE.get(phishtank["status"], NEUTRAL))
    return Report(url=url, tracks=tracks, prior=prior, phishtank=phishtank,
                  posterior=bayesian_fusion(evidence, prior=prior), image=image)


