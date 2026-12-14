"""Application settings and model metadata."""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
BRAND_REFS_DIR = APP_DIR / "brand_refs"          # optional reference screenshots
URL_DATASET_CSV = APP_DIR / "data" / "urls.csv"  # optional real training data
PHISHTANK_DATA_URL = "https://data.phishtank.com/data/online-valid.csv"
TRANCO_DATA_URL = "https://tranco-list.eu/top-1m.csv.zip"
DEFAULT_TRAINING_SAMPLES_PER_CLASS = 20_000

DEFAULT_PRIOR = 0.10        # base rate: share of submitted URLs that are phish
NEUTRAL = 0.5               # "no evidence" probability (log-odds of 0)
HIGH_RISK_THRESHOLD = 0.70
SUSPICIOUS_THRESHOLD = 0.40

# Hugging Face text model. This DistilBERT model was fine-tuned on phishing
# emails/URLs; its labels are LABEL_0 legitimate_email, LABEL_1 phishing_url,
# LABEL_2 legitimate_url, LABEL_3 phishing_url_alt.
TEXT_MODEL_NAME = "cybersectony/phishing-email-detection-distilbert_v2.4.1"
TEXT_MODEL_RISKY_LABELS = {"LABEL_1", "LABEL_3"}
# If you swap the model, labels containing any of these words count as risky.
RISKY_LABEL_HINTS = ("phish", "spam", "malicious", "fraud", "scam")
TEXT_MODEL_WEIGHT = 0.6     # blend: 60% model, 40% keyword heuristic

# Vision: cosine similarity at which a screenshot "looks like" a reference.
GALLERY_MIN_SIMILARITY = 0.70
GALLERY_FULL_SIMILARITY = 0.95

# External APIs
PHISHTANK_ENDPOINT = "https://checkurl.phishtank.com/checkurl/"
URLSCAN_SUBMIT = "https://urlscan.io/api/v1/scan/"
URLSCAN_RESULT = "https://urlscan.io/api/v1/result/{uuid}/"
URLSCAN_SCREENSHOT = "https://urlscan.io/screenshots/{uuid}.png"
URLSCAN_DOM = "https://urlscan.io/dom/{uuid}/"
URLSCAN_MAX_WAIT_S = 180
HTTP_TIMEOUT_S = 15

# Known brands: official domains, keywords to look for, and signature colours.
BRANDS: dict[str, dict] = {
    "paypal": {"domains": ["paypal.com", "paypal.me", "paypalobjects.com"],
               "keywords": ["paypal"],
               "colors": ["#003087", "#009cde", "#012169"]},
    "microsoft": {"domains": ["microsoft.com", "live.com", "office.com",
                              "microsoftonline.com", "outlook.com", "office365.com"],
                  "keywords": ["microsoft", "office365", "office 365", "outlook", "onedrive"],
                  "colors": ["#f25022", "#7fba00", "#00a4ef", "#ffb900", "#0067b8"]},
    "google": {"domains": ["google.com", "gmail.com", "youtube.com", "googleusercontent.com"],
               "keywords": ["google", "gmail"],
               "colors": ["#4285f4", "#ea4335", "#fbbc05", "#34a853"]},
    "apple": {"domains": ["apple.com", "icloud.com"],
              "keywords": ["apple id", "appleid", "icloud"],
              "colors": []},
    "amazon": {"domains": ["amazon.com", "amazon.co.uk", "amazon.de", "amazon.in",
                           "amazonaws.com"],
               "keywords": ["amazon"],
               "colors": ["#ff9900", "#232f3e"]},
    "netflix": {"domains": ["netflix.com"], "keywords": ["netflix"],
                "colors": ["#e50914"]},
    "facebook": {"domains": ["facebook.com", "fb.com", "meta.com"],
                 "keywords": ["facebook"], "colors": ["#1877f2"]},
    "instagram": {"domains": ["instagram.com"], "keywords": ["instagram"],
                  "colors": ["#e1306c", "#833ab4"]},
    "linkedin": {"domains": ["linkedin.com"], "keywords": ["linkedin"],
                 "colors": ["#0a66c2"]},
    "chase": {"domains": ["chase.com", "jpmorganchase.com"], "keywords": ["chase bank", "jpmorgan"],
              "colors": ["#117aca"]},
    "bankofamerica": {"domains": ["bankofamerica.com", "bofa.com"],
                      "keywords": ["bank of america", "bankofamerica"],
                      "colors": ["#e31837", "#012169"]},
    "wellsfargo": {"domains": ["wellsfargo.com"], "keywords": ["wells fargo", "wellsfargo"],
                   "colors": ["#d71e28", "#ffcd41"]},
    "dhl": {"domains": ["dhl.com"], "keywords": ["dhl"], "colors": ["#ffcc00", "#d40511"]},
}

SUSPICIOUS_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "info", "live", "online",
                   "site", "click", "link", "buzz", "rest", "icu", "work", "support", "shop"}
SUSPICIOUS_URL_WORDS = ["secure", "verify", "login", "signin", "update", "account", "confirm",
                        "banking", "suspend", "unlock", "wallet", "billing", "auth", "webscr",
                        "password", "validate", "recovery"]

# Social-engineering cues for the text heuristic: (regex, explanation, weight).
URGENCY_PATTERNS: list[tuple[str, str, float]] = [
    (r"verify (your )?(account|identity|login|information)", "asks you to verify your account", 0.6),
    (r"confirm (your )?(identity|account|details|password)", "asks you to confirm personal details", 0.6),
    (r"(account|access) (has been |was |is )?(suspended|locked|limited|disabled|restricted)",
     "claims your account is suspended/locked", 0.7),
    (r"unusual (sign-?in |login )?activity|suspicious activity", "warns about 'unusual activity'", 0.5),
    (r"within (24|48|72) hours|immediately|urgent|act now|right away", "creates time pressure", 0.5),
    (r"update (your )?(payment|billing|card)", "requests payment/billing update", 0.6),
    (r"(social security|ssn|credit card number|cvv|pin code)", "requests highly sensitive data", 0.8),
    (r"click (here|the link|below)", "pushes you to click a link", 0.3),
    (r"(enter|re-?enter) (your )?password", "asks you to enter your password", 0.4),
    (r"(prize|winner|congratulations|gift card|you have won)", "uses prize/reward bait", 0.5),
]


# How much a PhishTank result shifts the fused score (0.5 = no effect).
PHISHTANK_EVIDENCE = {"verified_phish": 0.99, "in_database": 0.75,
                      "not_found": NEUTRAL, "unavailable": NEUTRAL, "skipped": NEUTRAL}

