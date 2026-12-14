"""Streamlit page layout and user-input workflow."""

from __future__ import annotations

from urllib.parse import urlparse

import streamlit as st
from PIL import Image

from .analysis import (
    analyze, load_brand_gallery, load_text_model, load_url_model,
    load_vision_model, _gallery_signature, validate_url,
)
from .config import DEFAULT_PRIOR
from .dashboard import render_more_information, render_report
from .scanning import ScanUnavailable, check_phishtank, urlscan_scan
from .secrets import get_secret

# =============================================================================
# Streamlit app
# =============================================================================

def main() -> None:
    st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="wide")
    with st.container(border=True):
        st.title("🛡️ PhishGuard")
        st.caption("A threat-triage workspace for suspicious links. Review reputation, "
                   "sandbox evidence, and independent URL, visual, and text signals.")

    # Load all models once per process (cached across reruns and sessions).
    with st.spinner("Loading models (first run downloads ~300 MB)..."):
        url_model, url_note = load_url_model()
        vision_bundle, vision_note = load_vision_model()
        text_clf, text_note = load_text_model()
        gallery = load_brand_gallery(_gallery_signature(), vision_bundle)
    models_ = {"url": url_model, "vision": vision_bundle, "text": text_clf, "gallery": gallery}

    urlscan_key = get_secret("URLSCAN_API_KEY")
    phishtank_key = get_secret("PHISHTANK_APP_KEY")
    status_info = {
        "URL model": url_note,
        "Vision model": f"{vision_note}; {len(gallery)} reference brand(s)",
        "Text model": text_note,
        "urlscan.io": ("API key configured" if urlscan_key
                       else "No API key; use Manual Upload for screenshot and page text"),
        "PhishTank": ("App key configured" if phishtank_key
                      else "Keyless lookups are rate-limited"),
    }
    with st.sidebar:
        st.header("Settings")
        prior = st.slider("Base-rate prior (share of links that are phishing)",
                          0.01, 0.50, DEFAULT_PRIOR, 0.01, format="%.2f")
        st.caption("Submitted URLs are sent to PhishTank and, when configured, urlscan.io. "
                   "PhishGuard does not open suspicious sites directly.")

    tab_url, tab_manual = st.tabs(["🔗 Analyze URL", "📤 Manual Upload"])

    # --- Tab 1: URL -> PhishTank + urlscan.io sandbox -------------------------
    with tab_url:
        with st.form("url_form"):
            raw_url = st.text_input("Suspicious URL",
                                    placeholder="http://paypal-secure-login-verify.xyz/auth")
            submitted = st.form_submit_button("Analyze Website", type="primary")
        if submitted:
            ok, url, error = validate_url(raw_url)
            if not ok:
                st.error(error)
            else:
                with st.spinner("Checking PhishTank community database..."):
                    phishtank = check_phishtank(url)

                scan, fallback = None, None
                if urlscan_key:
                    with st.spinner("Safely scanning URL in remote sandbox... (may take up to 3 min)"):
                        try:
                            scan = urlscan_scan(url, urlscan_key)
                        except ScanUnavailable as exc:
                            fallback = str(exc)
                else:
                    fallback = "No urlscan.io API key configured (see README)."

                with st.spinner("Running URL, vision and text models..."):
                    report = analyze(url, scan["image"] if scan else None,
                                     scan["title"] if scan else "", scan["text"] if scan else "",
                                     phishtank, prior, models_)
                report.fallback_message = fallback
                if scan:
                    report.image_source = "Rendered remotely by the urlscan.io sandbox"
                    report.sandbox_report_url = scan["report_url"]
                    if scan["malicious"]:
                        report.urlscan_flags.append("urlscan.io classified the page as malicious")
                    final_host = urlparse(scan.get("final_url") or url).hostname or ""
                    if final_host and final_host != urlparse(url).hostname:
                        report.urlscan_flags.append(f"Page redirected to a different host: {final_host}")
                st.session_state["report"] = report

    # --- Tab 2: manual screenshot + text ------------------------------------
    with tab_manual:
        st.markdown("Use this if the sandbox is unavailable or you only have a screenshot / email.")
        with st.form("manual_form"):
            upload = st.file_uploader("Screenshot of the page", type=["png", "jpg", "jpeg", "webp"])
            title = st.text_input("Page title (optional)")
            body = st.text_area("Page or email text", height=150,
                                placeholder="Your account has been suspended. Verify your login "
                                            "within 24 hours...")
            manual_url = st.text_input("URL (optional - enables URL and domain checks)")
            manual_submit = st.form_submit_button("Analyze Upload", type="primary")
        if manual_submit:
            url = None
            if manual_url.strip():
                ok, url, error = validate_url(manual_url)
                if not ok:
                    st.error(error)
                    st.stop()
            if not (upload or title.strip() or body.strip() or url):
                st.error("Please provide at least a screenshot, some text, or a URL.")
                st.stop()
            image = Image.open(upload).convert("RGB") if upload else None
            phishtank = (check_phishtank(url) if url else
                         {"status": "skipped", "message": "PhishTank not checked (no URL given)",
                          "detail_url": None})
            with st.spinner("Running URL, vision and text models..."):
                report = analyze(url, image, title, body, phishtank, prior, models_)
            report.image_source = "Uploaded screenshot"
            st.session_state["report"] = report

    # Results stay visible across reruns (e.g. when switching tabs).
    report = st.session_state.get("report")
    if report is not None:
        render_report(report)
    render_more_information(report, status_info)

