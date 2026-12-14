"""Streamlit components for presenting an analysis report."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .analysis import Report
from .config import HIGH_RISK_THRESHOLD, NEUTRAL, SUSPICIOUS_THRESHOLD
from .config import PHISHTANK_EVIDENCE

# =============================================================================
# Dashboard rendering
# =============================================================================

def render_verdict(report: Report) -> None:
    """Coloured banner with the fused risk score."""
    pct = report.posterior * 100
    impersonation = report.tracks["Vision"].brand and report.tracks["Vision"].probability > NEUTRAL
    if report.posterior >= HIGH_RISK_THRESHOLD:
        kind = "Likely Brand Impersonation / Phishing" if impersonation else "Likely Phishing"
        st.error(f"### 🚨 HIGH RISK ({pct:.1f}%): {kind}\nDo not enter any credentials on this page.")
    elif report.posterior >= SUSPICIOUS_THRESHOLD:
        st.warning(f"### ⚠️ SUSPICIOUS ({pct:.1f}%): Proceed with caution\n"
                   "Some signals look risky. Verify the sender and domain independently.")
    else:
        st.success(f"### ✅ LOW RISK ({pct:.1f}%): No strong phishing signals found\n"
                   "Low risk is not a guarantee - stay alert for unexpected login requests.")


def render_modality_chart(report: Report) -> None:
    """Horizontal bars: per-modality phishing probability, 50% = neutral line."""
    df = pd.DataFrame([{
        "Modality": name,
        "Risk": t.probability,
        "Source": t.note if t.available else "No data - neutral (no effect on score)",
    } for name, t in report.tracks.items()])

    x = alt.X("Risk:Q", scale=alt.Scale(domain=[0, 1.12]),
              axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1.0],
                            title="Phishing probability", gridOpacity=0.3))
    y = alt.Y("Modality:N", sort=None, title=None)
    base = alt.Chart(df).encode(x=x, y=y)
    bars = base.mark_bar(size=22, cornerRadiusEnd=4, color="#2f6db5").encode(
        tooltip=["Modality", alt.Tooltip("Risk:Q", format=".1%"), "Source"])
    labels = base.mark_text(align="left", dx=6, fontWeight="bold").encode(
        text=alt.Text("Risk:Q", format=".0%"))
    neutral = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(
        strokeDash=[4, 4], color="gray").encode(x="x:Q")
    st.altair_chart((neutral + bars + labels).properties(height=160))
    st.caption("Dashed line = 50% (neutral). Bars right of it push the score up, "
               "bars left of it push it down. Hover a bar for details.")


def render_red_flags(report: Report) -> None:
    """Bullet list of concrete findings, threat intel first."""
    pt = report.phishtank
    pt_icon = {"verified_phish": "🔴", "in_database": "🟠"}.get(pt["status"], "⚪")
    st.text(f"{pt_icon} {pt['message']}")
    if pt.get("detail_url"):
        st.code(pt["detail_url"], language=None)

    for flag in report.urlscan_flags:
        st.text(f"🔴 {flag}")
    flags = [f for t in report.tracks.values() for f in t.flags]
    for flag in flags:
        st.text(f"🟠 {flag}")
    if not flags and not report.urlscan_flags:
        st.success("No lexical, visual or textual red flags detected.")


def render_report(report: Report) -> None:
    """Draw the finished analysis, prioritizing actionable findings."""
    st.divider()
    if report.url:
        st.markdown("**Analysed URL**")
        st.code(report.url, language=None)
    if report.fallback_message:
        st.warning(f"**Sandbox unavailable:** {report.fallback_message}\n\n"
                   "Results below use only the URL and threat-intel signals. For a full "
                   "analysis, open the **📤 Manual Upload** tab and add a screenshot and the "
                   "page text (e.g. from the email).")

    render_verdict(report)
    st.subheader("Red flags")
    render_red_flags(report)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Modality breakdown")
        render_modality_chart(report)
    with right:
        st.subheader("Sandboxed preview")
        if report.image is not None:
            st.image(report.image, caption=report.image_source or "Page screenshot")
            if report.sandbox_report_url:
                st.markdown(f"[Open full urlscan.io report]({report.sandbox_report_url})")
        else:
            st.info("No screenshot available for this analysis.")


def render_more_information(report: Report | None, status_info: dict[str, str]) -> None:
    """Show scoring details and operational status on demand."""
    with st.expander("More Information"):
        if report is not None:
            st.markdown("#### How the score was computed")
            st.caption(
                "The selected base-rate prior is updated with each modality and "
                "PhishTank evidence using Bayesian log-odds fusion. A signal of 50% "
                "is neutral; unavailable modalities do not add evidence."
            )
            pt_probability = PHISHTANK_EVIDENCE.get(
                report.phishtank["status"], NEUTRAL
            )
            st.markdown(f"**Base-rate prior:** {report.prior:.1%}")
            for name, track in report.tracks.items():
                st.markdown(f"**{name}:** {track.probability:.1%} — {track.note}")
            st.markdown(f"**PhishTank evidence:** {pt_probability:.1%}")
            st.markdown(f"**Fused score:** {report.posterior:.1%}")
            st.caption(
                "This is a triage estimate, not proof that a page is safe or malicious. "
                "The fusion assumes signals are independent, which may not hold in practice."
            )
            st.divider()

        st.markdown("#### Component status")
        for component, status in status_info.items():
            st.markdown(f"**{component}:** {status}")

