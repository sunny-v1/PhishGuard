"""Local API-key lookup helpers."""

import os

import streamlit as st

def get_secret(name: str) -> str:
    """Read an API key from Streamlit secrets, falling back to env variables."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # noqa: BLE001 - no secrets.toml file at all
        value = ""
    return str(value or os.environ.get(name, "")).strip()
