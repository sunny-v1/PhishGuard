# 🛡️ PhishGuard

PhishGuard is a local Streamlit app for checking a suspicious link without clicking it.
Paste a URL and PhishGuard will:

1. Ask **PhishTank** whether the URL is a known phishing site.
2. Have **urlscan.io** open the page in its own isolated browser, then fetch the screenshot and page text. Your machine never connects to the suspicious site.
3. Score the URL with three models running in parallel:
   - **URL:** 15 lexical features (length, dots, `@`, HTTPS, IP host, brand keyword in a domain the brand doesn't own, and others) fed to a scikit-learn Random Forest.
   - **Vision:** the screenshot is resized to 224×224 and embedded with MobileNetV3. The embedding is compared with reference screenshots of brands, and the page's brand colours are also checked.
   - **Text:** a DistilBERT phishing classifier from Hugging Face, plus a check for urgency phrases ("verify your account within 24 hours").
4. Combine the three scores and the PhishTank result into one risk score, using **Bayesian log-odds fusion** with a 10% base-rate prior.
5. Show a verdict banner, a chart of each model's score, the sandboxed screenshot and a list of red flags.

If urlscan.io is unavailable (no key, network error, rate limit or the site is offline), the app tells you to use the **Manual Upload** tab. There you can drop in a screenshot and paste the text instead.

## Run locally

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\streamlit run app.py
```

The urlscan.io screenshot feature uses an API key. Set `URLSCAN_API_KEY` and,
optionally, `PHISHTANK_APP_KEY` in your environment or in
`.streamlit/secrets.toml` (which is excluded from Git):

```toml
URLSCAN_API_KEY = "your-key"
PHISHTANK_APP_KEY = "your-key"
```

## Training data

The app can run without a local training dataset. To generate the optional
`data/urls.csv` from the PhishTank and Tranco public lists, run:

```powershell
.\.venv\Scripts\python -m phishguard.prepare_training_data
```

The generated dataset is intentionally excluded from Git because phishing
URLs may contain personal information or active tracking tokens. Do not commit
it or downloaded source lists.

Run tests with:

```powershell
.\.venv\Scripts\python -m unittest discover -s tests
```

