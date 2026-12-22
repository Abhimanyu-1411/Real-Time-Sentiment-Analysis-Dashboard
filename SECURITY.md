# Security Policy

## Reporting a Vulnerability

If you discover a security issue in this repository, please open a private security advisory on GitHub (or contact the repository owner privately) before posting details publicly. Include a short description and steps to reproduce.

## Secrets and API Tokens

- **Never commit `.env` or any real API token.** Only `.env.example` (with an empty value) belongs in version control.
- `X_BEARER_TOKEN` is loaded from environment variables at runtime via `python-dotenv`, never stored in `st.session_state`, never written to SQLite, and redacted from API error messages.
- **If a token is ever leaked or committed:**
  1. Immediately revoke and regenerate the Bearer Token in the [X Developer Console](https://developer.x.com/).
  2. Remove it from your local `.env` and scrub it from git history if it was committed.
  3. Check your X Developer Console usage and billing limits for unauthorized requests.

## Local Data Privacy

- The **Saved Runs** tab stores fetched post text, timestamps, sentiment labels, and scores locally in `data/sentiment_history.db` (SQLite).
- All `data/*.db` files are ignored by `.gitignore` and are not pushed to GitHub. Delete `data/sentiment_history.db` at any time to wipe saved history.
- Do not upload CSV files containing sensitive or private personal data in shared environments.

## Scope Notes

- Live X API v2 calls use a 15-second request timeout and never pass `trust_remote_code=True` when loading the optional Hugging Face RoBERTa model.
- Custom CSV uploads are capped at 5 MB and 5,000 rows, and CSV exports neutralize spreadsheet formula prefixes (`=`, `+`, `-`, `@`).

## Known Advisories

`pip-audit -r requirements.txt` reports advisories in two transitive dependencies (neither is imported directly by this application):

| Package | Advisory ID(s) | Fix Version | Why Not Fixed Yet | Impact on This App |
| :--- | :--- | :--- | :--- | :--- |
| `oauthlib` (`3.3.1`) | `PYSEC-2026-4114`, `CVE-2026-49272` | `4.0.0` / `4.0.1` | `tweepy 4.17.0` explicitly constrains `oauthlib>=3.2.0,<4`, so forcing `>=4.0.1` causes a dependency conflict. | Not exercised at runtime: Live mode uses read-only Bearer Token auth (`tweepy.Client(bearer_token=...)`), not OAuth 1.0/2.0 flows handled by `oauthlib`. |
| `pillow` (`13.0.0`) | `CVE-2026-137940` | None listed yet | No patched release was reported by `pip-audit` at the time of this audit. | Not exercised on untrusted input: this app only accepts `.csv` text uploads and does not decode user-supplied images. |

Re-run `pip-audit -r requirements.txt` periodically and bump `tweepy` / `streamlit` once compatible fixes are released.
