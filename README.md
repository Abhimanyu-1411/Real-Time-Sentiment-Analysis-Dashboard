# Sentiment Pulse

A modular Python dashboard that collects near-real-time social media posts, scores sentiment with VADER or an optional RoBERTa transformer, and visualizes sentiment shifts in Streamlit.

[![Tests](https://github.com/Abhimanyu-1411/Real-Time-Sentiment-Analysis-Dashboard/actions/workflows/tests.yml/badge.svg)](https://github.com/Abhimanyu-1411/Real-Time-Sentiment-Analysis-Dashboard/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/streamlit-1.37%2B-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-0D9488)

## Preview

![Dashboard overview with Pulse Strip, Score Over Time, and Highlights rail](screenshots/dashboard.png)

![Latest Posts feed with coloured left edges, scores, and timestamps](screenshots/dashboard-feed.png)

![Evaluation tab with confusion matrix heatmap and per-class metrics](screenshots/evaluation.png)

![Custom CSV upload tab with validation rules](screenshots/custom-csv.png)

![Saved Runs tab for local SQLite session snapshots](screenshots/saved-runs.png)

![Sidebar controls for mode, query, budget, polling interval, engine, and alert threshold](screenshots/sidebar.png)

## What it does

- Collects recent English posts from the X API v2 or replays a bundled 60-post sample CSV in Demo mode with no API key required.
- Scores every post as Positive, Neutral, or Negative with a signed compound score in `[-1, 1]` using VADER (default) or optional RoBERTa.
- Controls API usage with a session post cap, automatic stop when fewer than 10 posts remain, a 15-second minimum poll interval, and `since_id` deduplication.
- Displays sentiment shifts through a Pulse Strip tick chart, rolling 5-post average, top terms, configurable aspect sentiment, and a colour-coded post feed (with table and CSV export behind a toggle).
- Supports offline custom CSV uploads with validation limits, in-app evaluation metrics, and local SQLite session snapshots.

## Results at a glance

Evaluated on a fixed 500-post random sample (`seed=42`, no tuning) of the human-labelled [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) sentiment test split, pinned to commit `b3a375baf0f409c77e6bc7aa35102b7b3534f8be` in `evaluate_tweeteval.py`:

| Engine | Accuracy | Std Err | Correct | Pos F1 | Neu F1 | Neg F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| VADER *(default)* | `50.8%` | `±2.2%` | `254/500` | `0.39` | `0.54` | `0.57` |
| RoBERTa *(optional)* | `67.6%` | `±2.1%` | `338/500` | `0.62` | `0.67` | `0.70` |

`cardiffnlp/twitter-roberta-base-sentiment-latest` was fine-tuned on TweetEval's training split, so this comparison may favour RoBERTa; VADER was not trained on TweetEval.

The bundled 60-post demo CSV (`data/sample_posts.csv`) is small and AI-written across general topics (tech, movies, food, sports, news), so its full-set scores (VADER `70.0%`, RoBERTa `80.0%`) are useful for classroom walkthroughs and inspecting failure modes, not as a formal benchmark.

## Quick start

Works immediately in Demo mode with no API key or internet access:

```bash
git clone https://github.com/Abhimanyu-1411/Real-Time-Sentiment-Analysis-Dashboard.git
cd Real-Time-Sentiment-Analysis-Dashboard
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies and run the dashboard:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, then click **Fetch once** to load 10 sample posts or **Start** to auto-poll every 30 seconds (minimum 15 seconds).

## Live mode (X API)

1. Create a project and app in the [X Developer Console](https://developer.x.com/) and generate a **Bearer Token**.
2. Copy `.env.example` to `.env` (`.env` is git-ignored; never commit a real token):
   ```bash
   cp .env.example .env
   ```
   ```env
   X_BEARER_TOKEN=<your_bearer_token>
   ```
3. Restart `streamlit run app.py`, switch **Data Mode** from **Demo** to **Live**, and enter a required search query (for example: `(AI OR ChatGPT) -is:retweet lang:en`). The app always starts in **Demo** mode, even when a token exists.

**Cost warning:** X API v2 access is pay-per-use. Set a hard spending limit in the X Developer Console before using Live mode, keep **Session Post Limit** low while testing, and use Demo mode for presentations. Fetching stops automatically when fewer than 10 posts remain in the session budget (the X API v2 minimum for `max_results`), and the poll interval cannot be set below 15 seconds. Live mode is covered by unit tests with a mocked X client; check your own usage and costs before relying on it.

## Sentiment engines

- **VADER (default):** Rule-based lexicon scorer tuned for short social media text, emojis, capitalization, and punctuation. Use it for instant offline startup and low-resource machines.
- **RoBERTa (optional):** Loads `cardiffnlp/twitter-roberta-base-sentiment-latest` lazily via `transformers` with `trust_remote_code=False`, cached in memory. Install its separate dependencies only if needed:
  ```bash
  pip install -r requirements-roberta.txt
  ```
  Use it when accuracy on nuanced phrasing matters more than install size or CPU speed. If `transformers` or `torch` are missing, the app displays an install message and falls back to VADER.

Both engines return `pos`, `neu`, and `neg` shares/probabilities and a signed `compound` score in `[-1, 1]` (`P(positive) - P(negative)` for RoBERTa). Changing **Sentiment Engine** in the sidebar affects only newly fetched posts.

## How it works

```mermaid
flowchart LR
    CFG["config.py\n.env & budget math"] --> FETCH["fetcher.py\nLive X API or Demo CSV"]
    FETCH --> SVC["services.py\nThrottle, dedup & validation"]
    SVC --> ENG["analyzer.py\nVADER or RoBERTa"]
    ENG --> STATE["st.session_state\nFetchState & posts DataFrame"]
    STATE --> UI["app.py + ui/\nPulse Strip, Charts & Feed"]
```

1. **Fetch:** `fetcher.py` fetches one batch per poll via Tweepy's `search_recent_tweets` (with `since_id` tracking) or advances a cursor through `data/sample_posts.csv`. Both return the same schema (`id`, `text`, `created_at`, `source`) and never pass `true_label` through.
2. **Score:** `analyzer.py` strips URLs and normalizes whitespace while keeping emojis and punctuation, then runs VADER or RoBERTa.
3. **Store in session:** `services.py` enforces the session budget and poll throttle, deduplicates posts by `id`, records each poll in the fetch log, and updates `st.session_state`.
4. **Display:** `app.py` delegates rendering to `ui/` and uses `st.fragment(run_every=...)` for auto-polling instead of blocking `time.sleep` loops.

**Why polling instead of streaming:** X API v2 filtered streaming may require higher access tiers or different pricing; check X's current API docs. Polling `search_recent_tweets` at 15–30 second intervals with `since_id` works cleanly inside Streamlit, keeps per-session API cost easy to cap, and auto-pauses on errors or budget limits.

## Dashboard tabs

- **Dashboard:** Pulse Strip tick chart with summary counts, session budget bar, negative-spike alert banner, Score Over Time with a 5-post moving average, Highlights rail, distribution, top terms, configurable aspect sentiment, colour-coded post feed (table and CSV export behind a toggle), and fetch log.
- **Custom CSV:** Uploads and validates CSV files containing `id`, `text`, and `created_at` (max 5 MB, 5,000 rows; rejects missing columns, bad dates, and empty text; ignores `true_label` and never uses API budget).
- **Evaluation:** Displays the in-app VADER benchmark on `data/sample_posts.csv`, confusion matrix heatmap, per-class metrics, misclassified examples, and an optional RoBERTa comparison button.
- **Saved Runs:** Saves and reloads snapshots in local SQLite (`data/sentiment_history.db`, git-ignored), storing post text, `id`, `created_at`, `sentiment`, and scores; reloading never changes `fetched_count` or the session budget.

## Project structure

```text
.
├── app.py                        # Thin Streamlit entry point (page config, tabs, polling wiring)
├── services.py                   # Non-UI polling throttle, CSV validation, export sanitization
├── config.py                     # .env loading, defaults, query/timeout limits, budget helpers
├── fetcher.py                    # Tweepy X API v2 client and Demo CSV replayer (no Streamlit)
├── analyzer.py                   # Text cleanup and selectable VADER / RoBERTa engines
├── insights.py                   # Top terms, configurable aspect tagging, tooltip wrapping
├── storage.py                    # Parameterised SQLite persistence for Saved Runs
├── evaluate.py                   # 50/50 stratified dev/test comparison (VADER vs RoBERTa)
├── evaluate_tweeteval.py         # Pinned TweetEval human-labelled benchmark (n=500, seed=42)
├── evaluate_vader.py             # Full-dataset VADER evaluation report
├── ui/
│   ├── __init__.py               # Package marker
│   ├── theme.py                  # Teal/grey/coral palette, Google Fonts, and CSS
│   ├── components.py             # HTML escaping, header, Pulse Strip, highlights, post feed
│   ├── sidebar.py                # Sidebar controls (mode, query, budget, interval, engine)
│   ├── dashboard.py              # Dashboard tab charts, filters, table/CSV toggle, fetch log
│   ├── custom_csv.py             # Custom CSV upload and validation tab
│   ├── evaluation.py             # In-app evaluation tab
│   └── saved_runs.py             # SQLite Saved Runs tab
├── data/
│   └── sample_posts.csv          # 60 mixed AI-written posts (20 Positive, 20 Neutral, 20 Negative)
├── screenshots/
│   └── dashboard.png             # Dashboard screenshot
├── tests/
│   ├── test_config.py            # Token handling and session-budget tests
│   ├── test_analyzer.py          # Cleaning, VADER thresholds, leakage, and CSV schema tests
│   ├── test_engines.py           # Mocked RoBERTa scoring, caching, fallback, and split tests
│   ├── test_tweeteval.py         # Mocked TweetEval label verification and sampling tests
│   ├── test_fetcher.py           # Mocked Tweepy errors, since_id reset, and Demo replay tests
│   ├── test_insights.py          # Top terms, default/custom aspects, and tooltip tests
│   ├── test_storage.py           # SQLite CRUD and stored-column tests
│   ├── test_app.py               # Streamlit AppTest polling, CSV limits, reload, XSS, and export tests
│   ├── test_edge_config.py       # Boundary and invalid-input tests for config.py
│   ├── test_edge_analyzer.py     # Edge texts, tie/malformed outputs, and Hypothesis property tests
│   ├── test_edge_fetcher.py      # HTTP error matrix, malformed responses, and BOM CSV tests
│   ├── test_edge_services_storage.py # Timing, CSV limits, concurrency, cascade, and corrupt DB tests
│   ├── test_edge_ui_and_eval.py  # Evaluation metrics, 5,000-row UI render, and Live query tests
│   └── test_repo_hygiene.py      # Secret/local-path scan and requirements.txt consistency checks
├── .github/workflows/
│   └── tests.yml                 # GitHub Actions CI (Python 3.11, base + dev requirements only)
├── .streamlit/
│   └── config.toml               # Streamlit light theme matching the teal/stone palette
├── requirements.txt              # Base runtime dependencies (no transformers, torch, or datasets)
├── requirements-dev.txt          # Dev/test dependencies (pytest-cov, hypothesis)
├── requirements-roberta.txt      # Optional RoBERTa and TweetEval dependencies (pyarrow<27)
├── SECURITY.md                   # Security policy, token leak steps, and known advisories
├── LICENSE                       # MIT License (Copyright 2026 Abhimanyu)
├── .env.example                  # Environment variable template for Live mode
└── .gitignore                    # Excludes .env, caches, virtualenvs, coverage, and *.db files
```

## Running the tests

Tests mock the X API, RoBERTa model, and dataset downloads, so they run offline with only `requirements.txt` and `requirements-dev.txt` installed:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -v
```

All tests pass (confirmed in a fresh virtual environment without `transformers`, `torch`, or `datasets`).

To measure statement and branch coverage:

```bash
python -m pytest --cov=config --cov=analyzer --cov=fetcher --cov=services --cov=storage --cov=insights --cov=evaluate --cov=evaluate_tweeteval --cov=evaluate_vader --cov=app --cov=ui --cov-branch --cov-report=term-missing
```

In the output table, `Stmts`/`Branch` show total statements and decision branches, `Miss`/`BrPart` show uncovered lines and partially covered branches, and `Missing` lists exact line numbers so you can spot untested paths.

## Reproducing the evaluation

Sample CSV evaluation (50/50 stratified dev/test split, `seed=42`, plus full 60-post view):

```bash
python evaluate.py
```

Approximate runtime varies by CPU speed and whether RoBERTa is cached; the first RoBERTa run downloads the model from Hugging Face.

TweetEval benchmark (500-post sample, `seed=42`, pinned commit `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`):

```bash
pip install -r requirements-roberta.txt
python evaluate_tweeteval.py
```

Approximate runtime depends on network and CPU speed; the first run downloads both the TweetEval dataset and the RoBERTa model from Hugging Face.

## Security

See [SECURITY.md](SECURITY.md) for reporting instructions, token-leak steps, and local-data notes. Key safeguards implemented in the codebase include:

- Loading `X_BEARER_TOKEN` only from `.env` / environment variables (never hardcoded, stored in session state, or written to SQLite), with redaction from API error messages.
- Query length limit (`512` chars), session-name length limit (`100` chars), and Custom CSV upload limits (`5 MB`, `5,000` rows).
- Escaping dynamic post text and metadata with `html.escape(..., quote=True)` inside HTML blocks.
- Neutralizing spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) on CSV export while leaving numeric columns untouched.
- Parameterised SQLite queries (`?`) in `storage.py`, explicit `15`-second HTTP timeouts on Tweepy requests, and `trust_remote_code=False` when loading RoBERTa.

Two known transitive advisories reported by `pip-audit` (`oauthlib` via `tweepy`, `pillow` via `streamlit`) are documented with constraints and runtime impact in [SECURITY.md](SECURITY.md).

## Limitations

- **Sarcasm and mixed opinions:** Lexicon scoring reads surface words literally, and even RoBERTa misses subtle sarcasm or balanced pros-and-cons posts.
- **Keyword-based aspect tagging:** `insights.py` assigns a post's whole-sentence score to every matching aspect keyword rather than scoring each clause separately.
- **Small demo dataset:** `data/sample_posts.csv` contains 60 AI-written posts and is not a formal benchmark.
- **Results on real tweets are much lower than on the demo set:** On TweetEval (`n=500`), VADER scored `50.8%` and RoBERTa `67.6%`, compared with `70.0%` and `80.0%` on the 60-post demo CSV.
- **Polling instead of streaming:** Near-real-time updates run on a 15–30 second timer rather than a push stream.
- **API cost:** X API v2 recent search is pay-per-use; keep spending limits and session caps set.
- **English only:** Default query, stopwords, VADER lexicon, and the RoBERTa model target English text.

## Future improvements

- Fine-tune a compact transformer on domain-specific, human-labelled posts kept separate from evaluation data.
- Evaluate on a larger multi-domain human-labelled corpus with inter-annotator agreement.
- Add optional X API v2 filtered streaming where API tier and budget allow.
- Add multilingual sentiment scoring beyond English (`lang:en`).

## Licence

Released under the [MIT License](LICENSE) (Copyright (c) 2026 Abhimanyu).

## Author

- **Name:** Abhimanyu
- **GitHub:** https://github.com/Abhimanyu-1411
