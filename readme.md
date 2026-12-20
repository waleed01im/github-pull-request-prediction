# PR Merge Predictor

Predict whether a GitHub pull request will be **merged** or **rejected** (closed without merge), using only information available at the moment the PR is opened. End-to-end machine learning project: data extraction, leakage-safe feature engineering, a scikit-learn Pipeline with cross-validated hyperparameter search, honest chronological evaluation, a FastAPI service, and a React web app.

> Course project: Programming for AI (Project 2: scikit-learn ML Pipeline).
> Data comes from my earlier project, **GitHub Activity Tracker** (ETL + EDA), which collects PR data from the GitHub REST API into Supabase (PostgreSQL), keeps refreshing it (including older PRs whose state has changed), and filters out bot-authored PRs.

_Last updated: 2026-12-20_

---

## 1. Problem Statement

Given a newly opened pull request, estimate the probability that it will be merged.

- **Task:** binary classification (`merged` vs `rejected`)
- **Label:** `merged = merged_at IS NOT NULL`; `rejected = state = 'closed' AND merged_at IS NULL`
- **Open PRs are excluded** from modelling because their outcome is not known yet.
- **Scope:** human-authored PRs only (bots are filtered out by the Project 1 ETL).

## 2. Dataset

| Item | Value |
|---|---|
| Source | GitHub REST API, collected by the GitHub Activity Tracker ETL pipeline |
| Storage | Supabase (PostgreSQL), tables `pull_requests` and `repos` |
| Snapshot | `data/prs_snapshot.parquet`, `snapshot_at` 2026-12-19 11:23 UTC, never regenerated |
| Total PRs | 64,745 from 24 repositories |
| Open / resolved | 10,578 / 54,167 |
| Resolved merge rate | 60.3% |
| Created between | 2010-12 and 2026-12-19 (48,925 PRs, about 76%, are from 2026) |
| Modelling rows | 27,413 (resolved, created from 2026-01-01, at least 90 days before the snapshot) |
| Bot PRs | None (excluded at collection time) |

The live database keeps growing, so all training uses the fixed snapshot for reproducibility.

## 3. Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Data flow | Training reads Supabase directly and saves a parquet snapshot; FastAPI only serves predictions (and small stats endpoints) | Training does not depend on a running API; the test set stays fixed |
| Target | PR merge prediction only | One problem, explained in depth |
| Split | Chronological: newest 20% of eligible PRs held out as test | Mirrors real use (train on past, predict future) |
| Training window | PRs created from 2026-01-01 (`START_DATE`); history features still use all resolved PRs | Merge rates differ by year (about 45-47% in 2024-2025 vs 64% in 2026), and 2026 holds 76% of the data |
| Resolution cutoff | 90 days (`CUTOFF_DAYS`) | PRs resolved after 30-90 days are merged only 49% of the time and after 90 days only 17%, versus about 67% for faster ones, so a 30-day cutoff would still bias the labels |
| Baselines | (1) `baseline`: always predict "merged"; (2) `repo_only`: logistic regression on the repository's historical merge rate | Merge rate varies a lot per repo (17% to 86%), so a global baseline alone is too weak |
| Models | Logistic Regression, Random Forest, Gradient Boosting | A simple explainable model, a bagged ensemble and a boosted ensemble |
| Tuning | `RandomizedSearchCV` with time-ordered folds (`TimeSeriesSplit`, 5 folds), scored by ROC-AUC | Shuffled K-fold would train on newer PRs to predict older ones |
| Model choice | Winner among the three models by cross-validated ROC-AUC, never by test score | Keeps the test set honest |
| Metrics | F1, macro-F1, ROC-AUC, precision/recall (not accuracy alone) | The majority-class baseline is already ~60% accurate |
| Serving features | `models/lookup.json` stores repo and author history at snapshot time | Users cannot type "the author's past merge rate" |
| Backend | FastAPI, hosted on Render | Simple, typed; the ETL already runs on Render |
| Frontend | React (Vite) in `web/` of the same repo, hosted on Vercel | One repository to submit; React is a known skill |

## 4. Architecture and Flow

```mermaid
flowchart LR
    A[GitHub REST API] --> B[Project 1 ETL on Render]
    B --> C[(Supabase PostgreSQL)]
    C -->|ml/extract.py via app/db.py| D[data/prs_snapshot.parquet]
    D --> E[ml/features.py]
    E --> F[ml/pipeline.py<br/>ColumnTransformer + classifier]
    F --> G[ml/train.py<br/>RandomizedSearchCV, chronological test]
    G --> H[models/model.joblib<br/>+ lookup.json + metrics.json]
    H --> I[FastAPI app/main.py on Render]
    C -->|counts| I
    J[React app web/ on Vercel] -->|POST /predict| I
```

**Flow in words:**
1. Project 1's pipeline keeps Supabase updated with PRs from GitHub.
2. `ml/extract.py` reads Supabase (paginated) and saves one parquet snapshot.
3. `ml/eda.py` explores the snapshot and draws the graphs; `ml/eda_checks.py` runs extra checks. They informed the cutoff and start-date decisions.
4. `ml/features.py` builds leakage-safe features.
5. `ml/pipeline.py` defines a single scikit-learn `Pipeline` for every model.
6. `ml/train.py` splits chronologically, tunes with time-ordered cross-validation on the training part, evaluates on the held-out test set, refits the winner on all rows, and saves the model, the lookup tables and the metrics.
7. `app/main.py` (FastAPI) loads the model and serves `/predict`.
8. The React app sends the repo, title and optional author to the API and shows the merge probability.

## 5. Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.11+ (developed on 3.14), Node.js LTS for the frontend |
| Data | pandas, pyarrow (parquet), supabase-py, python-dotenv |
| ML | scikit-learn (Pipeline, ColumnTransformer, RandomizedSearchCV), joblib, matplotlib (EDA graphs) |
| API | FastAPI, Uvicorn, Pydantic |
| Database | Supabase (PostgreSQL), read-only anon key |
| Frontend | React (Vite) |
| Hosting | API on Render, React on Vercel |

Versions are pinned in `requirements.txt` (what the deployed API needs) and `requirements-train.txt` (adds pyarrow, uvicorn and matplotlib for local work). A scikit-learn version mismatch between training and serving can break `joblib` model loading, so training and deployment must use the same version.

## 6. EDA Findings and Features

**Findings from the snapshot (run 2026-12-20)**
- Merge rate varies strongly by repository: from 17.4% (`react/react-native`) and 20.6% (`expressjs/express`) up to 85.7% (`gofiber/fiber`) and 82.5% (`mui/material-ui`). The repository alone is a strong signal.
- Time to resolve is heavy-tailed: median 1.8 days, 75% within 14 days, 90% within 97 days, 95% within 199 days. These are biased low because open PRs are not counted.
- 7,863 of 10,578 open PRs are older than 30 days, so many PRs stay open for a very long time.
- Merge rate by time-to-resolve: under 1 day 67%, 1-7 days 67%, 7-30 days 67%, 30-90 days 49%, over 90 days 17%. Slow PRs are mostly rejected.
- Merge rate by year: 45% (2025), 47% (2024), 64% (2026). By month in 2026 it moves from about 56-65% (Jan-Sep) to 69% (Oct), 78% (Nov) and 79% (Dec). The recent months are inflated because slow, mostly rejected PRs are still open.
- No bot PRs are present.

**Resolution cutoff (decided: 90 days):** a PR's label is only known once it is resolved. Recent PRs that are resolved so far are biased toward quickly resolved ones. Only PRs created at least 90 days before the snapshot date are used. The values `CUTOFF_DAYS`, `START_DATE` and `TEST_FRACTION` are constants in `ml/features.py`.

**Features available when the PR is opened:**
- Title length and word count, 7 title keyword flags (`fix`, `docs`, `bump`, `wip`, `test`, `refactor`, `feat`), TF-IDF (300 features) on the title
- Repository name, language, stars, forks
- Hour of day and weekday opened (UTC)
- Author's and repository's prior PR count and merge rate, computed **only from PRs that were already resolved before the current PR was opened** (unknown author falls back to the repository rate)

**Never used as features (they reveal the outcome):** `state`, `closed_at`, `updated_at`, `merged_at`. A `FORBIDDEN` assertion in `ml/features.py` blocks them.

## 7. Modelling and Evaluation

- One scikit-learn `Pipeline`: `ColumnTransformer` (median imputation, log scaling of skewed counts, one-hot encoding of hour, weekday, repo and language, TF-IDF on the title) then a classifier. The same preprocessor is used for every model.
- Models compared: `baseline` (always "merged"), `repo_only`, Logistic Regression, Random Forest, Gradient Boosting.
- Hyperparameters: `RandomizedSearchCV` on the training portion only, with `TimeSeriesSplit` (5 folds) and ROC-AUC scoring.
- Split: oldest 80% of eligible PRs for training (2026-01-01 to 2026-07-30, 21,930 rows), newest 20% for testing (2026-07-30 to 2026-09-20, 5,483 rows). Merge rate is 59.2% in train and 60.8% in test.
- Winner chosen by cross-validated ROC-AUC; every model is evaluated once on the test set for the report; the winner is then refit on all rows and saved.
- Reported: accuracy, precision, recall, F1, macro-F1, ROC-AUC and the confusion matrix, compared to both baselines.

**Results:** _to be filled after the full `python -m ml.train` run (see `models/metrics.json`)._

| Model | CV ROC-AUC | Test ROC-AUC | Test F1 | Test macro-F1 |
|---|---|---|---|---|
| baseline | | | | |
| repo_only | | | | |
| logreg | | | | |
| rf | | | | |
| gb | | | | |

Preliminary (`--quick` run, 3 folds): `baseline` ROC-AUC 0.500; `repo_only` ROC-AUC 0.716 in cross-validation and 0.717 on the test set.

## 8. Backend Reliability

All Supabase access goes through `app/db.py`:

- **Retries** with exponential backoff (0.5s, 1s, 2s; 3 attempts) only for temporary failures: timeouts, network errors, HTTP 429 and 5xx. Permanent errors (404, bad key, bad query) fail immediately.
- **Error translation:** library errors become one `DataSourceError` with an HTTP status and a safe public message. Technical details go only to the logs.
- **Cache:** in-memory, 1 hour TTL. Only successful results are cached.
- **Pagination:** Supabase returns about 1000 rows per request, so tables are read in pages ordered by `id`.

| Situation | API response |
|---|---|
| Missing or invalid configuration | 500 "Server is misconfigured." |
| Table or data not found | 404 "Data not found." |
| Rate limited, retries exhausted | 429 "Too many requests..." |
| Network problem / upstream 5xx, retries exhausted | 503 "Data source is temporarily unavailable." |
| Other upstream error | 502 "Data source error." |
| Model files missing (not trained yet) | 503 "The model is not available yet." |
| Unknown repo or invalid input on `/predict` | 422 with the reason |
| Unexpected bug | 500 "Something went wrong on our side." (full traceback in logs) |

The model is loaded on the first prediction request, so `/health` stays fast on a cold start.

## 9. Project Structure

```
pr-merge-predictor/
├── app/
│   ├── main.py          # FastAPI app: /health, /stats, /repos, /model-info, /predict
│   ├── schemas.py       # Pydantic request/response models
│   ├── predictor.py     # loads model + lookup, builds the feature row for one request
│   └── db.py            # Supabase client, retries, error handling, cache
├── ml/
│   ├── extract.py       # Supabase -> data/prs_snapshot.parquet
│   ├── eda.py           # EDA tables + 10 graphs saved to reports/figures/
│   ├── eda_checks.py    # extra checks: missing values, authors, stale labels, cutoff sweep, drift
│   ├── features.py      # leakage-safe feature engineering + chronological split
│   ├── pipeline.py      # sklearn Pipeline + ColumnTransformer, model definitions, search spaces
│   └── train.py         # CV search, test evaluation, save model + lookup + metrics
├── web/                 # React (Vite) frontend (src/App.jsx, App.css, index.css)
├── data/                # gitignored (parquet snapshot)
├── models/              # model.joblib, lookup.json, metrics.json (committed: the API needs them)
├── reports/figures/     # EDA graphs (PNG)
├── notebooks/           # optional
├── .env.example
├── .gitignore
├── requirements.txt         # what the deployed API needs
├── requirements-train.txt   # local work: training, EDA, extraction
└── README.md
```

## 10. Setup

```powershell
git clone <your-repo-url>
cd pr-merge-predictor
python -m venv venv
.\venv\Scripts\Activate.ps1        # Mac/Linux: source venv/bin/activate
pip install -r requirements-train.txt
copy .env.example .env             # Mac/Linux: cp .env.example .env, then fill in values
```

**Environment variables (`.env`):**

```
SUPABASE_URL=
SUPABASE_ANON_KEY=
ALLOWED_ORIGINS=http://localhost:5173
```

Use the read-only **anon** key. Never commit `.env`. On Render, set the same variables in the service's Environment settings.

**Frontend (`web/.env`, optional locally):**

```
VITE_API_URL=http://localhost:8000
```

On Vercel, set `VITE_API_URL` to the deployed API address (no trailing slash) before the first build. Do not put Supabase keys in the frontend.

## 11. Usage

Run everything from the project root, with the virtual environment active.

```powershell
# 1. Create the data snapshot (already done; do NOT re-run, it overwrites the file)
python -m ml.extract

# 2. Explore the snapshot (tables + graphs in reports/figures/) and run the extra checks
python -m ml.eda
python -m ml.eda_checks

# 3. Check the modelling table and the pipeline
python -m ml.features
python -m ml.pipeline

# 4. Train, evaluate, and save the model (--quick for a fast check)
python -m ml.train

# 5. Run the API
uvicorn app.main:app --reload

# 6. Run the frontend (second terminal)
cd web
npm install
npm run dev
```

Open `http://127.0.0.1:8000/docs` for the interactive API docs and `http://localhost:5173` for the web app.

**Windows note:** the hyperparameter search runs in a single process by default (`--jobs 1`). Parallel workers ran out of memory on Windows; raise `--jobs` only if you have spare RAM.

**Render start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

## 12. API Endpoints

| Method | Path | Description | Status |
|---|---|---|---|
| GET | `/health` | Liveness check, no database call | Done |
| GET | `/stats` | Open / rejected / merged PR counts (cached) | Done, verified |
| GET | `/repos` | Repositories the model knows, with language, PR count and merge rate | Implemented (needs a trained model) |
| GET | `/model-info` | Winning model, data dates, test ROC-AUC and F1, baseline ROC-AUC | Implemented (needs a trained model) |
| POST | `/predict` | Merge probability for a PR described by repo, title, optional author and opened time | Implemented (needs a trained model) |

## 13. Roadmap and Progress

**Done**
- [x] Problem, target and label defined
- [x] Design decisions made (data flow, split, baselines, FastAPI, React, Render, Vercel)
- [x] Project description written for Coursewise
- [x] Repo structure, virtual environment, dependencies
- [x] `app/db.py` with retries, error handling and cache
- [x] `app/main.py` with `/health` and `/stats` (verified against the database) and CORS
- [x] `ml/extract.py` run: snapshot saved (64,745 PRs, `snapshot_at` 2026-12-19)
- [x] EDA finished: tables, 10 graphs (`ml/eda.py`) and extra checks (`ml/eda_checks.py`); cutoff fixed at 90 days; training window starts 2026-01-01
- [x] `ml/features.py`: leakage-safe features
- [x] `ml/pipeline.py`: Pipeline + ColumnTransformer, five models, search spaces
- [x] `ml/train.py` written; `--quick` run completed up to the model comparison, then fixed the Windows memory crash (single-process search)
- [x] `/predict`, `/repos`, `/model-info` with Pydantic schemas (`app/schemas.py`, `app/predictor.py`)
- [x] React app in `web/`: one form with a loading state and a result view

**To do (in order)**
- [ ] Run the full `python -m ml.train`; fill the Results table from `models/metrics.json`
- [ ] Run `python -m ml.eda_checks`; note the output in Section 6 if it changes anything
- [ ] Commit `models/model.joblib`, `lookup.json`, `metrics.json` and `reports/figures/`
- [ ] Test API and React app locally together
- [ ] Deploy API on Render and React on Vercel; test cold-start behaviour
- [ ] Prepare viva notes
- [ ] Submit repo and web app links on Coursewise (due Dec 29)

## 14. Risks and Limitations

- **Weak features:** PR size, reviewers and labels are not in the database, so the model may beat the baselines only modestly. Results are reported honestly.
- **Repository dominates:** with 24 repositories whose merge rates differ a lot, the model may mostly learn "which repo". A repo-only model already reaches a ROC-AUC of about 0.72 in the preliminary run, so the full model has to beat that to show the other features help. Stars and forks are snapshot-time values, so they mostly act as repository identifiers.
- **Label bias (censoring):** only resolved PRs are labeled, and many PRs are still open. The 90-day cutoff reduces this bias but cannot remove it. Recent months look inflated (79% merged in December) because slow, mostly rejected PRs are not resolved yet, and the test set (newest eligible PRs) is affected most.
- **Training window:** older PRs behave differently (merge rate about 45% in 2024-2025 vs 64% in 2026). The cause (changed behaviour, or older PRs only being picked up when they changed) is not established, so the model trains on 2026 PRs only; history features still use all years.
- **Human PRs only:** the model never saw bot PRs, so predictions for bot-authored PRs are not meaningful.
- **Serving-time features:** author and repository merge rates come from `models/lookup.json` (history at snapshot time); unknown authors fall back to the repository rate, as in training.
- **Moving data:** the ETL keeps refreshing the database. Training always uses the fixed snapshot.
- **Cold starts:** Render's free tier sleeps after inactivity, so the first request can take a minute. The React app shows a loading state, and the API can be warmed up (or pinged on a schedule) before a demo.
- **Model file:** the trained model must be included in the deployment, with the same scikit-learn version used for training (pinned in `requirements.txt`). Check that Render supports the Python version used locally; if not, retrain with a supported version. The model file must stay small enough for GitHub (under 100 MB); `train.py` warns above 50 MB.

## 15. Open Questions

1. ~~Final resolution cutoff (30 vs about 90 days)~~ Answered: 90 days (slow PRs are merged far less often).
2. ~~Are PRs from before 2026 representative?~~ Answered: no, merge rates differ by year, so training uses 2026 onward.
3. Which model wins, and does it clearly beat `repo_only`? Decided by the full training run.
4. Does Render support the pinned Python and scikit-learn versions, or does the model need retraining on a supported version?