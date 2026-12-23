# PR Merge Predictor

Predict whether a GitHub pull request will be **merged** or **rejected** (closed without merge), using only information available at the moment the PR is opened. End-to-end machine learning project: data extraction, leakage-safe feature engineering, a scikit-learn Pipeline with cross-validated hyperparameter search, honest chronological evaluation, a FastAPI service, and a React web app.

> Course project: Programming for AI (Project 2: scikit-learn ML Pipeline).
> Data comes from my earlier project, **GitHub Activity Tracker** (ETL + EDA), which collects PR data from the GitHub REST API into Supabase (PostgreSQL), keeps refreshing it (including older PRs whose state has changed), and filters out bot-authored PRs.

_Last updated: 2026-12-19_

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
| Snapshot | `data/prs_snapshot.parquet`, taken 2026-12-13, never regenerated |
| Total PRs | 63,166 from 24 repositories |
| Open / rejected / merged | 10,401 / 21,068 / 31,697 |
| Resolved (merged + rejected) | 52,765, merge rate 60.1% |
| Created between | 2010-12 and 2026-12-12 (about 47,000 PRs are from 2026) |
| Bot PRs | None (excluded at collection time) |

The live database keeps growing, so all training uses the fixed snapshot for reproducibility.

## 3. Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Data flow | Training reads Supabase directly and saves a parquet snapshot; FastAPI only serves predictions (and small stats endpoints) | Training does not depend on a running API; the test set stays fixed |
| Target | PR merge prediction only | One problem, explained in depth |
| Split | Chronological: newest 20% of eligible PRs held out as test | Mirrors real use (train on past, predict future) |
| Baselines | (1) always predict "merged"; (2) each repository's training-set merge rate | Merge rate varies a lot per repo (14% to 85%), so a global baseline alone is too weak |
| Metrics | F1, ROC-AUC, precision/recall (not accuracy alone) | The majority-class baseline is already ~60% accurate |
| Resolution cutoff | To be decided from the EDA (candidates: 30 or 90 days), see Section 6 | Avoids bias toward fast-resolving PRs |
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
    G --> H[models/model.joblib]
    H --> I[FastAPI app/main.py on Render]
    C -->|counts| I
    J[React app web/ on Vercel] -->|POST /predict| I
```

**Flow in words:**
1. Project 1's pipeline keeps Supabase updated with PRs from GitHub.
2. `ml/extract.py` reads Supabase (paginated) and saves one parquet snapshot.
3. `ml/eda.py` explores the snapshot and informs the cutoff decision.
4. `ml/features.py` builds leakage-safe features.
5. `ml/pipeline.py` defines a single scikit-learn `Pipeline`.
6. `ml/train.py` splits chronologically, tunes with cross-validation on the training part, evaluates once on the held-out test set, and saves the model.
7. `app/main.py` (FastAPI) loads the model and serves `/predict`.
8. The React app sends PR details to the API and shows the merge probability.

## 5. Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.11+ |
| Data | pandas, pyarrow (parquet), supabase-py, python-dotenv |
| ML | scikit-learn (Pipeline, ColumnTransformer, RandomizedSearchCV), joblib |
| API | FastAPI, Uvicorn, Pydantic |
| Database | Supabase (PostgreSQL), read-only anon key |
| Frontend | React (Vite) |
| Hosting | API on Render, React on Vercel |

Versions are pinned in `requirements.txt` (generated with `pip freeze` after installing). A scikit-learn version mismatch between training and serving can break `joblib` model loading, so training and deployment must use the same version.

## 6. EDA Findings and Features

**Findings from the snapshot**
- Merge rate varies strongly by repository: from 13.9% (`react/react-native`) and 20.7% (`expressjs/express`) up to 85.4% (`gofiber/fiber`) and 82.3% (`mui/material-ui`). The repository alone is a strong signal.
- Time to resolve is heavy-tailed: median 1.8 days, 75% within 14 days, 90% within 97 days, 95% within 199 days.
- 7,714 of 10,401 open PRs are older than 30 days, so many PRs stay open for a very long time.
- No bot PRs are present.

**Resolution cutoff (to be finalised):** a PR's label is only known once it is resolved. Recent PRs that are resolved so far are biased toward quickly resolved ones. Only PRs created at least N days before the snapshot date are used. N is chosen from the EDA (merge rate by time-to-resolve bucket and by creation month): 30 days if slow PRs behave like fast ones, otherwise about 90 days. N is a single constant in `ml/features.py`, and results can be compared for both values.

**Features available when the PR is opened:**
- Title length and keywords (`fix`, `docs`, `bump`, `WIP`), TF-IDF on title
- Repository language, stars, forks
- Hour of day and weekday opened
- Author's merge rate and repository's merge rate, computed **only from PRs that were already resolved when the current PR was opened**

**Never used as features (they reveal the outcome):** `state`, `closed_at`, `updated_at`, `merged_at`.

## 7. Modelling and Evaluation

- One scikit-learn `Pipeline`: `ColumnTransformer` (imputation, scaling, one-hot encoding, TF-IDF) then a classifier.
- Models compared: the two baselines, Logistic Regression, Random Forest, Gradient Boosting.
- Hyperparameters: 5-fold cross-validated `RandomizedSearchCV` on the training portion only.
- Final evaluation: newest 20% of eligible PRs, touched once.
- Reported: F1, ROC-AUC, precision/recall, confusion matrix, compared to both baselines. If time allows, the same experiment is repeated with a different cutoff to show how sensitive the result is.

**Results:** _to be filled after training._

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
| Unexpected bug | 500 "Something went wrong on our side." (full traceback in logs) |

## 9. Project Structure

```
pr-merge-predictor/
├── app/
│   ├── main.py          # FastAPI app: /health, /stats, /predict (planned)
│   ├── schemas.py       # Pydantic request/response models (for /predict)
│   └── db.py            # Supabase client, retries, error handling, cache
├── ml/
│   ├── extract.py       # Supabase -> data/prs_snapshot.parquet
│   ├── eda.py           # exploratory analysis of the snapshot
│   ├── features.py      # leakage-safe feature engineering
│   ├── pipeline.py      # sklearn Pipeline + ColumnTransformer
│   └── train.py         # split, CV search, test evaluation, save model
├── web/                 # React (Vite) frontend
├── data/                # gitignored (parquet snapshot)
├── models/              # trained model (joblib)
├── notebooks/           # optional
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 10. Setup

```powershell
git clone <your-repo-url>
cd pr-merge-predictor
python -m venv .venv
.venv\Scripts\Activate.ps1        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Mac/Linux: cp .env.example .env, then fill in values
```

**Environment variables (`.env`):**

```
SUPABASE_URL=
SUPABASE_ANON_KEY=
ALLOWED_ORIGINS=http://localhost:5173
```

Use the read-only **anon** key. Never commit `.env`. On Render, set the same variables in the service's Environment settings.

## 11. Usage

Run everything from the project root.

```powershell
# 1. Create the data snapshot (already done; do NOT re-run, it overwrites the file)
python -m ml.extract

# 2. Explore the snapshot
python -m ml.eda

# 3. Train, evaluate, and save the model (planned)
python -m ml.train

# 4. Run the API
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API docs.

**Render start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

## 12. API Endpoints

| Method | Path | Description | Status |
|---|---|---|---|
| GET | `/health` | Liveness check, no database call | Done |
| GET | `/stats` | Open / rejected / merged PR counts (cached) | Done, verified |
| POST | `/predict` | Merge probability for a PR described in the request body | Planned |

## 13. Roadmap and Progress

**Done**
- [x] Problem, target and label defined
- [x] Design decisions made (data flow, split, baselines, FastAPI, React, Render, Vercel)
- [x] Project description written for Coursewise
- [x] Repo structure, virtual environment, dependencies
- [x] `app/db.py` with retries, error handling and cache
- [x] `app/main.py` with `/health` and `/stats` (verified against the database)
- [x] `ml/extract.py` run: snapshot of 63,166 PRs saved
- [x] First EDA pass (repo merge rates, time to resolve, open PR ages)

**To do (in order)**
- [ ] Finish EDA: merge rate by time-to-resolve bucket and by month, per-year check; fix the cutoff
- [ ] Add CORS middleware to `app/main.py` (needed by the React app)
- [ ] `ml/features.py`: leakage-safe features
- [ ] `ml/pipeline.py`: Pipeline + ColumnTransformer
- [ ] `ml/train.py`: baselines, model comparison, CV search, chronological test
- [ ] Save model; add `/predict` with Pydantic schemas in `app/schemas.py`
- [ ] React app in `web/`: one form, a loading state (Render may be asleep), and a result view
- [ ] Deploy API on Render and React on Vercel; test cold-start behaviour
- [ ] Fill in results in this README; prepare viva notes
- [ ] Submit repo and web app links on Coursewise (due Dec 29)

## 14. Risks and Limitations

- **Weak features:** PR size, reviewers and labels are not in the database, so the model may beat the baselines only modestly. Results are reported honestly.
- **Repository dominates:** with 24 repositories whose merge rates differ a lot, the model may mostly learn "which repo". Hence the per-repo baseline. Stars and forks are snapshot-time values, so they mostly act as repository identifiers.
- **Label bias (censoring):** only resolved PRs are labeled, and many old PRs are still open. The cutoff reduces this bias but cannot remove it.
- **Possible selection in older data:** most PRs are from 2026, so older PRs in the dataset may be those recently touched, not a random sample of history. Checked in the EDA.
- **Human PRs only:** the model never saw bot PRs, so predictions for bot-authored PRs are not meaningful.
- **Serving-time features:** author and repository merge rates need a stored lookup at prediction time; unknown authors fall back to the repository rate.
- **Moving data:** the ETL keeps refreshing the database. Training always uses the fixed snapshot.
- **Cold starts:** Render's free tier sleeps after inactivity, so the first request can take a minute. The React app shows a loading state, and the API can be warmed up (or pinged on a schedule) before a demo.
- **Model file:** the trained model must be included in the deployment, with the same scikit-learn version used for training.

## 15. Open Questions

1. Final resolution cutoff (30 vs about 90 days), decided from the EDA output.
2. Are PRs from before 2026 representative (per-year merge rate and counts)?
