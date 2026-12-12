# PR Merge Predictor

Predict whether a GitHub pull request will be **merged** or **rejected** (closed without merge), using only information available at the moment the PR is opened. End-to-end machine learning project: data extraction, leakage-safe feature engineering, a scikit-learn Pipeline with cross-validated hyperparameter search, honest chronological evaluation, and a FastAPI service that serves predictions.

> Course project: Programming for AI (Project 2: scikit-learn ML Pipeline).
> Data comes from my earlier project, **GitHub Activity Tracker** (ETL + EDA), which collects PR data from the GitHub REST API into Supabase (PostgreSQL).

---

## 1. Problem Statement

Given a newly opened pull request, estimate the probability that it will be merged.

- **Task:** binary classification (`merged` vs `rejected`)
- **Label:** `merged = merged_at IS NOT NULL`; `rejected = state = 'closed' AND merged_at IS NULL`
- **Open PRs are excluded** from modelling because their outcome is not known yet.

## 2. Dataset

| Item | Value |
|---|---|
| Source | GitHub REST API, collected by the GitHub Activity Tracker ETL pipeline |
| Storage | Supabase (PostgreSQL), tables `pull_requests` and `repos` |
| Total PRs | ~60,700 (open 9,755 / rejected 20,468 / merged 30,452) |
| Labeled PRs (used for modelling) | ~50,900 |
| Class balance | ~60% merged / ~40% rejected |
| Bot PRs | Kept, flagged with an `is_bot` feature |

A **fixed snapshot** (parquet) is taken once so that results are reproducible, even though the live database keeps growing.

Snapshot taken 2026-12-13 (63,166 PRs, 24 repositories)

> Note: counts above come from a direct SQL check on the database at the time of writing. Update them after the final snapshot.

## 3. Key Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Data flow | Training reads Supabase directly, saves a parquet snapshot; FastAPI only serves predictions | Training does not depend on a running API; test set stays fixed |
| Target | PR merge prediction only | One problem, explained in depth |
| Split | Chronological: newest 20% held out as test | Mirrors real use (train on past, predict future); more honest than random split |
| Bots | Included with `is_bot` feature; metrics reported with and without bots | Bot PRs can inflate scores; reporting both keeps results honest |
| Metrics | F1, ROC-AUC, precision/recall (not accuracy alone) | Majority-class baseline is already ~60% accurate |
| Cutoff | Only PRs old enough to have resolved (see Section 6) | Avoids bias toward fast-resolving PRs |

## 4. Architecture and Flow

```mermaid
flowchart LR
    A[GitHub REST API] --> B[Project 1 ETL]
    B --> C[(Supabase PostgreSQL)]
    C -->|ml/extract.py via app/db.py| D[data/prs_snapshot.parquet]
    D --> E[ml/features.py]
    E --> F[ml/pipeline.py<br/>ColumnTransformer + classifier]
    F --> G[ml/train.py<br/>RandomizedSearchCV, chronological test]
    G --> H[models/model.joblib]
    H --> I[FastAPI app/main.py]
    C -->|stats| I
    J[Web app / client] -->|POST /predict| I
```

**Flow in words:**
1. Project 1's pipeline keeps Supabase updated with PRs from GitHub.
2. `ml/extract.py` reads Supabase (paginated) and saves one parquet snapshot.
3. `ml/features.py` builds leakage-safe features.
4. `ml/pipeline.py` defines a single scikit-learn `Pipeline`.
5. `ml/train.py` splits chronologically, tunes with cross-validation on the training part, evaluates once on the held-out test set, and saves the model.
6. `app/main.py` (FastAPI) loads the model and serves `/predict`.

## 5. Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.11+ |
| Data | pandas, pyarrow (parquet), supabase-py, python-dotenv |
| ML | scikit-learn (Pipeline, ColumnTransformer, RandomizedSearchCV), joblib |
| API | FastAPI, Uvicorn, Pydantic |
| Database | Supabase (PostgreSQL), read-only anon key |
| Frontend | To be decided (Streamlit, plain HTML, or React) |
| Hosting | To be decided |

Pin exact versions in `requirements.txt`. A scikit-learn version mismatch between training and serving can break `joblib` model loading.

## 6. Features and Leakage Prevention

**Features available when the PR is opened:**
- Title length and keywords (`fix`, `docs`, `bump`, `WIP`), TF-IDF on title
- `is_bot`
- Repository language, stars, forks
- Hour of day and weekday opened
- Author's merge rate and repository's merge rate, computed **only from PRs created before the current PR**

**Never used as features (they reveal the outcome):** `state`, `closed_at`, `updated_at`, `merged_at`.

**Resolution cutoff:** only PRs created at least ~30 days before the snapshot date are used, because recent PRs that are still open would bias the test set toward quickly resolved ones. The exact cutoff is a constant in `ml/features.py` and can be tuned after EDA of time-to-resolve.

## 7. Modelling and Evaluation

- One scikit-learn `Pipeline`: `ColumnTransformer` (imputation, scaling, one-hot encoding, TF-IDF) then a classifier.
- Models compared: majority-class baseline, Logistic Regression, Random Forest, Gradient Boosting.
- Hyperparameters: 5-fold cross-validated `RandomizedSearchCV` on the training portion only.
- Final evaluation: newest 20% of PRs, touched once.
- Reported: F1, ROC-AUC, precision/recall, confusion matrix; with and without bot PRs; compared to the baseline.

**Results:** _to be filled after training._

## 8. Project Structure

```
pr-merge-predictor/
├── app/
│   ├── main.py          # FastAPI app: /health, /stats, /predict
│   ├── schemas.py       # Pydantic request/response models
│   └── db.py            # Supabase client + paginated reads
├── ml/
│   ├── extract.py       # Supabase -> data/prs_snapshot.parquet
│   ├── features.py      # leakage-safe feature engineering
│   ├── pipeline.py      # sklearn Pipeline + ColumnTransformer
│   └── train.py         # split, CV search, test evaluation, save model
├── data/                # gitignored (parquet snapshot)
├── models/              # trained model (joblib)
├── notebooks/           # optional EDA
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 9. Setup

```bash
git clone <your-repo-url>
cd pr-merge-predictor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in your values
```

**Environment variables (`.env`):**

```
SUPABASE_URL=
SUPABASE_ANON_KEY=
```

## 10. Usage

```bash
# 1. Create the data snapshot
python -m ml.extract

# 2. Train, evaluate, and save the model
python -m ml.train

# 3. Run the API
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API docs.

## 11. API Endpoints

| Method | Path | Description | Status |
|---|---|---|---|
| GET | `/health` | Service health check | Planned |
| GET | `/stats` | Open / rejected / merged PR counts from the database | Planned |
| POST | `/predict` | Merge probability for a PR described in the request body | Planned |

## 12. Roadmap and Progress

**Done**
- [x] Problem, target and label defined
- [x] Dataset verified by SQL (open 9,755 / rejected 20,468 / merged 30,452)
- [x] Design decisions made (data flow, split, bots, metrics)
- [x] Project description written for Coursewise
- [ok] Submit the project description on Coursewise (confirm)
- [ok] Create new GitHub repo and folder structure, `.gitignore`, `.env.example`, `requirements.txt`
- [ok] `app/db.py`: Supabase client with paginated reads (1000 rows per page)
- [ok] `app/main.py`: `/health` and `/stats`; verify counts match the SQL numbers
- [ok] `ml/extract.py`: save parquet snapshot; print sanity counts

**To do (in order)**
- [ ] Quick EDA: time-to-resolve distribution, bot share, class balance; fix the cutoff date
- [ ] `ml/features.py`: leakage-safe features
- [ ] `ml/pipeline.py`: Pipeline + ColumnTransformer
- [ ] `ml/train.py`: baseline, model comparison, CV search, chronological test
- [ ] Save model; add `/predict` endpoint with Pydantic schemas
- [ ] Web app frontend (decide: Streamlit, HTML, or React)
- [ ] Deploy API and web app; test cold-start behaviour
- [ ] Fill in results in this README; prepare viva notes
- [ ] Submit repo and web app links on Coursewise (due Dec 29)

## 13. Risks and Limitations

- **Weak features:** PR size, reviewers and labels are not in the database, so the model may beat the baseline only modestly. Results are reported honestly against the baseline.
- **Stale labels:** if the ETL does not refresh old PRs, some PRs may remain `open` in the database after being merged. Needs verification.
- **Bot PRs:** can inflate performance; mitigated by `is_bot` feature and dual reporting.
- **Dependency:** the data depends on the Project 1 database being available; the local snapshot removes this risk during training.
- **Deployment:** free hosting tiers may sleep and respond slowly on the first request; the model file must ship with the deployment.

## Decision Log

Snapshot final: 63,166 PRs, 24 repos, 2026-12-13. Dobara extract nahi karna.
vercel py deploy react.
Agla kaam: EDA se cutoff tay karna.

## 14. Open Questions

1. Frontend choice: Streamlit, plain HTML, or React?
2. Hosting platform for the API and web app?
3. Final resolution cutoff date?
4. Does the ETL refresh/upsert old PRs?
5. Cutoff date: EDA ke output ke baad.
