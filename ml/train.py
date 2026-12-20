"""Train, compare and save the PR merge model.

run: python -m ml.train            (full run)
     python -m ml.train --quick    (fast check that everything works)

Steps
1. Chronological split from ml/features.py: oldest 80% train, newest 20% test.
2. For each model: tune on the TRAIN part only with RandomizedSearchCV and a
   time-ordered CV (TimeSeriesSplit: never train on the future to predict the past).
3. Choose the winner by cross-validated ROC-AUC (never by test score).
4. Evaluate every model once on the test part, for the report.
5. Refit the winner on all modelling rows and save it with its lookup tables.
"""
import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score

from ml.features import (CUTOFF_DAYS, FEATURE_COLUMNS, SNAPSHOT_PATH, START_DATE,
                         TEST_FRACTION, build_dataset, time_split)
from ml.pipeline import MODEL_NAMES, PARAM_DISTRIBUTIONS, RANDOM_STATE, TARGET, build_pipeline, feature_names

log = logging.getLogger("ml.train")

# scikit-learn 1.10 warns that LogisticRegression(C=...) will be renamed; harmless until 1.14.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

MODELS_DIR = Path("models")
DEPLOYABLE = ("logreg", "rf", "gb")        # baseline / repo_only are yardsticks only
MAX_MODEL_MB = 50                          # keep the file deployable


def _py(value):
    return value.item() if hasattr(value, "item") else value


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def fit_model(name: str, X: pd.DataFrame, y: pd.Series, n_iter: int, n_splits: int, n_jobs: int = 1):
    """Tune (if the model has a search space) and return (fitted model, cv_auc, best params)."""
    pipe = build_pipeline(name)
    cv = TimeSeriesSplit(n_splits=n_splits)
    space = PARAM_DISTRIBUTIONS[name]
    if space:
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring="roc_auc", cv=cv,
                                    n_jobs=n_jobs,
                                    random_state=RANDOM_STATE, refit=True)
        search.fit(X, y)
        params = {k.replace("clf__", ""): _py(v) for k, v in search.best_params_.items()}
        return search.best_estimator_, float(search.best_score_), params
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    return pipe.fit(X, y), float(scores.mean()), {}


def top_features(model, k: int = 15) -> list[dict]:
    clf = model[-1]
    if hasattr(clf, "feature_importances_"):
        scores = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        scores = clf.coef_[0]
    else:
        return []
    names = feature_names(model)
    order = np.argsort(-np.abs(scores))[:k]
    return [{"feature": str(names[i]), "score": round(float(scores[i]), 4)} for i in order]


def build_lookup(path: Path = SNAPSHOT_PATH) -> dict:
    """Repo and author history at snapshot time, used by the API at prediction time."""
    raw = pd.read_parquet(path)
    resolved = raw[raw["merged_at"].notna() | (raw["state"] == "closed")].copy()
    resolved["merged"] = resolved["merged_at"].notna().astype(int)

    repos = {}
    for name, g in resolved.groupby("full_name"):
        lang = g["language"].dropna()
        stars, forks = g["stars"].dropna(), g["forks"].dropna()
        repos[name] = {
            "n": int(len(g)), "merged": int(g["merged"].sum()),
            "language": str(lang.mode().iloc[0]) if len(lang) else None,
            "stars": float(stars.iloc[-1]) if len(stars) else None,
            "forks": float(forks.iloc[-1]) if len(forks) else None,
        }

    named = resolved.dropna(subset=["user_login"])
    by_author = named.groupby(named["user_login"].str.lower())["merged"].agg(["size", "sum"])
    authors = {login: [int(n), int(m)] for login, n, m in zip(by_author.index, by_author["size"], by_author["sum"])}
    return {"snapshot_at": str(raw["snapshot_at"].iloc[0]), "repos": repos, "authors": authors}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-iter", type=int, default=10, help="random-search candidates per model")
    parser.add_argument("--splits", type=int, default=5, help="time-ordered CV folds")
    parser.add_argument("--jobs", type=int, default=1,
                        help="parallel worker processes for the search (1 = safest; more needs more RAM, esp. on Windows)")
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--quick", action="store_true", help="2 candidates, 3 folds (smoke run)")
    args = parser.parse_args()
    if args.quick:
        args.n_iter, args.splits = 2, 3

    try:
        data = build_dataset()
    except FileNotFoundError:
        log.error("%s not found: put the snapshot parquet in data/ first.", SNAPSHOT_PATH)
        return 1
    train, test = time_split(data)
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET]
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET]
    log.info("rows=%d  train=%d (%s -> %s)  test=%d (%s -> %s)", len(data),
             len(train), train["created_at"].min().date(), train["created_at"].max().date(),
             len(test), test["created_at"].min().date(), test["created_at"].max().date())
    log.info("merge rate train=%.3f test=%.3f", y_train.mean(), y_test.mean())

    results, fitted = [], {}
    for name in args.models:
        log.info("tuning %s ...", name)
        model, cv_auc, params = fit_model(name, X_train, y_train, args.n_iter, args.splits, args.jobs)
        fitted[name] = model
        results.append({"model": name, "cv_roc_auc": cv_auc, "params": params,
                        **{f"test_{k}": v for k, v in evaluate(model, X_test, y_test).items()}})
        log.info("%s: cv AUC=%.4f  test AUC=%.4f", name, cv_auc, results[-1]["test_roc_auc"])

    table = pd.DataFrame(results).drop(columns="params")
    print("\n" + table.round(4).to_string(index=False) + "\n")

    candidates = [r for r in results if r["model"] in DEPLOYABLE]
    if not candidates:
        log.warning("no deployable model trained (choose from %s); nothing saved.", DEPLOYABLE)
        return 0
    winner = max(candidates, key=lambda r: r["cv_roc_auc"])
    name = winner["model"]
    log.info("winner by CV ROC-AUC: %s (%.4f)", name, winner["cv_roc_auc"])
    repo_only = next((r for r in results if r["model"] == "repo_only"), None)
    if repo_only and repo_only["cv_roc_auc"] >= winner["cv_roc_auc"]:
        log.warning("repo_only is as good as the winner: the other features add little.")

    tn, fp, fn, tp = confusion_matrix(y_test, fitted[name].predict(X_test)).ravel()
    importances = top_features(fitted[name])

    # Refit on all modelling rows (train + test) for deployment.
    final = clone(fitted[name]).fit(data[FEATURE_COLUMNS], data[TARGET])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODELS_DIR / "model.joblib", compress=3)
    size_mb = (MODELS_DIR / "model.joblib").stat().st_size / 1e6
    log.info("saved models/model.joblib (%.1f MB)", size_mb)
    if size_mb > MAX_MODEL_MB:
        log.warning("model is %.0f MB: shrink the search space (fewer/shallower trees) before deploying.", size_mb)

    lookup = build_lookup()
    (MODELS_DIR / "lookup.json").write_text(json.dumps(lookup, separators=(",", ":")), encoding="utf-8")
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot_at": lookup["snapshot_at"],
        "dataset": {"rows": len(data), "train_rows": len(train), "test_rows": len(test),
                    "start_date": str(START_DATE.date()), "cutoff_days": CUTOFF_DAYS,
                    "test_fraction": TEST_FRACTION,
                    "train_range": [str(train["created_at"].min().date()), str(train["created_at"].max().date())],
                    "test_range": [str(test["created_at"].min().date()), str(test["created_at"].max().date())],
                    "merge_rate_train": float(y_train.mean()), "merge_rate_test": float(y_test.mean())},
        "cv": {"folds": args.splits, "n_iter": args.n_iter, "scoring": "roc_auc", "splitter": "TimeSeriesSplit"},
        "winner": {"name": name, "cv_roc_auc": winner["cv_roc_auc"], "params": winner["params"]},
        "results": results,
        "winner_confusion_matrix_test": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "top_features": importances,
        "note": "Test metrics come from the model fit on the train part only; the saved model is refit on all rows.",
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("saved models/lookup.json (%d repos, %d authors) and models/metrics.json",
             len(lookup["repos"]), len(lookup["authors"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())