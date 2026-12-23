"""Train, tune (cross-validation), evaluate once on the test set, and save the model.
Run :  python -m ml.train
"""
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from ml.features import FEATURE_COLUMNS, build_dataset, time_split
from ml.pipeline import build_pipeline

log = logging.getLogger("ml.train")

MODEL_PATH = Path("models/model.joblib")
META_PATH = Path("models/model_meta.json")
MIN_ROWS = 1000   
N_ITER = 4        # parameter combinations to try per model

MODELS = {
    "logistic_regression": (
        LogisticRegression(max_iter=2000),
        {"classifier__C": [0.01, 0.1, 1, 10, 100]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=42),
        {"classifier__n_estimators": [100, 200],
         "classifier__max_depth": [10, 20, None],
         "classifier__min_samples_leaf": [1, 5]},
    ),
    "gradient_boosting": (
        HistGradientBoostingClassifier(random_state=42),
        {"classifier__learning_rate": [0.05, 0.1, 0.2],
         "classifier__max_depth": [3, 5, None]},
    ),
}


class TrainingError(Exception):
    """An error whose message is clear enough to show to the user as is."""


# ---------- Step 1: load the data ----------
def load_data() -> pd.DataFrame:
    try:
        data = build_dataset()
    except FileNotFoundError as exc:
        raise TrainingError("Snapshot not found. Run `python -m ml.extract` first.") from exc
    except (KeyError, ValueError) as exc:
        raise TrainingError(f"Snapshot has unexpected columns or values: {exc}") from exc
    except OSError as exc:
        raise TrainingError(f"Could not read the snapshot file: {exc}") from exc

    if len(data) < MIN_ROWS:
        raise TrainingError(f"Only {len(data)} rows found, at least {MIN_ROWS} are needed.")
    return data


# ---------- Step 2: chronological train / test split ----------
def split(data: pd.DataFrame):
    train, test = time_split(data)
    for part_name, part in (("train", train), ("test", test)):
        if part["target"].nunique() < 2:
            raise TrainingError(f"The {part_name} set contains only one class, cannot train a model.")
    return train, test


# ---------- Step 3: tune every model with cross-validation ----------
def tune(X_train, y_train) -> dict:
    cv = TimeSeriesSplit(n_splits=5)
    searches = {}
    for name, (model, params) in MODELS.items():
        log.info("tuning %s ...", name)
        try:
            search = RandomizedSearchCV(
                build_pipeline(model), params, n_iter=N_ITER,
                scoring="roc_auc", cv=cv, n_jobs=-1, random_state=42,
            )
            search.fit(X_train, y_train)
        except MemoryError:
            log.error("%s: out of memory, skipping this model", name)
            continue
        except Exception as exc:   # any other problem: skip this model, keep the others going
            log.error("%s failed (%s: %s), skipping", name, type(exc).__name__, exc)
            continue
        searches[name] = search
        log.info("%s: CV roc_auc = %.4f, params = %s", name, search.best_score_, search.best_params_)

    if not searches:
        raise TrainingError("No model could be trained. See the errors above.")
    return searches


# ---------- Step 4: evaluate once on the test set, then save ----------
def evaluate(y_true, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def test_report(best_name, best, train, test) -> dict:
    """Two baselines plus the selected model, all on the test set."""
    y_test = test["target"]
    train_rate = train["target"].mean()
    repo_rate = train.groupby("repo")["target"].mean()
    try:
        return {
            "baseline: always merged": evaluate(y_test, np.ones(len(test))),
            "baseline: per-repo rate": evaluate(
                y_test, test["repo"].map(repo_rate).fillna(train_rate).to_numpy()),
            f"model: {best_name}": evaluate(y_test, best.predict_proba(test[FEATURE_COLUMNS])[:, 1]),
        }
    except (ValueError, KeyError) as exc:
        raise TrainingError(f"Test evaluation failed: {exc}") from exc


def save(best, best_name, searches, scores) -> None:
    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_PATH.with_suffix(".tmp")
        joblib.dump(best, tmp)
        tmp.replace(MODEL_PATH)   # write to a temp file first so a crash cannot leave a half-written model
        meta = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
            "model": best_name,
            "cv_roc_auc": {n: round(float(s.best_score_), 4) for n, s in searches.items()},
            "test_metrics": {k: {m: round(float(x), 4) for m, x in v.items()} for k, v in scores.items()},
        }
        META_PATH.write_text(json.dumps(meta, indent=2))
    except (OSError, TypeError, ValueError) as exc:
        raise TrainingError(f"Could not save the model: {exc}") from exc


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        data = load_data()
        train, test = split(data)
        log.info("train=%d  test=%d", len(train), len(test))

        searches = tune(train[FEATURE_COLUMNS], train["target"])
        best_name = max(searches, key=lambda n: searches[n].best_score_)   # chosen by CV score, without looking at the test set
        log.info("best model by CV: %s", best_name)

        scores = test_report(best_name, searches[best_name].best_estimator_, train, test)
        print("\n== Test set (newest 20%), evaluated once ==")
        print(pd.DataFrame(scores).T.round(3))

        save(searches[best_name].best_estimator_, best_name, searches, scores)
        log.info("saved %s and %s", MODEL_PATH, META_PATH)
        return 0
    except TrainingError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.warning("Stopped by user (Ctrl+C).")
        return 130
    except Exception:   # anything we did not expect: full traceback goes to the log
        log.exception("Unexpected error")
        return 2


if __name__ == "__main__":
    sys.exit(main())