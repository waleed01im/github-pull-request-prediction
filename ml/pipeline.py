"""scikit-learn Pipeline: preprocessing (ColumnTransformer) + classifier.

One shared preprocessor is used for every model so the comparison is fair.
Model definitions and their search spaces live here; ml/train.py runs them.
Column lists come from ml/features.py (the single source of truth).
"""
import logging
import sys

import numpy as np
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ml.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, TEXT_FEATURE

log = logging.getLogger("ml.pipeline")

TARGET = "target"
RANDOM_STATE = 42
TFIDF_MAX_FEATURES = 300       # titles are a weak signal: keep the matrix small
MIN_CATEGORY_COUNT = 30        # rarer repos / languages are grouped together

# Column groups: every numeric feature from features.py goes into exactly one.
LOG_COLUMNS = ["stars", "forks", "title_len", "title_words", "author_prior_prs", "repo_prior_prs"]
TIME_COLUMNS = ["hour", "weekday"]                 # treated as categories, not as numbers
PLAIN_COLUMNS = [c for c in NUMERIC_FEATURES if c not in LOG_COLUMNS + TIME_COLUMNS]
assert set(LOG_COLUMNS + TIME_COLUMNS) <= set(NUMERIC_FEATURES), "column lists out of sync with features.py"

MODEL_NAMES = ("baseline", "repo_only", "logreg", "rf", "gb")


def build_preprocessor() -> ColumnTransformer:
    # Skewed counts (stars, PR counts, title length): log1p then scale.
    log_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    # Rates and keyword flags (rates are NaN when there is no history yet).
    plain_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_COUNT)),
    ])
    title = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1, 2),
                            min_df=10, strip_accents="unicode", sublinear_tf=True)
    return ColumnTransformer([
        ("log_num", log_numeric, LOG_COLUMNS),
        ("num", plain_numeric, PLAIN_COLUMNS),
        ("time", OneHotEncoder(handle_unknown="ignore"), TIME_COLUMNS),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("title", title, TEXT_FEATURE),           # a string, not a list: TF-IDF wants 1-D text
    ])


def _classifier(name: str):
    if name == "baseline":                         # always predicts the majority class
        return DummyClassifier(strategy="prior")
    if name in ("repo_only", "logreg"):
        return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                      random_state=RANDOM_STATE)
    if name == "gb":
        return GradientBoostingClassifier(random_state=RANDOM_STATE)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def build_pipeline(name: str) -> Pipeline:
    """Full pipeline for one model. `repo_only` uses just repo_merge_rate (an honest
    yardstick: how much do the other features add beyond 'which repo is it')."""
    if name == "repo_only":
        prep = ColumnTransformer([("rate", SimpleImputer(strategy="median"), ["repo_merge_rate"])])
    else:
        prep = build_preprocessor()
    return Pipeline([("prep", prep), ("clf", _classifier(name))])


# Search spaces for RandomizedSearchCV (keys are pipeline parameter names).
# Forest/boosting sizes are capped so model.joblib stays small enough to deploy.
PARAM_DISTRIBUTIONS = {
    "baseline": {},
    "repo_only": {},
    "logreg": {
        "clf__C": loguniform(1e-3, 1e2),
        "clf__class_weight": [None, "balanced"],
    },
    "rf": {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [10, 20, 30],
        "clf__min_samples_leaf": [3, 5, 10, 20],
        "clf__max_features": ["sqrt", 0.3],
        "clf__class_weight": [None, "balanced_subsample"],
    },
    "gb": {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": loguniform(0.02, 0.3),
        "clf__max_depth": [2, 3, 4],
        "clf__subsample": [0.7, 0.85, 1.0],
        "clf__min_samples_leaf": [5, 20, 50],
    },
}


def feature_names(fitted: Pipeline) -> np.ndarray:
    """Names of the columns the classifier sees (for feature importances)."""
    return fitted[:-1].get_feature_names_out()


def main() -> int:
    """Smoke test: every pipeline must fit and predict. NOT the final evaluation:
    it uses only the oldest 5,000 rows, never the real test set (newest 20%)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from ml.features import build_dataset
    try:
        df = build_dataset().head(5000)
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1

    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    log.info("smoke test on %d rows (train %d / test %d)", len(df), len(train), len(test))
    for name in MODEL_NAMES:
        model = build_pipeline(name).fit(train[FEATURE_COLUMNS], train[TARGET])
        proba = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        pred = model.predict(test[FEATURE_COLUMNS])
        log.info("%-9s features=%-4d F1=%.3f AUC=%.3f", name, len(feature_names(model)),
                 f1_score(test[TARGET], pred, zero_division=0), roc_auc_score(test[TARGET], proba))
    return 0


if __name__ == "__main__":
    sys.exit(main())
