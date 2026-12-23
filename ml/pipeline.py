"""Preprocessing + model pipeline."""

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TEXT_FEATURE


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            # title ka text -> TF-IDF 
            ("title", TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=5), TEXT_FEATURE),
            # repo, language -> one-hot
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL_FEATURES),
            
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC_FEATURES),
        ],
        sparse_threshold=0,   # dense output
    )


def build_pipeline(classifier) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("classifier", classifier)])