"""Leakage-safe features + chronological split for the PR merge model.
run: python -m ml.features
"""
from pathlib import Path

import numpy as np
import pandas as pd

SNAPSHOT_PATH = Path("data/prs_snapshot.parquet")

START_DATE = pd.Timestamp("2026-01-01", tz="UTC")   # sirf 2026 ki PRs
CUTOFF_DAYS = 90                                    # 90 din purani PRs
TEST_FRACTION = 0.20                                # sabse nayi 20% test

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

KEYWORDS = {
    "fix": r"\bfix",
    "docs": r"\bdocs?\b|documentation",
    "bump": r"\bbump|\bdependenc|\bupdate dep",
    "wip": r"\bwip\b|\bdraft\b",
    "test": r"\btests?\b",
    "refactor": r"\brefactor",
    "feat": r"\bfeat|\badd\b",
}

TEXT_FEATURE = "title"
CATEGORICAL_FEATURES = ["repo", "language"]
NUMERIC_FEATURES = (
    ["title_len", "title_words", "hour", "weekday", "stars", "forks",
     "repo_prior_prs", "repo_merge_rate", "author_prior_prs", "author_merge_rate"]
    + [f"kw_{name}" for name in KEYWORDS]
)
FEATURE_COLUMNS = [TEXT_FEATURE] + CATEGORICAL_FEATURES + NUMERIC_FEATURES


FORBIDDEN = {"state", "closed_at", "merged_at", "resolved_at", "merged", "rejected", "target"}
assert not FORBIDDEN & set(FEATURE_COLUMNS), "leakage: forbidden column in features"


def add_prior_stats(target: pd.DataFrame, history: pd.DataFrame, key: str, name: str) -> None:
    n_prior = pd.Series(0.0, index=target.index)
    n_merged = pd.Series(0.0, index=target.index)
    history_by_key = {k: g.sort_values("resolved_s") for k, g in history.groupby(key)}

    for k, rows in target.groupby(key):
        hist = history_by_key.get(k)
        if hist is None:
            continue
        resolved_s = hist["resolved_s"].to_numpy()
        cum_merged = np.cumsum(hist["merged"].to_numpy())

        pos = np.searchsorted(resolved_s, rows["created_s"].to_numpy(), side="left")
        n_prior.loc[rows.index] = pos
        n_merged.loc[rows.index] = np.where(pos > 0, cum_merged[np.maximum(pos - 1, 0)], 0)

    target[f"{name}_prior_prs"] = n_prior
    target[f"{name}_merge_rate"] = (n_merged / n_prior).where(n_prior > 0)   # history nahi to NaN


def build_dataset() -> pd.DataFrame:
    df = pd.read_parquet(SNAPSHOT_PATH)
    snapshot_at = df["snapshot_at"].iloc[0]

    df["merged"] = df["merged_at"].notna()
    df["rejected"] = (df["state"] == "closed") & ~df["merged"]
    df["resolved"] = df["merged"] | df["rejected"]
    df["resolved_at"] = df["closed_at"].fillna(df["merged_at"])
    df["created_s"] = (df["created_at"] - EPOCH).dt.total_seconds()
    df["resolved_s"] = (df["resolved_at"] - EPOCH).dt.total_seconds()

    # History: snapshot ki saari resolved PRs 
    history = df[df["resolved"] & df["resolved_s"].notna()]


    cutoff = snapshot_at - pd.Timedelta(days=CUTOFF_DAYS)
    data = df[df["resolved"] & (df["created_at"] >= START_DATE) & (df["created_at"] < cutoff)]
    data = data.sort_values(["created_at", "id"]).reset_index(drop=True)

    # Basic features
    title = data["title"].fillna("")
    lower = title.str.lower()
    data["title_len"] = title.str.len()
    data["title_words"] = title.str.split().str.len()
    for kw, pattern in KEYWORDS.items():
        data[f"kw_{kw}"] = lower.str.contains(pattern, regex=True).astype(int)
    data["hour"] = data["created_at"].dt.hour
    data["weekday"] = data["created_at"].dt.day_of_week
    data["repo"] = data["full_name"]

    # History-based features (leakage-safe)
    add_prior_stats(data, history, "repo_id", "repo")
    add_prior_stats(data, history, "user_login", "author")
    data["author_merge_rate"] = data["author_merge_rate"].fillna(data["repo_merge_rate"])

    data["target"] = data["merged"].astype(int)
    return data


def time_split(data: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    split_at = int(len(data) * (1 - test_fraction))
    return data.iloc[:split_at], data.iloc[split_at:]


if __name__ == "__main__":
    data = build_dataset()
    train, test = time_split(data)

    print("modelling rows:", len(data), " merge rate:", round(data["target"].mean() * 100, 1), "%")
    print("created range:", data["created_at"].min(), "->", data["created_at"].max())
    print("train:", len(train), train["created_at"].min().date(), "->", train["created_at"].max().date(),
          " merge rate:", round(train["target"].mean() * 100, 1), "%")
    print("test: ", len(test), test["created_at"].min().date(), "->", test["created_at"].max().date(),
          " merge rate:", round(test["target"].mean() * 100, 1), "%")
    print("\nmissing values per feature:")
    print(data[FEATURE_COLUMNS].isna().sum()[lambda s: s > 0])
    print("\nsample:")
    print(data[["title", "repo", "title_len", "repo_merge_rate", "author_prior_prs",
                "author_merge_rate", "target"]].head())