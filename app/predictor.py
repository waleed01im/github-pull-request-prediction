"""Turns one API request into the SAME feature row the model was trained on.

At training time the history features (repo/author merge rate) were computed from the
snapshot. A visitor cannot type those in, so ml/train.py saved models/lookup.json and
this module looks them up. Column names and keyword patterns are imported from
ml/features.py so training and serving can never drift apart.
"""
import json
import logging
import re
import threading
import sys 
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.features import FEATURE_COLUMNS, KEYWORDS

log = logging.getLogger("app.predictor")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
THRESHOLD = 0.5
_KEYWORD_PATTERNS = {name: re.compile(pattern) for name, pattern in KEYWORDS.items()}


class ModelNotAvailable(Exception):
    """model.joblib / lookup.json / metrics.json missing or unreadable (HTTP 503)."""


class UnknownRepo(Exception):
    """The repo is not one of the 24 the model was trained on (HTTP 422)."""


class Predictor:
    def __init__(self, models_dir: Path = MODELS_DIR):
        try:
            self.model = joblib.load(models_dir / "model.joblib")
            self.lookup = json.loads((models_dir / "lookup.json").read_text(encoding="utf-8"))
            self.metrics = json.loads((models_dir / "metrics.json").read_text(encoding="utf-8"))
        except Exception as exc:                      # missing file, version mismatch, bad JSON
            raise ModelNotAvailable(f"could not load model files: {exc}") from exc
        self.name = self.metrics["winner"]["name"]
        self._repos_lower = {name.lower(): name for name in self.lookup["repos"]}

    # -- helpers -----------------------------------------------------------------
    def _find_repo(self, repo: str) -> str:
        name = self._repos_lower.get(repo.strip().lower())
        if name is None:
            raise UnknownRepo(f"'{repo}' is not a supported repository. Pick one from the list.")
        return name

    def _author_stats(self, author: str | None):
        """(prior PRs, merged PRs) for a login, or (0, 0) when we have never seen it."""
        if not author:
            return 0, 0
        n, merged = self.lookup["authors"].get(author.lower(), [0, 0])
        return int(n), int(merged)

    # -- feature row ---------------------------------------------------------------
    def build_row(self, repo: str, title: str, author: str | None, opened_at: datetime | None):
        repo_name = self._find_repo(repo)
        info = self.lookup["repos"][repo_name]

        opened = opened_at or datetime.now(timezone.utc)
        opened = opened.replace(tzinfo=timezone.utc) if opened.tzinfo is None else opened.astimezone(timezone.utc)

        lower = title.lower()
        repo_n, repo_merged = int(info["n"]), int(info["merged"])
        repo_rate = repo_merged / repo_n if repo_n > 0 else np.nan

        author_n, author_merged = self._author_stats(author)
        # same rule as training: no author history -> fall back to the repo rate
        author_rate = author_merged / author_n if author_n > 0 else repo_rate

        row = {
            "title": title,
            "repo": repo_name,
            "language": info.get("language") or np.nan,
            "title_len": len(title),
            "title_words": len(title.split()),
            "hour": opened.hour,
            "weekday": opened.weekday(),               # Monday = 0, same as pandas day_of_week
            "stars": info.get("stars") if info.get("stars") is not None else np.nan,
            "forks": info.get("forks") if info.get("forks") is not None else np.nan,
            "repo_prior_prs": repo_n,
            "repo_merge_rate": repo_rate,
            "author_prior_prs": author_n,
            "author_merge_rate": author_rate,
        }
        for name, pattern in _KEYWORD_PATTERNS.items():
            row[f"kw_{name}"] = int(bool(pattern.search(lower)))

        frame = pd.DataFrame([row])[FEATURE_COLUMNS]      # exact training column order
        facts = {
            "repo_merge_rate": None if np.isnan(repo_rate) else round(float(repo_rate), 4),
            "repo_prs": repo_n,
            "author_known": author_n > 0,
            "author_prs": author_n,
            "author_merge_rate": round(author_merged / author_n, 4) if author_n > 0 else None,
        }
        return frame, facts

    # -- public API ----------------------------------------------------------------
    def predict(self, repo: str, title: str, author: str | None, opened_at: datetime | None) -> dict:
        frame, facts = self.build_row(repo, title, author, opened_at)
        probability = float(self.model.predict_proba(frame)[0, 1])
        return {
            "merged_probability": round(probability, 4),
            "prediction": "merged" if probability >= THRESHOLD else "rejected",
            "model": self.name,
            **facts,
        }

    def repos(self) -> list[dict]:
        out = [
            {"name": name, "language": info.get("language"), "prs": int(info["n"]),
             "merge_rate": round(info["merged"] / info["n"], 4) if info["n"] else 0.0}
            for name, info in self.lookup["repos"].items()
        ]
        return sorted(out, key=lambda r: r["name"].lower())

    def info(self) -> dict:
        by_model = {r["model"]: r for r in self.metrics["results"]}
        winner, baseline = by_model.get(self.name, {}), by_model.get("baseline", {})
        return {
            "model": self.name,
            "trained_at": self.metrics["trained_at"],
            "snapshot_at": self.metrics["snapshot_at"],
            "train_rows": self.metrics["dataset"]["train_rows"],
            "test_rows": self.metrics["dataset"]["test_rows"],
            "test_roc_auc": winner.get("test_roc_auc"),
            "test_f1": winner.get("test_f1"),
            "baseline_roc_auc": baseline.get("test_roc_auc"),
            "note": self.metrics.get("note", ""),
        }


_predictor: Predictor | None = None
_lock = threading.Lock()


def get_predictor() -> Predictor:
    """Load once, reuse for every request. Raises ModelNotAvailable if files are missing."""
    global _predictor
    if _predictor is None:
        with _lock:
            if _predictor is None:
                _predictor = Predictor()
                log.info("model '%s' loaded (%d repos, %d authors)", _predictor.name,
                         len(_predictor.lookup["repos"]), len(_predictor.lookup["authors"]))
    return _predictor


if __name__ == "__main__":
    # Try the predictor from the terminal (project root, venv active):
    #   python -m app.predictor ansible/awx "Fix crash when config is empty"
    #   python -m app.predictor ansible/awx "Fix crash when config is empty" some-github-login

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if len(sys.argv) < 3:
        sys.exit('usage: python -m app.predictor <repo> "<title>" [author]')
    repo, title = sys.argv[1], sys.argv[2]
    author = sys.argv[3] if len(sys.argv) > 3 else None
    try:
        print(get_predictor().predict(repo, title, author, None))
    except UnknownRepo as exc:
        sys.exit(str(exc))