
import re
import pandas as pd

from ml.features import KEYWORDS


def prepare_features(title, created_at, repo, history, user_login):
    created_at = pd.Timestamp(created_at).tz_convert("UTC")

    title = title or ""
    lower = title.lower()

    # Basic features
    features = {
        "title": title,
        "repo": repo["full_name"],
        "language": repo["language"],
        "title_len": len(title),
        "title_words": len(title.split()),
        "hour": created_at.hour,
        "weekday": created_at.day_of_week,
        "stars": repo["stars"],
        "forks": repo["forks"],
    }

    # Keyword features
    for name, pattern in KEYWORDS.items():
        features[f"kw_{name}"] = int(
            re.search(pattern, lower) is not None
        )

    # Repository history
    repo_history = [
        pr for pr in history
        if pr["repo_id"] == repo["id"]
    ]

    # Author history
    author_history = [
        pr for pr in history
        if pr["user_login"] == user_login
    ]

    features["repo_prior_prs"] = len(repo_history)

    features["repo_merge_rate"] = (
        sum(pr["merged_at"] is not None for pr in repo_history)
        / len(repo_history)
        if repo_history else float("nan")
    )

    features["author_prior_prs"] = len(author_history)

    features["author_merge_rate"] = (
        sum(pr["merged_at"] is not None for pr in author_history)
        / len(author_history)
        if author_history else features["repo_merge_rate"]
    )

    return pd.DataFrame([features])
