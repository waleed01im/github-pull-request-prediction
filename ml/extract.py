import logging
import sys
from pathlib import Path

import pandas as pd
from app import db

log = logging.getLogger("ml.extract")

OUT_PATH = Path("data/prs_snapshot.parquet")
PR_COLUMNS = "id,repo_id,number,title,state,user_login,created_at,closed_at,merged_at"
REPO_COLUMNS = "id,full_name,language,stars,forks"
DATE_COLUMNS = ["created_at", "closed_at", "merged_at"]


def build_snapshot() -> pd.DataFrame:
    prs = pd.DataFrame(db.fetch_all("pull_requests", PR_COLUMNS))
    repos = pd.DataFrame(db.fetch_all("repos", REPO_COLUMNS)).rename(columns={"id": "repo_id"})

    if prs.empty or repos.empty:
        raise RuntimeError("Got no rows from Supabase (prs=%d, repos=%d)" % (len(prs), len(repos)))

    df = prs.merge(repos, on="repo_id", how="left", validate="many_to_one")

    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], utc=True)          # None -> NaT

    df["snapshot_at"] = pd.Timestamp.now(tz="UTC")
    return df


def sanity_check(df: pd.DataFrame) -> None:
    if df["id"].duplicated().any():
        raise RuntimeError("Duplicate PR ids found: pagination problem")

    merged = df["merged_at"].notna()
    rejected = (df["state"] == "closed") & ~merged
    opened = df["state"] == "open"

    log.info("rows=%d  repos=%d", len(df), df["repo_id"].nunique())
    log.info("open=%d  rejected=%d  merged=%d", opened.sum(), rejected.sum(), merged.sum())
    log.info("rows with no repo info: %d", df["full_name"].isna().sum())

    stats = db.get_pr_stats()
    log.info("/stats says: %s  (small differences are OK if the ETL ran in between)", stats)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        df = build_snapshot()
        sanity_check(df)
    except (db.DataSourceError, RuntimeError) as exc:
        log.error("Extraction failed: %s", exc)
        return 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    log.info("Saved %s (%.1f MB)", OUT_PATH, OUT_PATH.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())