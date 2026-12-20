"""Quick EDA on the fixed snapshot.  Run (project root):  python -m ml.eda
Graphs are saved to reports/figures/ ; add --show to also open the plot windows.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ml.features import CUTOFF_DAYS, START_DATE   # same settings the model uses

SHOW = "--show" in sys.argv
if not SHOW:
    plt.switch_backend("Agg")      # headless: write PNG files, open no windows

pd.set_option("display.width", 120)
pd.set_option("display.max_rows", 100)

df = pd.read_parquet("data/prs_snapshot.parquet")
snapshot_at = df["snapshot_at"].iloc[0]

df["merged"] = df["merged_at"].notna()
df["rejected"] = (df["state"] == "closed") & ~df["merged"]
df["resolved"] = df["merged"] | df["rejected"]
end = df["closed_at"].fillna(df["merged_at"])
df["days_to_resolve"] = ((end - df["created_at"]).dt.total_seconds() / 86400).clip(lower=0)
df["age_days"] = (snapshot_at - df["created_at"]).dt.total_seconds() / 86400

res = df[df["resolved"]]
open_prs = df[df["state"] == "open"]


def section(title):
    print(f"\n== {title} ==")


section("Overview")
print("snapshot_at:", snapshot_at)
print("rows:", len(df), " resolved:", len(res), " open:", len(open_prs))
print("overall merge rate (resolved):", round(res["merged"].mean() * 100, 1), "%")

section("Date range")
print(df["created_at"].min(), "->", df["created_at"].max())

section("PRs per year")
print(df.groupby(df["created_at"].dt.year).size())

section("PRs per month (last 12)")
print(df.groupby(df["created_at"].dt.strftime("%Y-%m")).size().tail(12))

section("Merge rate per repo (resolved)")
print(res.groupby("full_name")["merged"].agg(["mean", "count"]).sort_values("count", ascending=False))

section("Merge rate per year (resolved)")
print(res.groupby(res["created_at"].dt.year)["merged"].agg(["mean", "count"]))

section("Days to resolve (resolved PRs)")
print(res["days_to_resolve"].quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(1))

section("Open PRs by age")
for d in (7, 30, 60, 90, 180):
    print(f"open and older than {d} days:", int((open_prs["age_days"] > d).sum()))

section("Merge rate by time-to-resolve bucket")
bins = [0, 1, 7, 30, 90, float("inf")]
labels = ["<1d", "1-7d", "7-30d", "30-90d", ">90d"]
bucket = pd.cut(res["days_to_resolve"], bins=bins, labels=labels, include_lowest=True)
print(res.groupby(bucket, observed=True)["merged"].agg(["mean", "count"]))

section("Merge rate by creation month (resolved, last 12)")
print(res.groupby(res["created_at"].dt.strftime("%Y-%m"))["merged"].agg(["mean", "count"]).tail(12))


# ======================================================================
# GRAPHS  (saved as PNG files in reports/figures/)
#   python -m ml.eda          -> saves the figures
#   python -m ml.eda --show   -> saves them AND opens the plot windows
# ======================================================================
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
GREEN, RED, BLUE, GREY = "#16a34a", "#dc2626", "#2563eb", "#9ca3af"
OVERALL = res["merged"].mean() * 100

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=130)
    print("saved", path)
    if not SHOW:
        plt.close(fig)


section("Graphs")

# 1. Outcomes: how balanced are the classes?
counts = pd.Series({"merged": int(df["merged"].sum()), "rejected": int(df["rejected"].sum()),
                    "open": len(open_prs)})
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(counts.index, counts.values, color=[GREEN, RED, GREY])
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_title("PR outcomes in the snapshot")
ax.set_ylabel("PRs")
save(fig, "01_outcomes")

# 2. Volume over time, with the START_DATE used for modelling
monthly = df.set_index(df["created_at"].dt.tz_localize(None)).resample("MS").size()
fig, ax = plt.subplots(figsize=(9, 4))
ax.fill_between(monthly.index, monthly.values, color=BLUE, alpha=0.3)
ax.plot(monthly.index, monthly.values, color=BLUE)
ax.axvline(START_DATE.tz_localize(None), color="black", ls="--", label=f"model START_DATE ({START_DATE.date()})")
ax.set_title("PRs opened per month")
ax.set_ylabel("PRs")
ax.legend()
save(fig, "02_prs_per_month")

# 3. Merge rate per repo: the strongest signal in the data
rate = res.groupby("full_name")["merged"].agg(["mean", "count"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(rate.index, rate["mean"] * 100, color=BLUE)
ax.axvline(OVERALL, color="black", ls="--", label=f"overall {OVERALL:.0f}%")
for y, (m, n) in enumerate(zip(rate["mean"], rate["count"])):
    ax.text(m * 100 + 1, y, f"n={n:,}", va="center", fontsize=8)
ax.set_xlim(0, 108)
ax.set_xlabel("merge rate (% of resolved PRs)")
ax.set_title("Merge rate per repo")
ax.legend(loc="lower right")
save(fig, "03_merge_rate_per_repo")

# 4. Merge rate per year: does old data behave differently? (START_DATE decision)
yearly = res.groupby(res["created_at"].dt.year)["merged"].agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(yearly.index.astype(str), yearly["mean"] * 100, color=BLUE)
ax.axhline(OVERALL, color="black", ls="--", label="overall")
for i, (m, n) in enumerate(zip(yearly["mean"], yearly["count"])):
    ax.text(i, m * 100 + 1, f"n={n:,}", ha="center", fontsize=8)
ax.set_ylim(0, 105)
ax.set_ylabel("merge rate (%)")
ax.set_title("Merge rate per year (resolved PRs)")
ax.legend()
save(fig, "04_merge_rate_per_year")

# 5. Time to resolve: where should the cutoff go?
days = res["days_to_resolve"].clip(lower=0.01)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(days, bins=np.logspace(-2, np.log10(max(days.max(), 10)), 60), color=BLUE, alpha=0.8)
ax.set_xscale("log")
for q, style in ((0.5, ":"), (0.9, "--")):
    ax.axvline(days.quantile(q), color="black", ls=style, label=f"p{int(q * 100)} = {days.quantile(q):.1f} days")
ax.axvline(CUTOFF_DAYS, color=RED, label=f"model cutoff = {CUTOFF_DAYS} days")
ax.set_xlabel("days to resolve (log scale)")
ax.set_ylabel("PRs")
ax.set_title("How long do PRs take to be resolved?")
ax.legend()
save(fig, "05_days_to_resolve")

# 6. Do slow PRs get rejected more?
by_bucket = res.groupby(bucket, observed=True)["merged"].agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(by_bucket.index.astype(str), by_bucket["mean"] * 100, color=BLUE)
ax.axhline(OVERALL, color="black", ls="--", label="overall")
for i, (m, n) in enumerate(zip(by_bucket["mean"], by_bucket["count"])):
    ax.text(i, m * 100 + 1, f"n={n:,}", ha="center", fontsize=8)
ax.set_ylim(0, 105)
ax.set_ylabel("merge rate (%)")
ax.set_xlabel("time to resolve")
ax.set_title("Merge rate by time-to-resolve bucket")
ax.legend()
save(fig, "06_merge_rate_by_resolve_time")

# 7. Open PRs by age: unknown outcomes we must leave out
ages = {f">{d}d": int((open_prs["age_days"] > d).sum()) for d in (7, 30, 60, 90, 180)}
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(ages.keys(), ages.values(), color=GREY)
for i, v in enumerate(ages.values()):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_xlabel("open for longer than")
ax.set_ylabel("open PRs")
ax.set_title("Open PRs by age")
save(fig, "07_open_prs_by_age")

# 8. Merge rate over the last 24 months: drift check for the chronological split
by_month = res.groupby(res["created_at"].dt.strftime("%Y-%m"))["merged"].agg(["mean", "count"]).tail(24)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(by_month.index, by_month["mean"] * 100, marker="o", color=BLUE)
ax.axhline(OVERALL, color="black", ls="--", label="overall")
ax.set_ylim(0, 100)
ax.set_ylabel("merge rate (%)")
ax.set_title("Merge rate by creation month (resolved PRs, last 24 months)")
ax.tick_params(axis="x", rotation=60)
ax.legend()
save(fig, "08_merge_rate_by_month")

# 9. Share of PRs still open, by creation month: are old open PRs stale labels?
open_share = df.groupby(df["created_at"].dt.strftime("%Y-%m"))["state"].apply(lambda s: (s == "open").mean()).tail(24)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(open_share.index, open_share * 100, marker="o", color=GREY)
ax.set_ylabel("still open (%)")
ax.set_title("Share of PRs still open, by creation month (last 24 months)")
ax.tick_params(axis="x", rotation=60)
save(fig, "09_open_share_by_month")

# 10. Weekday effect (a model feature)
weekday = res.groupby(res["created_at"].dt.day_name())["merged"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]) * 100
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(weekday.index.str[:3], weekday.values, color=BLUE)
ax.axhline(OVERALL, color="black", ls="--", label="overall")
ax.set_ylim(0, 100)
ax.set_ylabel("merge rate (%)")
ax.set_title("Merge rate by weekday opened (UTC)")
ax.legend()
save(fig, "10_merge_rate_by_weekday")

if SHOW:
    plt.show()