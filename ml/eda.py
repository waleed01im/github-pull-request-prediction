"""Quick EDA on the fixed snapshot.  Run (project root):  python -m ml.eda"""
import pandas as pd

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