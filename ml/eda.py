import pandas as pd

pd.set_option("display.width", 120)

df = pd.read_parquet("data/prs_snapshot.parquet")
snapshot_at = df["snapshot_at"].iloc[0]

df["is_bot"] = df["user_login"].fillna("").str.endswith("[bot]")
df["merged"] = df["merged_at"].notna()
df["rejected"] = (df["state"] == "closed") & ~df["merged"]
df["resolved"] = df["merged"] | df["rejected"]
end = df["closed_at"].fillna(df["merged_at"])
df["days_to_resolve"] = (end - df["created_at"]).dt.total_seconds() / 86400
df["age_days"] = (snapshot_at - df["created_at"]).dt.total_seconds() / 86400

res = df[df["resolved"]]

print("== Date range ==")
print(df["created_at"].min(), "->", df["created_at"].max())

print("\n== PRs per month (last 12) ==")
print(df.groupby(df["created_at"].dt.strftime("%Y-%m")).size().tail(12))

print("\n== Bots ==")
print("bot share (all PRs):", round(df["is_bot"].mean() * 100, 1), "%")
print("merge rate, resolved PRs:\n", res.groupby("is_bot")["merged"].agg(["mean", "count"]))

print("\n== Merge rate per repo (resolved) ==")
print(res.groupby("full_name")["merged"].agg(["mean", "count"]).sort_values("count", ascending=False))

print("\n== Days to resolve (resolved PRs) ==")
print(res["days_to_resolve"].quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(1))

print("\n== Open PRs by age ==")
open_prs = df[df["state"] == "open"]
for d in (7, 30, 60, 90, 180):
    print(f"open and older than {d} days:", int((open_prs["age_days"] > d).sum()))