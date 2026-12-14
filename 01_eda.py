"""Explore OpenDecisions: counts, crosstabs, lengths, examples, traps and groups."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset

import config

OUT = os.path.join(config.OUT_DIR, "eda")
os.makedirs(OUT, exist_ok=True)


def parse(x):
    """Nested fields can arrive as dicts, JSON strings or arrays: convert to plain Python."""
    if isinstance(x, str) and x.strip()[:1] in ("{", "["):
        try:
            return json.loads(x)
        except ValueError:
            return x
    if isinstance(x, np.ndarray):
        return [parse(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: parse(v) for k, v in x.items() if v is not None}
    if isinstance(x, (list, tuple)):
        return [parse(v) for v in x]
    return x


def panel_agreement(p):
    """Share of the panel mean on its top option (1.0 = full agreement)."""
    mean = p.get("mean") if isinstance(p, dict) else None
    if not isinstance(mean, list) or sum(mean) <= 0:
        return np.nan
    return max(mean) / sum(mean)


def load_frame():
    """Load the dataset into a flat DataFrame."""
    ds = load_dataset(config.DATASET_ID)
    df = ds[list(ds.keys())[0]].to_pandas()
    for col in ["question", "labels", "panel", "target_probs"]:
        if col in df.columns:
            df[col] = df[col].apply(parse)
    df["qtype"] = df["question"].apply(lambda q: q.get("type"))
    df["n_options"] = df["labels"].apply(lambda v: len(v) if isinstance(v, list) else np.nan)
    df["state_chars"] = df["state"].apply(lambda s: len(s) if isinstance(s, str) else len(json.dumps(parse(s))))
    df["panel_agree"] = df["panel"].apply(panel_agreement)
    return df


def show(title, table):
    print(f"\n=== {title} ===\n{table.to_string()}")


def save_md(df, counts, path):
    """Write the key numbers to a markdown file."""
    n_trap, n_group = df["trap_answer"].notna().sum(), df["group"].notna().sum()
    lines = [f"# OpenDecisions summary", "", f"- items: {len(df)}", f"- families: {df['family'].nunique()}",
             f"- languages: {df['language'].nunique()}",
             f"- state length (chars): median {df['state_chars'].median():.0f}, "
             f"p90 {df['state_chars'].quantile(.9):.0f}, max {df['state_chars'].max()}",
             f"- options per question: median {df['n_options'].median():.0f}, max {df['n_options'].max():.0f}",
             f"- items with a trap answer: {n_trap}", f"- items in a group: {n_group} "
             f"({df['group'].nunique()} groups)", f"- mean panel agreement: {df['panel_agree'].mean():.3f}", ""]
    for name, vc in counts.items():
        lines += [f"## {name}", ""] + [f"- {k}: {v}" for k, v in vc.items()] + [""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


df = load_frame()
print(df.shape, list(df.columns))

cols = [c for c in ["family", "tier", "qtype", "language", "label_source"] if c in df.columns]
counts = {c: df[c].value_counts() for c in cols}
for c, vc in counts.items():
    show(f"{c} ({len(vc)} values)", vc)

for a, b in [("family", "tier"), ("qtype", "tier")]:
    ct = pd.crosstab(df[a], df[b], margins=True)
    show(f"{a} x {b}", ct)
    ct.to_csv(os.path.join(OUT, f"{a}_x_{b}.csv"))

# counts plots
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, c in zip(axes.flat, ["family", "tier", "qtype", "label_source"]):
    if c in counts:
        sns.barplot(x=counts[c].values, y=[str(i) for i in counts[c].index], ax=ax)
        ax.set_title(f"items by {c}")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "counts.png"), dpi=120)
plt.close()

# state length, log scale
plt.figure(figsize=(9, 4))
sns.histplot(df["state_chars"].clip(lower=1), bins=60, log_scale=True)
plt.xlabel("state length (characters, log scale)")
plt.title("State length")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "state_length.png"), dpi=120)
plt.close()
show("state length", df["state_chars"].describe(percentiles=[.5, .9, .99]))

# options per question
opts = df["n_options"].value_counts().sort_index()
show("options per question", opts)
plt.figure(figsize=(8, 4))
sns.barplot(x=opts.index.astype(int), y=opts.values)
plt.xlabel("options")
plt.title("Options per question")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "options.png"), dpi=120)
plt.close()

# panel agreement by tier
plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x="tier", y="panel_agree")
plt.title("Panel agreement by tier")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "panel_agreement.png"), dpi=120)
plt.close()

# one example per question type
for t, sub in df.groupby("qtype"):
    r = sub.iloc[0]
    print("=" * 80, f"\nTYPE {t} | family {r['family']} | tier {r['tier']} | id {r['id']}")
    print("STATE:", str(r["state"])[:500])
    print("QUESTION:", json.dumps(r["question"], ensure_ascii=False)[:600])
    print("LABELS:", r["labels"], "| EXPECTED:", r["expected"], "| TRAP:", r.get("trap_answer"))

# trap answers and groups
n_trap, n_group = df["trap_answer"].notna().sum(), df["group"].notna().sum()
print(f"\nitems with a trap answer: {n_trap}")
print(f"items in a group: {n_group} | distinct groups: {df['group'].nunique()}")
print("group sizes:", df.loc[df["group"].notna(), "group"].value_counts().value_counts().to_dict())
print(f"mean panel agreement: {df['panel_agree'].mean():.3f}")

save_md(df, counts, os.path.join(OUT, "eda_summary.md"))
print("saved to", OUT)
