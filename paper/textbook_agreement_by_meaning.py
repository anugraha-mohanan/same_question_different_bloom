"""Textbook agreement by meaning: agreement with the textbook label, split by whether the rewrite kept the meaning.

Uses the saved predictions (results/level_table_official.csv) and the agreed meaning labels.
    python paper/textbook_agreement_by_meaning.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from rewrite_bloom import mean_ci  # noqa: E402

table = pd.read_csv(os.path.join(ROOT, "results", "level_table_official.csv"))
labels = pd.read_csv(os.path.join(ROOT, "data", "official_run_2026-11-07", "labels",
                                  "rewrite_check_consensus_labels.csv"), encoding="utf-8-sig")

test = table[table["split"] == "test"]
pred = test.pivot(index="id", columns="version", values="bert_level")
reference = pred["direct"]                       # the classifier's label for the textbook wording
wide = pd.DataFrame({"informal": (pred["student"] == reference).astype(float),
                     "rewritten": (pred["student rewritten"] == reference).astype(float)})
wide = wide.join(labels.set_index("id")["your_meaning"].rename("meaning"))
assert len(wide) == 48 and wide["meaning"].notna().all()

wide["outcome"] = np.select(
    [(wide.informal == 1) & (wide.rewritten == 1), (wide.informal == 0) & (wide.rewritten == 1),
     (wide.informal == 1) & (wide.rewritten == 0)],
    ["kept", "gained", "lost"], "never")

groups = {"All 48": wide, "Meaning kept": wide[wide.meaning == "Same"], "Meaning changed": wide[wide.meaning == "Changed"]}
rows = []
for name, g in groups.items():
    c = g["outcome"].value_counts()
    rows.append({"group": name, "n": len(g), "kept": c.get("kept", 0), "gained": c.get("gained", 0),
                 "lost": c.get("lost", 0), "never": c.get("never", 0),
                 "before": int(g.informal.sum()), "after": int(g.rewritten.sum()),
                 "net": int(g.rewritten.sum() - g.informal.sum())})
print(pd.DataFrame(rows).to_string(index=False))

assert rows[0]["before"] == 27 and rows[0]["after"] == 37

same = groups["Meaning kept"]
mean, low, high = mean_ci(same.rewritten - same.informal)   # resamples question IDs, 10,000 draws, seed 0
print(f"\nMeaning kept (n={len(same)}): {same.informal.mean():.1%} -> {same.rewritten.mean():.1%}, "
      f"difference {mean*100:+.1f} points [{low*100:.1f}, {high*100:.1f}]")

print("\nMeaning changed, per question:")
print(groups["Meaning changed"][["informal", "rewritten", "outcome"]].to_string())
print("\nLost a match with meaning kept:", list(same.index[same.outcome == "lost"]))
