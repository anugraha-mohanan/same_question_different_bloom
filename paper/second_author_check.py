"""Later check by the second author (sheet returned 2026-11-29): Bloom level of the 48 held-out textbook questions and
whether the textbook and informal wordings ask for the same task.

Inputs (read only):
  data/questions/evaluation_questions(second_labeller).csv               filled sheet (Item 1-48, no ids)
  data/questions/evaluation_questions(before_sending_to_second_labeller).csv   key: same rows in the same order, with ids
  data/questions/target_levels_provenance/step5_questions_DRAFT_with_drafted_levels_backup.csv   targets + textbook labels
Output: results/second_author_labels.csv
    python paper/second_author_check.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "data", "questions")
LEVELS = ["Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"]
RANK = {level: i for i, level in enumerate(LEVELS)}


def read_sheet(name):
    df = pd.read_csv(os.path.join(Q, name), encoding="utf-8-sig", dtype=str, skiprows=1).fillna("")  # row 1 = instructions
    df.columns = [c.strip() for c in df.columns]
    return df


def level(text):
    return text.strip().capitalize().replace("Analyze", "Analyse")


filled = read_sheet("evaluation_questions(second_labeller).csv")
key = read_sheet("evaluation_questions(before_sending_to_second_labeller).csv")
assert len(filled) == len(key) == 48
assert list(filled["Item"]) == [str(i) for i in range(1, 49)]
assert (filled["textbook_question"].values == key["textbook_question"].values).all()     # rows still aligned
assert (filled["informal_question"].values == key["student_question"].values).all()
filled["id"] = key["id"].values

backup = pd.read_csv(os.path.join(Q, "target_levels_provenance",
                                  "step5_questions_DRAFT_with_drafted_levels_backup.csv"), encoding="utf-8-sig", dtype=str)
df = filled.merge(backup[["id", "bloom", "bert_bloom"]], on="id", validate="one_to_one")
df["second_author"] = df["level"].map(level)
df["target"] = df["bloom"].map(level)
df["textbook_label"] = df["bert_bloom"].map(level)
df["same_task"] = df["same_task"].str.strip().str.capitalize()
assert df["second_author"].isin(LEVELS).all() and df["same_task"].isin(["Yes", "Partly", "No"]).all()

for ref in ["target", "textbook_label"]:
    a, b = df["second_author"].map(RANK), df[ref].map(RANK)
    kappa = cohen_kappa_score(a, b, weights="linear", labels=range(6))
    print(f"second author vs {ref}: exact {(a == b).sum()}/48, within one level {((a - b).abs() <= 1).sum()}/48, "
          f"weighted kappa (linear) {kappa:.2f}")
print("\nsecond author (columns) vs target (rows):")
print(pd.crosstab(df["target"], df["second_author"]).reindex(index=LEVELS, columns=LEVELS, fill_value=0))
diff = df["second_author"].map(RANK) - df["target"].map(RANK)
print(f"\nvs target: lower {int((diff < 0).sum())}, same {int((diff == 0).sum())}, higher {int((diff > 0).sum())}")

split = df[df["target"] != df["textbook_label"]]
print(f"\n{len(split)} questions where target and textbook label differ: second author = target "
      f"{(split.second_author == split.target).sum()}, = textbook label {(split.second_author == split.textbook_label).sum()}, "
      f"neither {((split.second_author != split.target) & (split.second_author != split.textbook_label)).sum()}")
print(split[["Item", "id", "target", "textbook_label", "second_author"]].to_string(index=False))

print("\nsame task:", df["same_task"].value_counts().to_dict())
print(df[df["same_task"] != "Yes"][["Item", "id", "same_task"]].to_string(index=False))

out = df[["Item", "id", "textbook_question", "informal_question", "target", "textbook_label", "second_author",
          "same_task", "note"]]
out.to_csv(os.path.join(ROOT, "results", "second_author_labels.csv"), index=False, encoding="utf-8")
