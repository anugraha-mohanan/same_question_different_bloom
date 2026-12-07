"""Does the rewriting gain hold when the second annotator is the human reference? (reviewer question, 2026-12-04)

For the 48 test questions, three references for the Bloom level of each question:
  - writer's target level (the level the first author wrote the question for)
  - second annotator's label of the formal question (her blind check, 2026-11-29)
  - the classifier's label of the formal wording (the reference used in the paper)
For each reference: matches of the classifier's label for the informal question before and after rewriting,
gains, losses, and the paired difference with a 95 % bootstrap CI (10,000 resamples, seed 0; same function as
reproduce.py). Done for all 48 test questions and for the 43 rewrites that kept the meaning.

Inputs (saved labels only, no model is run):
  results/planned_bloom_level_agreement.csv   classifier labels (formal, informal, rewritten), target level, meaning label
  results/second_author_labels.csv            second annotator's label of each formal question
Outputs:
  results/second_reader_table.csv, results/second_reader_table_output.txt

    python paper/second_reader_table.py
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import rewrite_bloom as rb  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
REFERENCES = [("Writer's target level", "planned_level"),
              ("Second annotator's label", "second_author"),
              ("Classifier, formal wording", "label_textbook")]


def level(text):
    return str(text).strip().capitalize().replace("Analyze", "Analyse")


joined = pd.read_csv(os.path.join(RESULTS, "planned_bloom_level_agreement.csv"))
second = pd.read_csv(os.path.join(RESULTS, "second_author_labels.csv"))[["id", "second_author", "target"]]
d = joined.merge(second, on="id", how="inner", validate="1:1")
assert len(d) == 48
for col in ["label_textbook", "label_informal", "label_rewritten", "planned_level", "second_author", "target"]:
    d[col] = d[col].map(level)
assert (d["planned_level"] == d["target"]).all()                                  # same target in both files
assert ((d["label_informal"] == d["label_textbook"]) == d["match_before"]).all()   # agrees with the saved matches
assert ((d["label_rewritten"] == d["label_textbook"]) == d["match_after"]).all()

rows, lines = [], []
subsets = [("all 48 test questions", d),
           ("43 rewrites that kept the meaning", d[d["meaning"].str.strip().str.lower() == "same"])]
for subset, part in subsets:
    lines.append(f"\n=== {subset} (n = {len(part)})")
    lines.append(f"{'reference':<28}{'before':>8}{'after':>8}{'gains':>7}{'losses':>8}   paired difference [95% CI]")
    for name, col in REFERENCES:
        before = (part["label_informal"] == part[col]).astype(int)
        after = (part["label_rewritten"] == part[col]).astype(int)
        diff = after - before
        mean, low, high = rb.mean_ci(diff)
        clear = "yes" if low > 0 or high < 0 else "no"
        rows.append({"questions": subset, "n": len(part), "reference": name,
                     "matches_before": int(before.sum()), "matches_after": int(after.sum()),
                     "gains": int((diff == 1).sum()), "losses": int((diff == -1).sum()),
                     "difference": round(mean, 3), "ci_low": round(low, 3), "ci_high": round(high, 3),
                     "clear": clear})
        lines.append(f"{name:<28}{before.sum():>4}/{len(part)}{after.sum():>5}/{len(part)}"
                     f"{(diff == 1).sum():>7}{(diff == -1).sum():>8}   {mean:+.3f} [{low:.3f}, {high:.3f}]"
                     f"{'  clear' if clear == 'yes' else ''}")

lines.append(f"\nagreement between references (48): writer vs second annotator "
             f"{(d.planned_level == d.second_author).sum()}, writer vs classifier "
             f"{(d.planned_level == d.label_textbook).sum()}, second annotator vs classifier "
             f"{(d.second_author == d.label_textbook).sum()}")
gains = d[(d.label_rewritten == d.second_author) & (d.label_informal != d.second_author)]["id"].tolist()
losses = d[(d.label_rewritten != d.second_author) & (d.label_informal == d.second_author)]["id"].tolist()
lines.append(f"second annotator as reference: gains {gains}; losses {losses}")
lines.append("'clear' = the 95% CI excludes 0")

text = "\n".join(lines)
print(text)
pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "second_reader_table.csv"), index=False, encoding="utf-8")
with open(os.path.join(RESULTS, "second_reader_table_output.txt"), "w", encoding="utf-8") as f:
    f.write(text.lstrip("\n") + "\n")
