"""Raw classification results per held-out (test) question, for the co-author (request 2026-11-30).

Columns: ID; target (question writer's target level); formal classification (classifier label of the textbook
wording); informal classification; baseline classification (Section 3.3 substitution run); rewritten
classification (saved LLM rewrite, Section 3.1).
No model is run: all labels are the saved outputs.
    python paper/raw_classifications_table.py
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spell = lambda s: s.replace("Analyze", "Analyse").replace("analyze", "Analyse")

backup = pd.read_csv(os.path.join(ROOT, "data", "questions", "target_levels_provenance",
                                  "step5_questions_DRAFT_with_drafted_levels_backup.csv"), encoding="utf-8-sig", dtype=str)
saved = pd.read_csv(os.path.join(ROOT, "results", "level_table_official.csv"), dtype=str)
saved = saved[saved["split"] == "test"].pivot(index="id", columns="version", values="bert_level")
baseline = pd.read_csv(os.path.join(ROOT, "simple_text_substitution", "results", "substituted.csv"),
                       dtype=str).set_index("id")

table = pd.DataFrame({
    "ID": saved.index,
    "target": backup.set_index("id").loc[saved.index, "bloom"].values,
    "Formal classification": saved["direct"].values,
    "Informal classification": saved["student"].values,
    "Baseline classification": baseline.loc[saved.index, "label_substituted"].values,
    "Rewritten classification": saved["student rewritten"].values,
})
assert len(table) == 48 and table.notna().all().all()
# the baseline file and the saved table must agree on the labels they share
assert (baseline.loc[saved.index, "label_informal"].values == table["Informal classification"].values).all()
assert (baseline.loc[saved.index, "label_textbook"].values == table["Formal classification"].values).all()
for c in table.columns[1:]:
    table[c] = table[c].map(spell)

out = os.path.join(ROOT, "results", "raw_classifications_test.csv")
table.to_csv(out, sep=";", index=False, encoding="utf-8-sig")
for c in table.columns[2:]:
    print(f"{c:26s} matches target {int((table[c] == table['target']).sum())}/48, "
          f"matches formal {int((table[c] == table['Formal classification']).sum())}/48")
print("saved", out)
