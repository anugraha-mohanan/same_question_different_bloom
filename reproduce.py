"""One-command worked example: reproduces both results of the paper.

Experiment 1: the 56 % -> 77 % rewriting result.

BERT classifies the 48 test questions in the student's wording, as typed and after the official llama3 rewrite
(saved in data/official_run_2026-11-07/step5a_rewrites.csv), and compares its level with the question's level.
Experiment 2: BERT level of the saved tutor questions, version C -> A (0.31 -> 0.49).
No Ollama and no GPU needed; about 2 minutes on CPU.

    python reproduce.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import rewrite_bloom as rb  # noqa: E402
import tutor_check as tc  # noqa: E402

questions = rb.add_rewrites(rb.read_questions(), rb.read_rewrites())
bert = rb.BloomBert()
table = rb.level_table(bert, questions)
os.makedirs(rb.RESULTS, exist_ok=True)
table.to_csv(os.path.join(rb.RESULTS, "level_table_reproduced.csv"), index=False)

# worked example: one question, typed vs rewritten
q = questions.set_index("id").loc["Q002"]
for label, text in [("typed", q["student_question"]), ("rewritten", q["rewritten_student"])]:
    level, conf = bert.predict([text])
    print(f"{label:>9}: {text!r} -> BERT {level[0]} ({conf[0]:.2f}); question level {q['level']}")

test = table[(table["split"] == "test") & (table["version"].isin(["student", "student rewritten"]))]
print("\nEXPERIMENT 1: BERT gives the question's level (student wording, 48 test questions)")
for version, g in test.groupby("version", sort=False):
    print(f"  {version:<18} {int(g['level_hit'].sum())}/{len(g)} = {g['level_hit'].mean():.2f}")
d = rb.difference(table, wording="student", split="test")
print(f"  difference          {d['difference']:+.2f} {d['95% CI']} (paired bootstrap, 10,000 resamples, seed 0)")
print("\nexpected (paper):     student 27/48 = 0.56, student rewritten 37/48 = 0.77, +0.21 [0.06, 0.35]")

scored = tc.tutor_levels(bert, tc.read_generations())
print("\nEXPERIMENT 2: tutor's first question at the target Bloom level (BERT, 48 test questions, both wordings)")
for _, row in tc.version_summary(scored, metrics=("level_hit",)).iterrows():
    print(f"  version {row['version']}  {row['level_hit']}   {row['what']}")
d2 = tc.version_difference(scored, "level_hit", "A", "C")
print(f"  difference A - C   {d2['difference']:+.3f} {d2['95% CI']}")
print("\nexpected (paper):     A 0.49, C 0.31, A - C +0.177 [0.062, 0.292]")
