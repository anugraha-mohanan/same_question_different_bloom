"""Word-substitution baseline (paper Section 3.3): how much can simple text editing explain?

Applies the frozen substitution list (paper/substitution_rules.csv, built from development questions only) to the 48
held-out informal questions, changes nothing else, runs the saved BERT classifier ONCE on the result, and compares
matches with the classifier's label for the textbook wording for: original informal wording, substituted wording,
saved LLM rewrites.

Run from this folder:   python paper/substitution_check.py
The script refuses to run again if results/substituted.csv exists (BERT is run once); use --force to override.
"""
import datetime
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the simple_text_substitution folder
PAPER = os.path.dirname(ROOT)                                           # the paper folder (shared code, model, data)
sys.path.insert(0, os.path.join(PAPER, "src"))                          # 2026-12-02: shared copy, was ROOT/src
import rewrite_bloom as rb  # noqa: E402  (classifier, questions and rewrites are read from the paper folder)

RULES = os.path.join(ROOT, "paper", "substitution_rules.csv")
OUT = os.path.join(ROOT, "results", "substituted.csv")
FROZEN_MD5 = "bc856e4a61a9a56605d4f747a570a9ed"                       # recorded when the list was frozen

if os.path.exists(OUT) and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists: the classifier has already been run once. Use --force to run again.")

# 1. the frozen rule list (unchanged since freezing)
md5 = hashlib.md5(open(RULES, "rb").read()).hexdigest()
assert md5 == FROZEN_MD5, f"rule list changed since freezing (md5 {md5})"
rules = pd.read_csv(RULES)
rules = rules.reindex(rules["pattern"].str.len().sort_values(ascending=False).index)   # longest first ("bayes nets")
compiled = [(re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE), r, p) for p, r in zip(rules.pattern, rules.replacement)]


def substitute(text):
    """Apply exactly the listed substitutions (whole words, case-insensitive); return new text + rules used."""
    used = []
    for pattern, replacement, name in compiled:
        text, n = pattern.subn(replacement, text)
        used += [name] * n
    return text, used


# 2. the 48 held-out informal questions and the saved labels
questions = pd.read_csv(rb.QUESTIONS, encoding="utf-8-sig")
test = questions[questions["split"] == "test"].set_index("id")
saved = pd.read_csv(os.path.join(PAPER, "results", "level_table_official.csv"))
saved = saved[saved["split"] == "test"].pivot(index="id", columns="version", values="bert_level")
assert len(test) == 48 and set(test.index) == set(saved.index)

df = pd.DataFrame({"informal": test["student_question"]})
subs = df["informal"].map(substitute)
df["substituted"] = subs.str[0]
df["rules_used"] = subs.str[1].map(lambda u: "; ".join(u))
df["changed"] = df["substituted"] != df["informal"]

# 3. run the saved classifier ONCE (all 48 substituted texts in one call)
bert = rb.BloomBert()
levels, confs = bert.predict(list(df["substituted"]))
df["label_substituted"], df["conf_substituted"] = levels, confs
df["label_textbook"] = saved["direct"]
df["label_informal"] = saved["student"]
df["label_rewritten"] = saved["student rewritten"]
df["text_rewritten"] = test["rewritten_student"] if "rewritten_student" in test else \
    pd.read_csv(rb.OFFICIAL_REWRITES).query("kind == 'course' and wording == 'student'").set_index("id")["rewritten"]

# sanity check: unchanged questions must get the saved informal label again
same = df[~df["changed"]]
mismatch = same[same["label_substituted"] != same["label_informal"]]
print(f"unchanged questions re-labelled identically: {len(same) - len(mismatch)}/{len(same)}")

# 4. matches with the textbook label
for w in ["informal", "substituted", "rewritten"]:
    df[f"match_{w}"] = df[f"label_{w}"] == df["label_textbook"]
print(f"\nquestions changed by the substitutions: {int(df['changed'].sum())}/48")
print("rules applied (times):", pd.Series([r for u in subs.str[1] for r in u]).value_counts().to_dict())
print("\nmatches with the textbook label (48 held-out questions):")
for w in ["informal", "substituted", "rewritten"]:
    print(f"  {w:12s} {int(df[f'match_{w}'].sum())}/48")

for w in ["substituted", "rewritten"]:
    a, b = df["match_informal"].astype(int), df[f"match_{w}"].astype(int)
    mean, low, high = rb.mean_ci(b - a)
    print(f"informal -> {w}: gained {int(((a == 0) & (b == 1)).sum())}, lost {int(((a == 1) & (b == 0)).sum())}, "
          f"change {mean * 100:+.0f} points (paired 95% bootstrap interval {low * 100:+.0f} to {high * 100:+.0f})")

ch = df[df["changed"]]
print(f"\namong the {len(ch)} changed questions: label changed {int((ch.label_substituted != ch.label_informal).sum())}, "
      f"match gained {int((~ch.match_informal & ch.match_substituted).sum())}, "
      f"match lost {int((ch.match_informal & ~ch.match_substituted).sum())}")
print(ch[["informal", "substituted", "label_informal", "label_substituted", "label_textbook"]].to_string())

df.insert(0, "run_time", datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
df.reset_index().to_csv(OUT, index=False, encoding="utf-8")
print(f"\nsaved {OUT}")
