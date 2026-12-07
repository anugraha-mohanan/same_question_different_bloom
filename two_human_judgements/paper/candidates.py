"""Two human judgements (paper Section 3.4): list candidate examples.

Joins the 60 human-labelled tutor questions (both annotators, consensus, key) with the saved classifier level of each
tutor question, keeps comparison questions (asking how two things differ / relate / compare), and lists
  group A: classifier Analyse, final agreed label Understand
  group B: classifier Analyse, final agreed label Analyse
and marks rows whose tutor question or incoming question was already used as an example in the authors'
earlier work (earlier_examples_check/).
No model is run. Output: results/candidates.csv

Run from this folder:   python paper/candidates.py
"""
import glob
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))        # the two_human_judgements folder (results)
PAPER = os.path.dirname(ROOT)                                             # the paper folder (shared data)
GEN = os.path.join(PAPER, "data", "official_run_2026-11-07", "generation")   # 2026-12-02: shared copy, was ROOT/data
LAB = os.path.join(GEN, "labels")


def norm_level(x):
    x = str(x).strip().capitalize()
    return {"Analyse": "Analyze"}.get(x, x)


first = pd.read_csv(os.path.join(LAB, "human_check_first_labeller.csv"), skiprows=1, dtype=str).fillna("")
second = pd.read_csv(os.path.join(LAB, "human_check_second_labeller.csv"), dtype=str).fillna("")
cons = pd.read_csv(os.path.join(LAB, "human_check_consensus_labels.csv"), dtype=str).fillna("")
key = pd.read_csv(os.path.join(GEN, "step9_human_key.csv"), dtype=str)
for d in (first, second, cons):
    d.drop(d[~d["row"].str.fullmatch(r"\d+")].index, inplace=True)        # drop note / empty lines
assert len(first) == len(second) == len(cons) == len(key) == 60

df = key.copy()
df["incoming_question"] = cons["student_question"].values
df["tutor_question"] = cons["tutor_question"].values
def same_text(a, b):
    """Same question text, ignoring characters lost when a sheet was re-saved (e.g. A* written as 'A?')."""
    clean = lambda s: re.sub(r"[^\x00-\x7f]", "?", str(s)).strip()
    return clean(a) == clean(b)


assert all(map(same_text, first["tutor_question"], df["tutor_question"]))
assert all(map(same_text, second["tutor_question"], df["tutor_question"]))
df["first_label"] = first["human_bloom"].map(norm_level).values
df["second_label"] = second["your_bloom"].map(norm_level).values
df["agreed_label"] = cons["human_bloom"].map(norm_level).values
df["first_note"] = first["human_note"].values
df["second_note"] = second["your_note"].values
df["agreed_note"] = cons["human_note"].values

saved = pd.read_csv(os.path.join(PAPER, "results", "tutor_levels_official.csv"), dtype=str).fillna("")
saved = saved[saved["kind"] == "course"][["id", "wording", "version", "tutor_reply", "tutor_level", "tutor_conf",
                                          "target_level", "pages"]]
df = df.merge(saved, on=["id", "wording", "version"], how="left", validate="one_to_one")
assert (df["tutor_reply"].str.strip() != "").all()
df["classifier_label"] = df["tutor_level"].map(norm_level)
# the sheet shows the tutor question as generated; check it is the saved reply
df["sheet_equals_reply"] = [same_text(a, b) for a, b in zip(df["tutor_question"], df["tutor_reply"])]

COMPARE = re.compile(r"\b(differ\w*|difference\w*|compar\w*|contrast\w*|similar\w*|relat\w*|versus|vs\.?|"
                     r"distinguish\w*|trade-?offs?)\b", re.IGNORECASE)
df["comparison"] = df["tutor_question"].str.contains(COMPARE)

# examples already used in earlier work: tutor or incoming question quoted (first 40 normalised characters)
# 2026-12-02: the earlier texts (earlier_examples_check/) are not included. Without them every question counts
# as "not used before", so the output goes to a separate file and the saved result is kept.
EARLIER_DIR = os.path.join(ROOT, "earlier_examples_check")
HAVE_EARLIER = os.path.isdir(EARLIER_DIR)
OUT_NAME = "candidates.csv" if HAVE_EARLIER else "candidates_rerun.csv"
if not HAVE_EARLIER:
    print("NOTE: earlier_examples_check/ is not here -> the earlier-use check is skipped (all False); output goes to "
          "results/candidates_rerun.csv, the saved results/candidates.csv is not changed.")
earlier = " ".join(open(p, encoding="utf-8", errors="ignore").read() for p in
                  glob.glob(os.path.join(EARLIER_DIR, "*")))
earlier_n = re.sub(r"[^a-z0-9]+", " ", earlier.lower())


def used_before(text):
    t = re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()
    return len(t) >= 20 and t[:40] in earlier_n


df["tutor_q_used_before"] = df["tutor_question"].map(used_before)
df["incoming_q_used_before"] = df["incoming_question"].map(used_before)

df["group"] = ""
df.loc[(df.classifier_label == "Analyze") & (df.agreed_label == "Understand"), "group"] = "A: classifier Analyse, agreed Understand"
df.loc[(df.classifier_label == "Analyze") & (df.agreed_label == "Analyze"), "group"] = "B: both Analyse"

print("sheet tutor question == saved reply:", int(df.sheet_equals_reply.sum()), "/ 60")
print("classifier Analyse & agreed Understand:", int((df.group.str.startswith("A")).sum()),
      "| of these comparison questions:", int((df.group.str.startswith("A") & df.comparison).sum()))
print("classifier Analyse & agreed Analyse:", int((df.group.str.startswith("B")).sum()),
      "| of these comparison questions:", int((df.group.str.startswith("B") & df.comparison).sum()))

cand = df[(df.group != "") & df.comparison].sort_values(["group", "row"], key=lambda s: s.astype(str))
cols = ["group", "row", "id", "wording", "version", "target_level", "first_label", "second_label", "agreed_label",
        "classifier_label", "tutor_conf", "tutor_q_used_before", "incoming_q_used_before", "incoming_question",
        "tutor_question", "first_note", "second_note", "agreed_note", "pages"]
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 110)
for g, part in cand.groupby("group"):
    print(f"\n=== {g}: {len(part)} comparison questions")
    for _, r in part.iterrows():
        flag = " [USED BEFORE]" if (r.tutor_q_used_before or r.incoming_q_used_before) else ""
        print(f"row {r.row} {r.id} {r.wording} v{r.version} | target {r.target_level} | 1st {r.first_label}, "
              f"2nd {r.second_label}, agreed {r.agreed_label}, classifier {r.classifier_label} ({r.tutor_conf}){flag}")
        print(f"   incoming: {r.incoming_question}")
        print(f"   tutor:    {r.tutor_question}")
        notes = " | ".join(n for n in [r.first_note, r.second_note, r.agreed_note] if n.strip())
        print(f"   notes:    {notes if notes else '(none recorded)'}")
cand[cols].to_csv(os.path.join(ROOT, "results", OUT_NAME), index=False, encoding="utf-8")
print(f"\nsaved results/{OUT_NAME}")
