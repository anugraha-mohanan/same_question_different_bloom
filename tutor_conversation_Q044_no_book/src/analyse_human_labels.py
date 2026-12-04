"""Compare the two authors' Bloom-level labels of the tutor's questions
  (conversations starting from Q044, tutor without the textbook).

  What it does
    1. Reads, from the run folder:
         human_level_sheet(first_labellar).csv   first author's labels
         human_level_sheet(secondlabeller).csv   second author's labels
         human_level_key.csv                     for each sheet item: conversation, turn, the level the tutor was
                                                 told to use (intended level) and the classifier's level
         turns.csv                               one row per tutor question, in conversation order
       Both authors labelled the questions independently, without seeing the intended or the classifier's level.
    2. For every tutor question, compares the intended level, the classifier's level and both authors' labels.
       Counts are given for all items and for distinct question texts only: the tutor's first question is the
       same in every conversation with the same wording, so some questions appear several times.
    3. Measures how well the two authors agree: exact matches and weighted Cohen's kappa (linear weights).
    4. For every step down (the tutor was told to ask a lower level than before), checks whether the authors'
       labels and the classifier's level also went down.

  Output (written into the run folder)
    human_results.txt           the summary of steps 2-4
    human_results_by_item.csv   one row per sheet item: question, intended level, classifier, both authors' labels

  The label sheets are only read, never changed. No language model or classifier is run; only CSV files are read.

  Usage
    python src/analyse_human_labels.py [run folder name]
    (default run folder: todo6b_tutor_conversation_Q044_no_book_run1)
"""
import csv
import sys
from collections import Counter
from pathlib import Path

RUN = Path(__file__).resolve().parents[1] / "results" / (sys.argv[1] if len(sys.argv) > 1
                                                         else "todo6b_tutor_conversation_Q044_no_book_run1")
FIRST = RUN / "human_level_sheet(first_labellar).csv"              # the first labeller's file, name as saved
SECOND = RUN / "human_level_sheet(secondlabeller).csv"             # the second labeller's file, name as saved
LEVELS = ["Remember", "Understand", "Apply", "Analyse", "Evaluate", "Create"]


def norm(s):
    return s.strip().replace("Analyze", "Analyse")


def read(path):
    try:                                                   # UTF-8; a sheet saved by Excel may be Windows-1252
        rows = {r["item"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
    except UnicodeDecodeError:
        rows = {r["item"]: r for r in csv.DictReader(open(path, encoding="cp1252"))}
    return {i: norm(r["your_bloom_level"]) for i, r in rows.items()}, \
        {i: " ".join(r["tutor_question"].split()) for i, r in rows.items()}


def kappa_linear(x, y):
    """Cohen's kappa with linear weights over the six ordered levels; None if chance agreement is 1."""
    n, k = len(x), len(LEVELS) - 1
    w = lambda i, j: 1 - abs(i - j) / k
    xi, yi = [LEVELS.index(v) for v in x], [LEVELS.index(v) for v in y]
    po = sum(w(i, j) for i, j in zip(xi, yi)) / n
    pe = sum(xi.count(i) * yi.count(j) * w(i, j) for i in range(k + 1) for j in range(k + 1)) / n / n
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    a, text_a = read(FIRST)
    b, text_b = read(SECOND)
    key = {r["item"]: r for r in csv.DictReader(open(RUN / "human_level_key.csv", encoding="utf-8-sig"))}
    items = sorted(key, key=int)
    assert set(a) == set(b) == set(key) and all(text_a[i] == text_b[i] for i in items)
    assert all(lv in LEVELS for lv in list(a.values()) + list(b.values()))
    intended = {i: norm(key[i]["intended_level"]) for i in items}
    bert = {i: norm(key[i]["bert_level"]) for i in items}

    distinct = {}                               # one item per distinct question text
    for i in items:
        distinct.setdefault(text_a[i], i)
    same_label = all(a[i] == a[distinct[text_a[i]]] and b[i] == b[distinct[text_a[i]]] for i in items)

    def block(sel, title):
        out = [f"{title} (n = {len(sel)})",
               f"  first labeller : {dict(Counter(a[i] for i in sel))}",
               f"  second labeller: {dict(Counter(b[i] for i in sel))}",
               f"  first = second : {sum(a[i] == b[i] for i in sel)}/{len(sel)}",
               f"  first = intended: {sum(a[i] == intended[i] for i in sel)}/{len(sel)}   "
               f"second = intended: {sum(b[i] == intended[i] for i in sel)}/{len(sel)}",
               f"  classifier = intended: {sum(bert[i] == intended[i] for i in sel)}/{len(sel)}   "
               f"classifier = first: {sum(bert[i] == a[i] for i in sel)}/{len(sel)}   "
               f"classifier = second: {sum(bert[i] == b[i] for i in sel)}/{len(sel)}"]
        for lv in LEVELS:
            sub = [i for i in sel if intended[i] == lv]
            if sub:
                out.append(f"  intended {lv:10s} n={len(sub):2d}  first {dict(Counter(a[i] for i in sub))}  "
                           f"second {dict(Counter(b[i] for i in sub))}  classifier {dict(Counter(bert[i] for i in sub))}")
        return out

    lines = [f"Human level labels of the tutor's questions - {RUN.name}",
             "Two labellers (the authors), independently, blind to intended and classifier levels.",
             f"Identical question texts got identical labels from each labeller: {same_label}", ""]
    lines += block(items, "All items") + [""]
    lines += block(sorted(distinct.values(), key=int), "Distinct question texts") + [""]
    for title, sel in (("all items", items), ("distinct questions", sorted(distinct.values(), key=int))):
        k = kappa_linear([a[i] for i in sel], [b[i] for i in sel])
        lines.append(f"Weighted Cohen's kappa (linear) first vs second, {title}: "
                     + (f"{k:.2f}" if k is not None else "not informative (one labeller used a single level)"))

    turns = list(csv.DictReader(open(RUN / "turns.csv", encoding="utf-8-sig")))
    lab = {(key[i]["conversation"], key[i]["turn"]): i for i in items}
    lines += ["", "Step downs (intended level lower than for the question before):"]
    for t, prev in zip(turns[1:], turns):
        if t["conversation"] == prev["conversation"] and t["question_source"].startswith("follow-up") and \
                LEVELS.index(norm(t["intended_level"])) < LEVELS.index(norm(prev["intended_level"])):
            i, j = lab[(t["conversation"], t["turn"])], lab[(prev["conversation"], prev["turn"])]
            lines.append(f"  {t['conversation']} turn {prev['turn']}->{t['turn']}: intended "
                         f"{intended[j]}->{intended[i]} | first {a[j]}->{a[i]} | second {b[j]}->{b[i]} | "
                         f"classifier {bert[j]}->{bert[i]}")
    (RUN / "human_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(RUN / "human_results_by_item.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "conversation", "turn", "tutor_question", "intended_level", "classifier",
                    "first_labeller", "second_labeller"])
        for i in items:
            w.writerow([i, key[i]["conversation"], key[i]["turn"], text_a[i], intended[i], bert[i], a[i], b[i]])
    print("\n".join(lines))


if __name__ == "__main__":
    main()
