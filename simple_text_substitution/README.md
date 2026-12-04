# Word-substitution baseline (paper Section 3.3)

**Question.** Rewriting the informal questions with a language model raised agreement with the classifier's label for
the formal wording from 27/48 to 37/48. Can a fixed list of simple word substitutions (abbreviations and chat words,
e.g. "vs" → "versus", "bayes net" → "Bayesian network") explain part of that gain?

## Method

1. We made a list of 16 unambiguous substitutions from the 48 **development** informal questions only.
2. We froze the list (`paper/substitution_rules.csv`, 2026-11-30 10:40 CET, md5 `bc856e4a61a9a56605d4f747a570a9ed`) before
   applying it to any test question. `paper/substitution_rules_DRAFT.csv` is the draft it was copied from (identical).
3. We applied exactly these substitutions to the 48 **test** informal questions (whole words, upper/lower case
   ignored) and changed nothing else.
4. We ran the classifier once on the result.

Not in the list: "peas" (expanding it would give the answer), spelling variants of names ("a star", "alpha beta",
"q learning", "sarsa"), and the notation P(x).

## Result (one run, 2026-11-30)

- The substitutions changed 17 of the 48 test questions (e.g. "forward vs backward chaining?" → "forward versus
  backward chaining?").
- Agreement with the classifier's label for the formal wording: informal 27/48, after substitutions **27/48**, after
  language-model rewriting 37/48.
- Substitutions: no question gained or lost a match; one label changed (Q088, Apply → Understand; formal wording:
  Analyse).
- The 31 questions that were not changed got their saved labels again (31/31), so the run matches the saved labels.

So simple substitutions do not explain the gain from rewriting.

## Files

| File | What it is |
|---|---|
| `paper/substitution_rules.csv` | the frozen list of 16 substitutions |
| `paper/substitution_rules_DRAFT.csv` | the draft list (identical to the frozen list) |
| `paper/substitution_check.py` | the script: applies the list, runs the classifier once, compares |
| `results/substituted.csv` | per test question: informal text, substituted text, changed or not, labels, matches |
| `results/run_output.txt` | the script's printed output |
| `results/level_table_official.csv` | saved classifier labels for every wording (copy of the main folder's file) |
| `results/todo2_joined.csv` | per test question: labels for formal, informal and rewritten wording, and whether the rewrite kept the meaning |

## Run again

The script uses the main folder's `src/`, `models/` and `data/`. From this folder:

```
..\.venv\Scripts\python.exe paper\substitution_check.py --force
```

Without `--force` it refuses to run, because the classifier was meant to be run only once and the result already
exists. `--force` overwrites `results/substituted.csv`.

## Notes

- Before the real run, the script was tested with a dummy classifier (nothing saved).
- The informal test questions had been looked at once before the list was made (2026-11-29, while choosing an
  example for Section 2). The list itself comes only from the development questions.
