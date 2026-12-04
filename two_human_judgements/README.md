# Two tutor questions judged by both annotators (paper Section 3.4)

**Goal.** Find two tutor questions that ask the learner to compare two things: one that the classifier labelled
Analyse and the annotators Understand, and one that all labelled Analyse. These are the two examples in Section 3.4
(both generated for question Q044, forward vs backward chaining).

## Method

The script joins the 60 tutor questions that both annotators labelled with the classifier's saved label for each
question, keeps the comparison questions ("differ", "compare", "vs", ...), and lists two groups:

- A: classifier Analyse, agreed label Understand
- B: classifier Analyse, agreed label Analyse

No model is run.

## Result (2026-11-30)

- All 60 sheet rows match the saved tutor replies.
- Group A: 12 rows, 9 of them comparison questions. Group B: 15 rows, 13 comparison questions.
- No annotation notes were recorded for these rows.
- Kept as recorded in the original sheets: row 56 has no label from the second annotator; in row 55 the second
  annotator wrote "Understand/analyze".
- Questions already used as examples in the authors' earlier work were marked (`[USED BEFORE]`) so they would not
  be reused: Q016, Q020, Q032, Q038, Q086, Q092 and Q096. Q044 and Q068 were not marked.

## Files

| File | What it is |
|---|---|
| `paper/candidates.py` | the script |
| `results/candidates.csv` | the candidate list (one row per comparison question, both groups) |
| `results/candidates_output.txt` | the script's printed output |
| `results/tutor_levels_official.csv` | the classifier's saved label for every tutor question |

The annotation data come from the main folder, `data/official_run_2026-11-07/generation/`: the two annotators'
sheets and the agreed labels (`labels/`), the blank sheet, the key (sheet row → question, wording, tutor version)
and the tutor questions (`step8_test_generations.csv`).

## Run again

```
..\.venv\Scripts\python.exe paper\candidates.py
```

The earlier texts used for the "used before" check are not included. Without them the script skips that
check and writes `results/candidates_rerun.csv`; the saved `results/candidates.csv` is not changed.
