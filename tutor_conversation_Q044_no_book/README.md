# Tutor conversations starting from Q044, tutor without the textbook

**Question.** A conversation starts with the student asking Q044 ("What is the difference between forward chaining
and backward chaining?"). After each answer, does the tutor adapt the level of its next question?

This is the version used in the paper. The tutor uses **no textbook**: it writes its questions from the student's
question and the target Bloom level only. So the folder contains no copyrighted text, and anyone with Ollama can run
it.

## How the tutor adapts

- The target level is the classifier's level of the student's question (Understand for Q044).
- After each answer, the tutor judges it as correct, partly correct or wrong ("I don't know" counts as wrong).
- Wrong → next question one level lower. Partly correct → same level. Two correct in a row → one level higher, never
  above the target level.
- A correct answer at the target level → the tutor asks the student to answer their own question → finished.

## Method (fixed before the run)

- Q044 in two wordings: formal ("What is the difference between forward chaining and backward chaining?") and
  informal ("forward vs backward chaining?").
- The student is simulated by a second language model (qwen3:8b, temperature 0, seed 42). It answers in one of four
  fixed ways: always correct; wrong first; "I don't know" twice first; partly correct twice first. After that it
  answers correctly.
- 2 wordings × 4 student behaviours = 8 conversations; each stops when finished or after 10 answers.
- Both authors labelled the Bloom level of every tutor question, independently, without seeing the intended level
  (shuffled sheet).

## Results (run 2026-12-02)

- The tutor judged 14 of 18 answers as intended. **It accepted both wrong answers as correct** (the two methods
  swapped), so those conversations ended without a step down. (The two "partly correct" answers were in fact fully
  correct, and the tutor judged them correct.)
- In both "I don't know" conversations: Understand → Remember (3 questions) → Understand → finished.
- 10 distinct tutor questions (16 in total; the first question repeats across conversations with the same wording):

  | Told to use | n | First author | Second author | Classifier |
  |---|---|---|---|---|
  | Remember | 6 | Remember 1, Understand 5 | Remember 5, Understand 1 | Remember 5, Evaluate 1 |
  | Understand | 4 | Analyse 4 | Understand 2, Analyse 1, Evaluate 1 | Analyse 3, Understand 1 |

- In both step-downs, both authors and the classifier labelled the new question lower than the one before.
- The authors agreed on 3 of 10 questions (weighted Cohen's kappa 0.39, linear weights); in six questions the first
  author chose the next higher level.
- Without the textbook the tutor once invented content: "What is the main role of the alpha-cut in backward
  chaining?" (no such concept in backward chaining), and accepted the answer to it as correct.

## Files

| File | What it is |
|---|---|
| `backend/services/tutor_no_book.py` | the tutor (conversation logic) without the textbook |
| `backend/services/tutor_core.py` | shared tutor parts: rewriting, classifier, prompts |
| `backend/pedagogy/` | loads the classifier |
| `frontend/tutor_app.py`, `run_tutor_app.bat` | the tutor app in the browser |
| `src/run_conversations.py` | runs the 8 conversations |
| `src/analyse_human_labels.py` | compares the two authors' labels (reads the sheets only, no model) |
| `results/todo6b_tutor_conversation_Q044_no_book_run1/` | **the results**: `conversations.jsonl` (full conversations), `turns.csv` (one row per tutor question), `summary.txt`, the two label sheets, `human_level_key.csv` (intended level of each sheet item), `human_results.txt`, `human_results_by_item.csv` |
| `results/app_demo2.png` | screenshot of one conversation typed into the app by hand; the tutor's replies were the same as in the run |
| `data/app_logs/` | log of the app demo |

The classifier is the main folder's `models/bloom_bert_study2/`.

## Run again

Needs the main folder's `.venv` (`setup_env.bat`) and Ollama with `llama3` and `qwen3:8b`. From this folder:

```
..\.venv\Scripts\python.exe src\run_conversations.py <new run name>
```

The app: double-click `run_tutor_app.bat`.

## Limits

One starting question (target level Understand), so the tutor can only move between Understand and Remember. The
student is simulated. Only 10 distinct tutor questions.
