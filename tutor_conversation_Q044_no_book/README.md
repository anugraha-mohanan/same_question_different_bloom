# Tutor conversations starting from Q044 (tutor without the textbook)

**Question:** after each student answer, does the tutor adapt the Bloom level of its next question?
**Answer: partly.** It steps down after "I don't know" and climbs back, but it accepted both wrong answers as correct.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/level_path_dark.png">
  <img src="results/figures/level_path_light.png" width="85%" alt="Level of each tutor question in one conversation: Understand, then after two 'I don't know' answers three questions at Remember, then after two correct answers back to Understand, then finished">
</picture>
</div>

## Setup

- **Student question:** Q044, in two wordings: *"What is the difference between forward chaining and backward
  chaining?"* and *"forward vs backward chaining?"* (target level: Understand).
- **Tutor rule:** wrong answer → one level down; two correct in a row → one level up; correct at the target level →
  finished. The tutor uses no textbook, so anyone with Ollama can run it.
- **Simulated student** (qwen3:8b) with four behaviours: always correct, wrong first, "I don't know" twice first,
  partly correct twice first. 2 wordings × 4 behaviours = **8 conversations**.

## Results

| Student's answer | Tutor judged it | |
|---|---|---|
| correct (10) | correct 10/10 | ✓ |
| "I don't know" (4) | wrong 4/4 | ✓ |
| wrong (2) | **correct** 2/2 | ✗ wrong answers were accepted |

- Both "I don't know" conversations followed the path in the figure.
- The two authors labelled the Bloom level of the tutor's 10 distinct questions independently and agreed on 3 of 10
  (weighted kappa 0.39).
- Without the textbook the tutor once invented content (an "alpha-cut" in backward chaining).

**Limits:** one starting question, a simulated student, and 10 distinct tutor questions.

<details>
<summary>Screenshot of the tutor app</summary>

<img src="results/app_demo2.png" width="100%" alt="The tutor app guiding a student through 'forward vs backward chaining?'">

</details>

## Files and running

| File | What it is |
|---|---|
| `backend/services/tutor_no_book.py` | the tutor |
| `src/run_conversations.py` | runs the 8 conversations |
| `results/todo6b_tutor_conversation_Q044_no_book_run1/` | the results (`conversations.jsonl`, `turns.csv`, `summary.txt`, label sheets) |

Needs Ollama with `llama3` and `qwen3:8b`. From this folder:
`..\.venv\Scripts\python.exe src\run_conversations.py <new run name>`, or double-click `run_tutor_app.bat` for the app.
