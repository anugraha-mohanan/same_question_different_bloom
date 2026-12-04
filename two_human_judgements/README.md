# Two tutor questions judged by both annotators

**Goal:** find two tutor questions for the paper that both ask the learner to compare two things, where the
classifier says Analyse for both but the annotators agree on Understand for one and Analyse for the other.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/two_questions_dark.png">
  <img src="results/figures/two_questions_light.png" width="90%" alt="Two tutor questions for Q044 (forward vs backward chaining). Question 1: classifier Analyse, annotator 1 Analyse, annotator 2 Understand, agreed Understand. Question 2: classifier, both annotators and agreed label all Analyse.">
</picture>
</div>

## Method

The script takes the 60 tutor questions that both annotators labelled, adds the classifier's saved label, keeps the
comparison questions ("differ", "compare", "vs", ...), and lists two groups:

- **A:** classifier Analyse, agreed label Understand (9 comparison questions)
- **B:** classifier Analyse, agreed label Analyse (13 comparison questions)

The two examples above, both for Q044 (forward vs backward chaining), come from these lists. No model is run.

## Files

| File | What it is |
|---|---|
| `paper/candidates.py` | the script |
| `results/candidates.csv` | the candidate list, both groups |

Run again from this folder: `..\.venv\Scripts\python.exe paper\candidates.py`
