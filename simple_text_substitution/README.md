# Word-substitution baseline

**Question:** can a simple list of word replacements (like `vs` → `versus`) explain the gain from llama3 rewriting?
**Answer: no.** Agreement stays at 27/48, while rewriting reaches 37/48.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/substitution_example_dark.png">
  <img src="results/figures/substitution_example_light.png" width="90%" alt="The student types 'explore vs exploit, whats the tradeoff'. Word substitution gives 'explore versus exploit, what is the tradeoff' and BERT says Understand, which differs from the formal wording's level Analyze. The llama3 rewrite gives 'What is the trade-off between exploration and exploitation in decision-making?' and BERT says Analyze, the same as the formal wording.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/substitution_vs_rewriting_dark.png">
  <img src="results/figures/substitution_vs_rewriting_light.png" width="85%" alt="Share of test questions where BERT gives the same level as for the formal wording: informal 56% (27/48), after word substitution 56% (27/48), after llama3 rewriting 77% (37/48)">
</picture>
</div>

## Method

16 substitutions (chat words such as `whats`, `vs`, and abbreviations such as `bfs`, `mdp`, `bayes net`), made from
the development questions only and frozen in `paper/substitution_rules.csv` before being applied to the 48 test
questions. The classifier was run once.

## Files

| File | What it is |
|---|---|
| `paper/substitution_rules.csv` | the 16 substitutions |
| `paper/substitution_check.py` | applies them and runs the classifier |
| `results/substituted.csv` | result per test question |

Run again from this folder: `..\.venv\Scripts\python.exe paper\substitution_check.py --force`
