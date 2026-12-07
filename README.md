<div align="center">

<img src="assets/readme-banner.png" width="100%" alt="AI education research banner">

</div>

<div align="center">

# Same Question, Different Bloom Level?

**Rewriting Informal Questions for a Socratic Tutor**

![BERT](https://img.shields.io/badge/BERT-1E88E5?style=for-the-badge)
![Llama 3](https://img.shields.io/badge/Llama%203-7E57C2?style=for-the-badge)
![Bloom's Taxonomy](https://img.shields.io/badge/Bloom%27s%20Taxonomy-F57C00?style=for-the-badge)
![AI in Education](https://img.shields.io/badge/AI%20in%20Education-2E7D32?style=for-the-badge)

</div>

---

**A student types a question casually, and a Bloom-level classifier gives it a different level than the same question
written in textbook style. Rewriting the casual question with a language model brings the level back.**

This repository holds the code and data for the paper *Same Question, Different Bloom Level? Rewriting Informal
Questions for a Socratic Tutor* (LEAD-AI 2027). [Bloom's taxonomy](https://en.wikipedia.org/wiki/Bloom%27s_taxonomy) sorts questions by
the thinking they require, in six levels: Remember, Understand, Apply, Analyse, Evaluate, Create. We asked a
fine-tuned BERT classifier for the Bloom level of course questions written in two ways: formally (textbook style) and
informally (as a student might type them; called `student` in the files and output). The informal wording often gets a
different level. Rewriting the informal question with a language model (llama3) brings the level back.

## See it in action

Three test questions where the informal wording got the wrong level and the rewrite fixed it:

| Student typed | BERT says | After llama3 rewrite | BERT says | Level of the formal wording |
|---|---|---|---|---|
| *whats the actual difference between bfs and dfs, they both just visit nodes??* | Understand ❌ | What is the actual difference between Breadth-First Search (BFS) and Depth-First Search (DFS), as they both seem to simply visit nodes? | **Analyze ✅** | Analyze |
| *how do i make a function that scores a checkers position* | Apply ❌ | How would I design a function that scores a Checkers position? | **Create ✅** | Create |
| *passive vs active rl?* | Evaluate ❌ | What is the difference between passive and active reinforcement learning? | **Understand ✅** | Understand |

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/how_it_works_dark.png">
  <img src="results/figures/how_it_works_light.png" width="90%" alt="How it works: the student types 'passive vs active rl?' and BERT says Evaluate, which differs from the formal wording's level Understand. After the llama3 rewrite 'What is the difference between passive and active reinforcement learning?' BERT says Understand, the same as the formal wording.">
</picture>
</div>

## Main results

### 1. Rewriting

The classifier gives the informal question the same Bloom level as the formal wording of the same question for
**56 %** of the 48 test questions (27/48), and for **77 %** after rewriting (37/48). This measures agreement between
wordings, not correctness: the reference is the classifier's own label for the formal wording.

Rewriting does not help every question. Of the 48 test questions, 24 already got the same level as the formal
wording and kept it after rewriting. Rewriting **fixed 13** questions and **broke 3**; the other 8 differ both before
and after. That is a net gain of 10 questions (27 → 37; difference +0.21, 95 % CI [0.06, 0.35]).

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/rewriting_outcomes_dark.png">
  <img src="results/figures/rewriting_outcomes_light.png" width="85%" alt="For 24 of 48 test questions BERT gives the same level as for the formal wording before and after rewriting; rewriting fixes 13 and breaks 3, so agreement rises from 56% to 77%">
</picture>
</div>

### 2. Tutor questions

When the tutor is told the target Bloom level (version A), its first guiding question is at that level (judged by the
classifier) for **49 %** of the test questions, compared with **31 %** without the level (version C). A tutor given the
level but no textbook text (version B) reaches **54 %**, so the gain comes from the target level, not the book text.
These results come from saved tutor replies. The tutor that produced them used a copyrighted textbook, which is not
included, so the replies cannot be generated again.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/tutor_alignment_dark.png">
  <img src="results/figures/tutor_alignment_light.png" width="85%" alt="First tutor question at the target Bloom level: A 49%, B 54%, C 31%, with 95% confidence intervals">
</picture>
</div>

## Quick start (Windows)

0. Get the code and the model:
   - Download the code: `git clone https://github.com/anugraha-mohanan/same_question_different_bloom.git`
     (or **Code → Download ZIP** on GitHub).
   - Download [`model.safetensors`](https://github.com/anugraha-mohanan/same_question_different_bloom/releases/download/v1.0/model.safetensors)
     (438 MB) and put it in `models/bloom_bert_study2/`.
1. Install Python 3.12 (tick "Add python.exe to PATH"). Double-click `setup_env.bat` once. It creates `.venv` in this
   folder and installs the packages (about 1 GB).
2. Reproduce the results above (about 2 minutes on a CPU, no language model needed):

   ```
   .venv\Scripts\python.exe reproduce.py
   ```

   <details>
   <summary>Expected output</summary>

   ```
   EXPERIMENT 1: BERT gives the question's level (student wording, 48 test questions)
     student            27/48 = 0.56
     student rewritten  37/48 = 0.77
     difference          +0.21 [0.062, 0.354]

   EXPERIMENT 2: tutor's first question at the target Bloom level (BERT, 48 test questions, both wordings)
     version A  0.49 [0.38, 0.60]   target level + book text (full tutor)
     version B  0.54 [0.44, 0.65]   target level, no book text
     version C  0.31 [0.21, 0.42]   book text, no target level
     difference A - C   +0.177 [0.062, 0.292]
   ```

   </details>

3. Optional demos. These need [Ollama](https://ollama.com) with the model `llama3` (run `ollama pull llama3` once):

   | Double-click | Opens |
   |---|---|
   | `run_tutor_app.bat` | **both demos in one app**: choose "Rewriting demo" or "Tutor" in the sidebar (`app/combined_app.py`) |
   | `run_app.bat` | rewriting demo in the browser (`app/rewrite_app.py`) |
   | `run_notebook.bat` | demo notebook with all results (`notebooks/Rewriting_Bloom_Level_Demo.ipynb`) |
   | `tutor_conversation_Q044_no_book/run_tutor_app.bat` | tutor app (without the textbook) |

   Each start file stops with a message if `.venv` is missing.

   <details>
   <summary>Screenshot: the tutor app</summary>

   <img src="tutor_conversation_Q044_no_book/results/app_demo2.png" width="100%" alt="The Socratic tutor app guiding a student through the question 'forward vs backward chaining?'">

   </details>

On Linux or macOS: do step 0, then `pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`,
then `pip install -r requirements.txt`, then `python reproduce.py`.

## Data

- `data/questions/evaluation_questions.csv`: the 96 questions used by the code. Columns: formal wording (`question`),
  informal wording (`student_question`), the classifier's label for each wording (`bert_bloom`,
  `bert_bloom_student`), and the dev/test split (`split`). `lecture` and `chapter` give the course topic of each
  question. The columns `n_places`, `gold_places(answer_keypages)`, `gold_pages` and `check_phrases` record where
  the answer can be found in the textbook (section, printed pages and a keyword); they are not used in this paper.
  All results above are on the 48 test questions.
- `data/questions/Orignial_Unrefined96EvaluationQuestion.csv`: the first author's draft questions before refinement,
  with the planned Bloom level. `data/questions/refined_vs_unrefined.csv`: each draft next to its refined version.
- `data/official_run_2026-11-07/`: saved outputs of the official run (rewrites, tutor questions, human labels).

The 96 questions cover 8 lectures of an Artificial Intelligence course (Russell & Norvig, *Artificial Intelligence: A
Modern Approach*, 4th ed.), 12 per lecture. No textbook text is included in this repository.

| Lecture | Topic | Chapters | Questions |
|---|---|---|---|
| 1 | Introduction & Intelligent Agents | 1, 2, 29 | 4 + 7 + 1 (per chapter) |
| 2 | Uninformed and Informed Search | 3 | 12 |
| 3 | Adversarial Search | 6 | 12 |
| 4 | Logic | 7 | 12 |
| 5 | Uncertainty | 12 | 12 |
| 6 | Bayesian Networks | 13 | 12 |
| 7 | Markov Decision Processes | 16 | 12 |
| 8 | Reinforcement Learning | 23 | 12 |

## Classifier

Fine-tuned BERT-base, 6 Bloom levels, in `models/bloom_bert_study2/`. The weights file (`model.safetensors`, 438 MB)
is too large for GitHub. Download it from the
[v1.0 release](https://github.com/anugraha-mohanan/same_question_different_bloom/releases/download/v1.0/model.safetensors)
and put it in `models/bloom_bert_study2/`.

## Folders

| Folder | What it is |
|---|---|
| `src/` | shared code (classifier, rewriting, statistics) |
| `models/` | the classifier |
| `data/` | questions and saved outputs |
| `results/` | result tables; `results/figures/` holds the figures above |
| `app/`, `notebooks/` | rewriting demo, the combined app (rewriting demo + tutor) and demo notebook |
| `paper/` | small scripts that made tables for the paper |
| `simple_text_substitution/` | can simple word substitutions explain the rewriting gain? |
| `two_human_judgements/` | two tutor questions judged by both annotators |
| `tutor_conversation_Q044_no_book/` | conversations that start with question Q044; tutor without the textbook (used in the paper) |
| `assets/` | images for this README |

The folders `simple_text_substitution/`, `two_human_judgements/` and `tutor_conversation_Q044_no_book/` hold
additional analyses. They use the shared `src/`, `models/` and `data/` of this repository; their own results are in
their `results/` folders. Each has its own README.

### Scripts in `paper/`

They read saved labels only; no model is run. Run each from the repository folder, e.g.
`.venv\Scripts\python.exe paper/second_reader_table.py`.

| Script | What it does | Output |
|---|---|---|
| `textbook_agreement_by_meaning.py` | agreement with the formal wording's level before and after rewriting, split by whether the rewrite kept the meaning | printed table |
| `second_author_check.py` | compares the second author's Bloom labels of the 48 test questions with the planned levels and the classifier's labels | `results/second_author_labels.csv` |
| `second_reader_table.py` | repeats the rewriting result with three references: planned level, second author's label, classifier's label | `results/second_reader_table.csv`, `results/second_reader_table_output.txt` |
| `raw_classifications_table.py` | the raw classifier labels per test question (formal, informal, substituted, rewritten) | `results/raw_classifications_test.csv` |

