<div align="center">

<img src="assets/readme-banner.png" width="100%" alt="AI education research banner">

</div>

# Same Question, Different Bloom Level?

Code and data for the paper. We asked a fine-tuned BERT classifier for the Bloom level of course questions written
in two ways: formally (textbook style) and informally (as a student might type them). The informal wording often
gets a different level. Rewriting the informal question with a language model (llama3) brings the level back.

## Main results

1. **Rewriting.** The classifier gives the informal question the same Bloom level as the formal wording of the same
   question for **56 %** of the 48 test questions (27/48), and for **77 %** after rewriting (37/48). This measures
   agreement between wordings, not correctness: the reference is the classifier's own label for the formal wording.

<div align="center">
<img src="results/figures/rewriting_agreement.png" width="75%" alt="Agreement between formal and informal question wording before and after rewriting">
</div>


2. **Tutor questions.** When the tutor is told the target Bloom level(version A), its first guiding question is at that level
   (judged by the classifier) for **0.49** of the test questions, compared with **0.31** without the level(version C). A tutor given the level but no textbook text(version B) reaches 54%, so the gain comes from the target levl, not the book text. These results come from saved tutor replies. The tutor that produced them used a copyrighted textbook, which is not
   included, so the replies cannot be generated again.

<div align="center">
<img src="results/figures/tutor_alignment.png" width="75%" alt="Tutor first-question alignment with the target Bloom level across three experimental conditions">
</div>

## Quick start (Windows)

0. Get the code and the model:
    - Download the code: `git clone https://github.com/anugraha-mohanan/same_question_different_bloom.git`
    (or **Code -> Download ZIP** on GitHub).
    - Download  [`model.safetensors`](https://github.com/anugraha-mohanan/same_question_different_bloom/releases/download/v1.0/model.safetensors) (438 MB) and put it in `models/bloom_bert_study2/`.
1. Install Python 3.12. Double-click `setup_env.bat` once. It creates `.venv` in this folder and installs the
   packages (about 1 GB).
2. Reproduce the results above (about 2 minutes on a CPU, no language model needed):

   ```
   .venv\Scripts\python.exe reproduce.py
   ```

   Expected output:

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

3. Optional demos. These need [Ollama](https://ollama.com) with the model `llama3`:

   | Double-click | Opens |
   |---|---|
   | `run_tutor_app.bat` | **both demos in one app**: choose "Rewriting demo" or "Tutor" in the sidebar (`app/combined_app.py`) |
   | `run_app.bat` | rewriting demo in the browser (`app/rewrite_app.py`) |
   | `run_notebook.bat` | demo notebook with all results (`notebooks/Rewriting_Bloom_Level_Demo.ipynb`) |
   | `tutor_conversation_Q044_no_book/run_tutor_app.bat` | tutor app (without the textbook) |

   Each start file stops with a message if `.venv` is missing.

On Linux or macOS: `pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`, then
`pip install -r requirements.txt`, then `python reproduce.py`.

## Data

- `data/questions/evaluation_questions.csv`: the 96 questions used by the code. Columns: formal wording (`question`),
  informal wording (`student_question`), the classifier's label for each wording (`bert_bloom`,
  `bert_bloom_student`), and the dev/test split (`split`). `lecture` and `chapter` give the course topic of each
  question. The columns `n_places`, `gold_places(answer_keypages)`, `gold_pages` and `check_phrases` record where
  the answer can be found in the textbook (section, printed pages and a keyword); they are not used in this paper.
- `data/questions/Orignial_Unrefined96EvaluationQuestion.csv`: the first author's draft questions before refinement,
  with the planned Bloom level. `data/questions/refined_vs_unrefined.csv`: each draft next to its refined version.
- `data/official_run_2026-11-07/`: saved outputs of the official run (rewrites, tutor questions, human labels).

The 96 questions cover 8 lectures of an Artificial Intelligence course (Russell & Norvig, *Artificial Intelligence: A
Modern Approach*, 4th ed.), 12 per lecture. No textbook text is included in this folder.

| Lecture | Topic | Chapters | Questions |
|---|---|---|---|
| 1 | Introduction & Intelligent Agents | 1, 2, 29 | 4 + 7 + 1 |
| 2 | Uninformed and Informed Search | 3 | 12 |
| 3 | Adversarial Search | 6 | 12 |
| 4 | Logic | 7 | 12 |
| 5 | Uncertainty | 12 | 12 |
| 6 | Bayesian Networks | 13 | 12 |
| 7 | Markov Decision Processes | 16 | 12 |
| 8 | Reinforcement Learning | 23 | 12 |

## Classifier

Fine-tuned BERT-base, 6 Bloom levels, in `models/bloom_bert_study2/`. The weights file (`model.safetensors`, 438 MB)
is too large for GitHub. Download it from the [v1.0 release](https://github.com/anugraha-mohanan/same_question_different_bloom/releases/download/v1.0/model.safetensors)
and put it in `models/bloom_bert_study2/`.

## Folders

| Folder | What it is |
|---|---|
| `src/` | shared code (classifier, rewriting, statistics) |
| `models/` | the classifier |
| `data/` | questions and saved outputs |
| `results/` | result tables |
| `app/`, `notebooks/` | rewriting demo, the combined app (rewriting demo + tutor) and demo notebook |
| `paper/` | small scripts that made tables for the paper |
| `simple_text_substitution/` | Section 3.3: can simple word substitutions explain the rewriting gain? |
| `two_human_judgements/` | Section 3.4: two tutor questions judged by both annotators |
| `tutor_conversation_Q044_no_book/` | conversations that start with question Q044; tutor without the textbook (used in the paper) |

The folders `simple_text_substitution/`, `two_human_judgements/` and `tutor_conversation_Q044_no_book/` hold
analyses added during review. They use the shared `src/`, `models/` and `data/` of this
folder; their own results are in their `results/` folders. Each has its own README.
