# Where the planned Bloom levels come from (paper Section 3.2)

These files record how the 96 questions and their planned Bloom levels (the level each question was written for)
were created. They were copied unchanged from the authors' original project folder on 2026-11-27, with their file
dates kept. Do not edit them, and do not run the scripts: they write to paths in that original folder.

| File | What it is | File date |
|---|---|---|
| `step5_questions_DRAFT_with_drafted_levels_backup.csv` | the earliest surviving copy of the planned levels (`bloom`), with the classifier's labels (`bert_bloom`, `bert_bloom_student`) | 2026-10-22 18:15 |
| `draft_step5_questions.py` | the 96 formal questions and their planned levels, typed in by hand (2 per lecture and level); also sets the dev/test split (seed 42). It does not generate questions | 2026-11-27 (edited later, so it cannot date the levels) |
| `bert_step5_questions.py` | the script with which the classifier first labelled the questions | 2026-10-22 17:48 |
| `student_versions_step5.py` | the 96 informal wordings, typed in by hand, and their classifier labels. No language model is used | 2026-11-27 (edited later, so it cannot date the wordings) |
