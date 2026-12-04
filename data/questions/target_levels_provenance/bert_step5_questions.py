"""Add the RQ1 BERT prediction (models/bloom_bert_study2) to the Step 5 draft questions, for the user's check."""
import csv, os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from backend.pedagogy.bert_bloom_classifier import BertBloomClassifier
path = "data/rag_eval/ai_course/step5_questions_DRAFT.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8")))
clf = BertBloomClassifier("models/bloom_bert_study2")
preds = clf.predict_batch([r["question"] for r in rows])
for r, p in zip(rows, preds):
    r["bert_bloom"] = p.level.value if hasattr(p.level, "value") else str(p.level)
    r["bert_confidence"] = round(p.confidence, 3)
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(sorted({r["bert_bloom"] for r in rows}))
