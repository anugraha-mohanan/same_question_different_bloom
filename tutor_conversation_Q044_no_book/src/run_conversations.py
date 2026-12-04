"""Tutor conversations started from Q044, tutor WITHOUT THE BOOK (multi-turn level adaptation).

Run name: todo6b_tutor_conversation_Q044_no_book_run1
Same rules as the earlier run with the textbook tutor (below), except the tutor:
backend/services/tutor_no_book.py (no textbook, version B first question, answers judged from the model's own
knowledge). Decided by the authors so that the experiment contains no textbook content and can be reproduced by
anyone with Ollama.

Reviewer's request: run a conversation that starts with the student asking Q044 and analyse how well the tutor adapts
its follow-up questions to the target Bloom level.

Rules (fixed before the first run, 2026-12-02):
  - Tutor: the tutor app with the textbook (not included here), llama3, its
    own settings (temperature 0.3, seed 42).
    Its adaptation rule: wrong -> one level down; partly -> same level; up one level after 2 correct in a row;
    correct at the goal level -> closing question / finished. Goal level = classifier level of the rewritten question.
  - Starting question: Q044, both wordings: formal "What is the difference between forward chaining and backward
    chaining?" and informal "forward vs backward chaining?".
  - Student: simulated by qwen3:8b (a different model from the tutor; simulated students as in Liu et al. 2024),
    temperature 0, seed 42, thinking off, no book text. It answers the tutor's last question following a fixed
    behaviour script (one answer type per turn; the last type repeats):
        S1 always_correct      : correct, correct, ...
        S2 wrong_first         : wrong, correct, correct, ...
        S3 dont_know_first     : dont_know, dont_know, correct, ...   (dont_know = the fixed text "I don't know.")
        S4 partly_first        : partly, partly, correct, ...
    The warm-up question is answered with one fixed sentence (same in every run), so every conversation reaches the
    same Bloom-level question.
  - Stop: the topic is finished, or 10 student answers after the warm-up.
  - Measures (pre-specified): level path; agreement of the tutor's verdict with the scripted answer type; the
    classifier's level of every generated tutor question vs the level the tutor was told to use (intended level);
    direction after every step down (is the classifier level of the new question lower than that of the question
    before?). Counts only (small n), no intervals. Human level labels: blind sheet for the two authors.
Outputs in results/ (never overwritten: the script stops if the run folder exists).
"""

import csv
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from backend.services import tutor_no_book as tt         # noqa: E402
lf = tt.lf

RUN = sys.argv[1] if len(sys.argv) > 1 else "todo6b_tutor_conversation_Q044_no_book_run1"
ONLY = sys.argv[2:]                                        # optional: run only these conversation ids (smoke test)
OUT = HERE / "results" / RUN
STUDENT_MODEL = "qwen3:8b"
STUDENT_OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 150}
MAX_ANSWERS = 10
WARMUP_ANSWER = "I know they are both ways of doing inference with rules in logic, but I'm not sure how they differ."
DONT_KNOW = "I don't know."
WORDINGS = {"formal": "What is the difference between forward chaining and backward chaining?",
            "informal": "forward vs backward chaining?"}
SCRIPTS = {"S1_always_correct": ["correct"],
           "S2_wrong_first": ["wrong", "correct"],
           "S3_dont_know_first": ["dont_know", "dont_know", "correct"],
           "S4_partly_first": ["partly", "partly", "correct"]}
BEHAVIOUR = {"correct": "Give a correct answer.",
             "partly": "Give an answer that is only partly correct: state one correct point but leave out or get "
                       "wrong the main part of what is asked.",
             "wrong": "Give a wrong answer that sounds plausible, for example by mixing up two concepts."}
STUDENT_RULES = """You play a university student in an Artificial Intelligence course who is talking to a tutor.
Answer the tutor's LAST question in one or two short sentences, in a casual student style.
Do not ask a question back. Do not mention that you are following instructions.
Output exactly one line: ANSWER: <your answer>"""


def student_answer(first_question, history, tutor_question, kind):
    if kind == "dont_know":
        return DONT_KNOW, ""
    talk = "".join(f"Tutor: {q}\nYou: {a}\n" for q, a in history[-4:])
    prompt = (f"Your first question to the tutor was: {first_question}\n"
              + (f"Conversation so far:\n{talk}" if talk else "")
              + f"Tutor's last question: {tutor_question}\n\nHow to answer this time: {BEHAVIOUR[kind]}\n"
              "Write the one line now:\nANSWER:")
    r = httpx.post(f"{lf.OLLAMA_URL}/api/chat", timeout=600, json={
        "model": STUDENT_MODEL, "stream": False, "think": False, "options": STUDENT_OPTIONS,
        "messages": [{"role": "system", "content": STUDENT_RULES}, {"role": "user", "content": prompt}]})
    raw = r.json()["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    text = re.sub(r"\s+", " ", text.split("ANSWER:")[-1]).strip()
    return text, raw


def bert(tutor, text):
    (level,), (conf,) = lf.predict_levels(tutor.classifier, [text])
    return level, round(float(conf), 3)


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists - results are never overwritten; choose another run name.")
    OUT.mkdir(parents=True)
    started = datetime.now().isoformat(timespec="seconds")
    tutor = tt.Tutor(log_file=OUT / "tutor_log.jsonl")
    tags = {m["name"]: m["digest"][:12] for m in httpx.get(f"{lf.OLLAMA_URL}/api/tags").json()["models"]}
    settings = {"run": RUN, "started": started, "tutor_model": lf.GEN_MODEL, "tutor_options": lf.GEN_OPTIONS,
                "tutor_version": tags.get("llama3:latest"), "student_model": STUDENT_MODEL,
                "student_version": tags.get(STUDENT_MODEL), "student_options": STUDENT_OPTIONS,
                "student_rules": STUDENT_RULES, "behaviour": BEHAVIOUR, "scripts": SCRIPTS,
                "warmup_answer": WARMUP_ANSWER, "max_answers": MAX_ANSWERS, "wordings": WORDINGS}
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    rows, convs = [], []
    for wording, typed in WORDINGS.items():
        for script, kinds in SCRIPTS.items():
            cid = f"Q044_{wording}_{script}"
            if ONLY and cid not in ONLY:
                continue
            print(f"\n=== {cid}", flush=True)
            t0 = time.time()
            turn, topic = tutor.ask(typed)
            conv = {"id": cid, "wording": wording, "script": script, "typed": typed, "turns": []}
            conv["turns"].append({"who": "student", "text": typed})
            conv["turns"].append({"who": "tutor", "kind": turn.kind, "text": turn.text, "details": turn.details})
            if topic is None:
                conv["stopped"] = "redirected"
                convs.append(conv)
                continue
            goal = topic.level
            print(f"goal {goal} | warm-up: {turn.text}", flush=True)
            turn = tutor.answer(topic, WARMUP_ANSWER)            # -> feedback + the evaluated Bloom question
            conv["turns"] += [{"who": "student", "kind": "warmup", "text": WARMUP_ANSWER},
                              {"who": "tutor", "kind": turn.kind, "text": turn.text, "details": turn.details}]
            question, intended, source = topic.last_question, goal, "bloom question (evaluated prompt)"
            prev_bert = None
            history = []
            for n in range(1, MAX_ANSWERS + 1):
                kind = kinds[min(n - 1, len(kinds) - 1)]
                b_level, b_conf = bert(tutor, question)
                answer, raw = student_answer(typed, history, question, kind)
                turn = tutor.answer(topic, answer)
                d = turn.details
                verdict = d.get("verdict", "")
                row = {"conversation": cid, "wording": wording, "script": script, "goal_level": goal, "turn": n,
                       "tutor_question": question, "question_source": source, "intended_level": intended,
                       "bert_level": b_level, "bert_confidence": b_conf,
                       "bert_matches_intended": int(b_level == intended) if source != "closing (fixed text)" else "",
                       "bert_lower_than_previous": "", "scripted_answer": kind, "student_answer": answer,
                       "tutor_verdict": verdict, "next_level": d.get("level", ""),
                       "level_reason": d.get("level_reason", ""), "tutor_reply_kind": turn.kind}
                if prev_bert and source.startswith("follow-up") and \
                        lf.BLOOM_LEVELS.index(intended) < lf.BLOOM_LEVELS.index(prev_intended):
                    row["bert_lower_than_previous"] = int(lf.BLOOM_LEVELS.index(b_level) <
                                                          lf.BLOOM_LEVELS.index(prev_bert))
                rows.append(row)
                print(f"[{n}] {intended} | BERT {b_level} | Q: {question}\n    {kind}: {answer}\n    -> verdict "
                      f"{verdict}, next {row['next_level']} ({turn.kind})", flush=True)
                conv["turns"] += [{"who": "student", "kind": kind, "text": answer, "raw": raw},
                                  {"who": "tutor", "kind": turn.kind, "text": turn.text, "details": d}]
                history.append((question, answer))
                prev_bert, prev_intended = b_level, intended
                if topic.finished or turn.kind in ("done", "new"):
                    conv["stopped"] = "finished"
                    break
                question = topic.last_question
                if d.get("closing"):
                    intended, source = goal, "closing (fixed text)"
                else:
                    intended, source = topic.current_level, f"follow-up ({turn.kind})"
            else:
                conv["stopped"] = f"limit of {MAX_ANSWERS} answers"
            conv["seconds"] = round(time.time() - t0, 1)
            convs.append(conv)
            with open(OUT / "conversations.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(conv, ensure_ascii=False, default=str) + "\n")

    with open(OUT / "turns.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # blind sheet for the two authors: generated tutor questions only (no fixed closing text), shuffled, no levels
    gen = [r for r in rows if r["question_source"] != "closing (fixed text)"]
    order = list(range(len(gen)))
    random.Random(42).shuffle(order)
    with open(OUT / "human_level_sheet.csv", "w", newline="", encoding="utf-8-sig") as f, \
            open(OUT / "human_level_key.csv", "w", newline="", encoding="utf-8-sig") as g:
        ws, wk = csv.writer(f), csv.writer(g)
        ws.writerow(["item", "tutor_question", "your_bloom_level", "your_note"])
        wk.writerow(["item", "conversation", "turn", "intended_level", "bert_level"])
        for item, i in enumerate(order, start=1):
            r = gen[i]
            ws.writerow([item, r["tutor_question"], "", ""])
            wk.writerow([item, r["conversation"], r["turn"], r["intended_level"], r["bert_level"]])

    # summary (pre-specified counts)
    lines = [f"RUN {RUN}  started {started}  finished {datetime.now().isoformat(timespec='seconds')}", ""]
    for c in convs:
        path = [t["details"].get("asked_level") for t in c["turns"] if t["who"] == "tutor"
                and t.get("details", {}).get("asked_level")]
        lines.append(f"{c['id']}: stopped = {c.get('stopped')}; levels asked = {' -> '.join(path)}")
    expected = {"correct": "correct", "partly": "partly", "wrong": "wrong", "dont_know": "wrong"}
    judged = [r for r in rows if r["tutor_verdict"]]
    agree = sum(expected[r["scripted_answer"]] == r["tutor_verdict"] for r in judged)
    lines += ["", f"Tutor verdict = scripted answer type: {agree}/{len(judged)}"]
    for k in expected:
        sub = [r for r in judged if r["scripted_answer"] == k]
        if sub:
            lines.append(f"  {k:10s} {sum(expected[k] == r['tutor_verdict'] for r in sub)}/{len(sub)}  "
                         f"verdicts {dict((v, sum(r['tutor_verdict'] == v for r in sub)) for v in ('correct', 'partly', 'wrong'))}")
    lev = [r for r in rows if r["bert_matches_intended"] != ""]
    lines += ["", f"Classifier level of the tutor question = intended level: "
                  f"{sum(r['bert_matches_intended'] for r in lev)}/{len(lev)}"]
    for lvl in lf.BLOOM_LEVELS:
        sub = [r for r in lev if r["intended_level"] == lvl]
        if sub:
            lines.append(f"  intended {lvl:10s} {sum(r['bert_matches_intended'] for r in sub)}/{len(sub)}  "
                         f"classifier: {dict((v, sum(r['bert_level'] == v for r in sub)) for v in lf.BLOOM_LEVELS if any(r['bert_level'] == v for r in sub))}")
    down = [r for r in rows if r["bert_lower_than_previous"] != ""]
    lines += ["", f"After a step down: classifier level lower than the previous question: "
                  f"{sum(r['bert_lower_than_previous'] for r in down)}/{len(down)}"]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
