import hashlib
import json
import os
import re
import time

import httpx
import numpy as np
import pandas as pd



ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BLOOM_MODEL = os.environ.get("BLOOM_MODEL", os.path.join(ROOT, "models", "bloom_bert_study2"))  # local folder or Hugging Face id
QUESTIONS = os.path.join(ROOT, "data", "questions", "evaluation_questions.csv")
OFFICIAL = os.path.join(ROOT, "data", "official_run_2026-11-07")
OFFICIAL_REWRITES = os.path.join(OFFICIAL, "step5a_rewrites.csv")
LABELS = os.path.join(OFFICIAL, "labels")
RESULTS = os.path.join(ROOT, "results")

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
WORDINGS = {"direct": "question", "student": "student_question"}      # textbook wording / student wording

# the questions

def read_questions(path=QUESTIONS):
    """The 96 evaluation questions (two wordings each). level = final_bloom if filled in, else bert_bloom
    (BERT's level of the direct wording, checked by a person)."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    mine = df["final_bloom"].str.strip() if "final_bloom" in df else pd.Series("", index=df.index)
    df["level"] = np.where(mine != "", mine.str.capitalize(), df["bert_bloom"].str.capitalize())
    df["level_from"] = np.where(mine != "", "checked", "bert")
    return df.drop(columns=[c for c in df.columns if c.startswith("bert_")])

#  llama3 rewrite

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")  
GEN_MODEL = "llama3"
REWRITE_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 80}

REWRITE_RULES = """You turn a student's question about an Artificial Intelligence course into one clear search query.
Rules:
1. Keep exactly what the student asks, and the kind of question: an explain question stays an explain question,
   a "how would I design/build" question stays a design question, a "which is better / should I" question stays
   a judgement question.
2. Keep every detail the student gave (names, numbers, examples, the situation), with the same meaning.
3. Write one complete, correctly spelled question. Write out an abbreviation or informal name as the full technical
   term only if you are sure what it means; if you are not sure, keep the student's word.
4. Do not answer the question. Do not add facts, examples, topics or words the student did not use (for example do
   not add "course", "textbook", "artificial intelligence" or the name of a field).
5. If the question is not about AI, only fix the wording; do not turn it into an AI question.
6. Output exactly one line: REWRITTEN: <question>"""

REWRITE_EXAMPLE = ("Example on another topic. Student: why does bin search need the list sorted first\n"
                   "REWRITTEN: Why does binary search need the list to be sorted first?")


def generator_version(model=GEN_MODEL):
    """The digest of the llama3 model in Ollama (official run: 365c0bd3c000)."""
    tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=30).json()["models"]
    return next(m["digest"][:12] for m in tags if m["name"].split(":")[0] == model)


def rewrite_question(text):
    """llama3's rewrite of one typed question. Returns (rewritten text, raw reply, failed); if no line is found the
    original text is kept (failed = True)."""
    response = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": GEN_MODEL, "stream": False, "options": REWRITE_OPTIONS,
        "messages": [{"role": "system", "content": REWRITE_RULES},
                     {"role": "user", "content": f"{REWRITE_EXAMPLE}\n\nStudent: {text}\nREWRITTEN:"}]})
    response.raise_for_status()
    raw = response.json()["message"]["content"]
    match = re.search(r"REWRITTEN:\s*(.+)", raw)
    line = match.group(1) if match else (raw.strip().splitlines() or [""])[0]
    line = re.sub(r"\s+", " ", line).strip().strip('"')
    return (line, raw, False) if line else (text, raw, True)


def rewrite_fingerprint():
    """Same model version + settings + prompt -> same fingerprint (official run: 70b1fc105b20)."""
    return hashlib.md5("\n".join([GEN_MODEL, generator_version(), json.dumps(REWRITE_OPTIONS, sort_keys=True),
                                  REWRITE_RULES, REWRITE_EXAMPLE]).encode("utf-8")).hexdigest()[:12]


def rewrite_all(questions, path, splits=("dev", "test"), wordings=("direct", "student")):
    """Rewrite the chosen questions (both wordings by default). Saved after every rewrite; rows with the same
    fingerprint are reused, so an interrupted run continues."""
    fp = rewrite_fingerprint()
    done = {}
    if os.path.exists(path):
        old = pd.read_csv(path, dtype=str).fillna("")
        done = {(r["id"], r["wording"], r["original"]): r for _, r in old.iterrows() if r["fingerprint"] == fp}
    rows = []
    part = questions[questions["split"].isin(splits)]
    for i, (_, q) in enumerate(part.iterrows(), 1):
        for wording in wordings:
            column = WORDINGS[wording]
            key = (q["id"], wording, q[column])
            if key in done:
                rows.append(dict(done[key]))
                continue
            start = time.time()
            rewritten, raw, failed = rewrite_question(q[column])
            rows.append({"id": q["id"], "kind": "course", "wording": wording, "split": q["split"],
                         "original": q[column], "rewritten": rewritten, "failed": str(failed), "raw": raw,
                         "seconds": round(time.time() - start, 1), "fingerprint": fp})
            pd.DataFrame(rows).to_csv(path, index=False)
        print(f"\r{i}/{len(part)} questions rewritten", end="")
    print()
    return pd.DataFrame(rows)


def read_rewrites(path=OFFICIAL_REWRITES):
    """A rewrites file (official run or your own); course questions only."""
    rw = pd.read_csv(path, dtype=str).fillna("")
    return rw[rw["kind"] == "course"].reset_index(drop=True)


def add_rewrites(questions, rewrites):
    """Question table + columns rewritten_direct, rewritten_student (NaN where a question was not rewritten)."""
    out = questions.copy()
    for wording in WORDINGS:
        part = rewrites[rewrites["wording"] == wording].set_index("id")["rewritten"]
        out[f"rewritten_{wording}"] = out["id"].map(part)
    return out

# ---------------------------------------------------------------- BERT Bloom classifier (6 levels)

class BloomBert:
    """The fine-tuned BERT-base Bloom classifier, loaded offline. Same inference as the tutor app
    (backend/pedagogy/bert_bloom_classifier.py): max length 128, batches of 32, dynamic padding, softmax, argmax."""

    def __init__(self, model_path=BLOOM_MODEL, max_length=128, batch_size=32):
        if os.path.isdir(model_path):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).eval()
        # config labels are "BT1: Remember" ... "BT6: Create"
        self.levels = [self.model.config.id2label[i].split(":")[-1].strip() for i in range(self.model.config.num_labels)]
        assert self.levels == BLOOM_LEVELS, self.levels
        self.max_length, self.batch_size = max_length, batch_size

    def predict(self, texts):
        """(levels, confidences) for a list of texts; confidence = softmax probability of the chosen level."""
        levels, confs = [], []
        texts = [str(t) for t in texts]
        for start in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[start:start + self.batch_size], truncation=True, padding=True,
                                 max_length=self.max_length, return_tensors="pt")
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1)
            best = probs.argmax(dim=-1)
            levels += [self.levels[i] for i in best.tolist()]
            confs += [round(float(p), 3) for p in probs.max(dim=-1).values]
        return levels, confs

# the comparison typed vs rewritten

VERSIONS = {"direct": "question", "direct rewritten": "rewritten_direct",
            "student": "student_question", "student rewritten": "rewritten_student"}


def level_table(bert, questions_rw):
    """One row per question x version (typed / rewritten, both wordings): BERT level, confidence, level hit."""
    rows = []
    for version, column in VERSIONS.items():
        part = questions_rw.dropna(subset=[column])
        levels, confs = bert.predict(part[column])
        for (_, q), lev, conf in zip(part.iterrows(), levels, confs):
            rows.append({"id": q["id"], "split": q["split"], "lecture": q["lecture"], "level": q["level"],
                         "version": version, "text": q[column], "bert_level": lev, "confidence": conf,
                         "level_hit": float(lev == q["level"]),
                         "level_shift": BLOOM_LEVELS.index(lev) - BLOOM_LEVELS.index(q["level"])})
    return pd.DataFrame(rows)


def mean_ci(values, n_boot=10000, seed=0):
    """Mean and 95% bootstrap confidence interval (resampling the values)."""
    v = np.asarray(values, dtype=float)
    boots = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return v.mean(), low, high


def summary(table, split="test", metric="level_hit"):
    """Mean [95% CI] of the metric per version (one unit = one question)."""
    part = table if split == "all" else table[table["split"] == split]
    rows = []
    for version, g in part.groupby("version", sort=False):
        mean, low, high = mean_ci(g[metric])
        rows.append({"version": version, "questions": len(g), "hits": int(g[metric].sum()) if metric == "level_hit" else "",
                     metric: round(mean, 2), "95% CI": f"[{low:.2f}, {high:.2f}]"})
    return pd.DataFrame(rows)


def difference(table, wording="student", split="test", metric="level_hit"):
    """Rewritten minus typed, question by question, mean with 95% bootstrap CI. 'clear' = CI without 0."""
    part = table if split == "all" else table[table["split"] == split]
    wide = part.pivot_table(index="id", columns="version", values=metric)
    diff = (wide[f"{wording} rewritten"] - wide[wording]).dropna()
    mean, low, high = mean_ci(diff)
    return {"wording": wording, "split": split, "questions": len(diff),
            "typed": round(wide.loc[diff.index, wording].mean(), 3),
            "rewritten": round(wide.loc[diff.index, f"{wording} rewritten"].mean(), 3),
            "difference": round(mean, 3), "95% CI": f"[{low:.3f}, {high:.3f}]",
            "clear": "yes" if low > 0 or high < 0 else "no"}


def per_level(table, split="all"):
    """Level hit per Bloom level and version, as 'hits/questions (share)'."""
    part = table if split == "all" else table[table["split"] == split]
    out = {}
    for level in BLOOM_LEVELS + ["All"]:
        g = part if level == "All" else part[part["level"] == level]
        out[level] = {v: f"{int(x.sum())}/{len(x)} ({x.mean():.0%})"
                      for v, x in g.groupby("version", sort=False)["level_hit"]}
    return pd.DataFrame(out).T[list(VERSIONS)]


def confusion(table, version, split="all"):
    """Rows = the question's level, columns = BERT's level (counts)."""
    part = table[table["version"] == version]
    part = part if split == "all" else part[part["split"] == split]
    return pd.crosstab(part["level"], part["bert_level"]).reindex(index=BLOOM_LEVELS, columns=BLOOM_LEVELS, fill_value=0)


def changes(table, wording="student", split="test"):
    """Questions where rewriting changed BERT's verdict: fixed (wrong -> right) and broken (right -> wrong)."""
    part = table if split == "all" else table[table["split"] == split]
    a = part[part["version"] == wording].set_index("id")
    b = part[part["version"] == f"{wording} rewritten"].set_index("id")
    both = a.join(b[["text", "bert_level", "level_hit"]], rsuffix="_rw", how="inner")
    both["change"] = np.select([(both["level_hit"] == 0) & (both["level_hit_rw"] == 1),
                                (both["level_hit"] == 1) & (both["level_hit_rw"] == 0)], ["fixed", "broken"], "")
    return both[both["change"] != ""][["change", "level", "text", "bert_level", "text_rw", "bert_level_rw"]].rename(
        columns={"text": "typed", "bert_level": "BERT typed", "text_rw": "rewritten", "bert_level_rw": "BERT rewritten"})

# rewrite meaning check (human labels)

FIDELITY_LABELS = ["same", "changed", "detail lost"]


def read_rewrite_sheet(path):
    """Labels of the 48 test student rewrites: rows per label + 'same' with 95% CI."""
    sheet = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    labels = sheet["your_meaning"].str.strip().str.lower()
    done = labels[labels.isin(FIDELITY_LABELS)]
    rows = [{"label": lab, "rows": int((done == lab).sum()), "share": f"{(done == lab).mean():.2f}"}
            for lab in FIDELITY_LABELS]
    mean, low, high = mean_ci((done == "same").astype(float))
    rows.append({"label": "same, 95% CI", "rows": len(done), "share": f"{mean:.2f} [{low:.2f}, {high:.2f}]"})
    return pd.DataFrame(rows)

#  chart

COLORS = {"typed": "#2a78d6", "rewritten": "#eb6834"}


def bar_chart(table, wording="student", split="all", title=None):
    """Level hit per Bloom level, typed vs rewritten, with 95% bootstrap CI whiskers."""
    import matplotlib.pyplot as plt
    part = table if split == "all" else table[table["split"] == split]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for j, (name, version) in enumerate((("typed", wording), ("rewritten", f"{wording} rewritten"))):
        for i, level in enumerate(BLOOM_LEVELS + ["All"]):
            v = part[(part["version"] == version) & ((part["level"] == level) | (level == "All"))]["level_hit"]
            mean, low, high = mean_ci(v)
            x = i + (j - 0.5) * 0.4
            ax.bar(x, mean, 0.4, color=COLORS[name], edgecolor="white", linewidth=2, label=name if i == 0 else None)
            ax.errorbar(x, mean, yerr=[[mean - low], [high - mean]], fmt="none", ecolor="#0b0b0b", elinewidth=1, capsize=3)
            ax.text(x, high + 0.02, f"{mean:.0%}", ha="center", va="bottom", fontsize=8.5)
    counts = [len(part[(part["version"] == wording) & ((part["level"] == l) | (l == "All"))]) for l in BLOOM_LEVELS + ["All"]]
    ax.set_xticks(range(7), [f"{l}\nn={n}" for l, n in zip(BLOOM_LEVELS + ["All"], counts)], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("BERT gives the question's level")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title or f"BERT level hit, {wording} wording: typed vs rewritten ({split} questions)", loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    plt.show()

#  one question, live

def try_question(bert, text):
    """Typed -> rewritten -> BERT level of both (needs Ollama with llama3)."""
    rewritten, _, failed = rewrite_question(text)
    (lt, lr), (ct, cr) = bert.predict([text, rewritten])
    return pd.DataFrame([{"version": "typed", "text": text, "BERT level": lt, "confidence": ct},
                         {"version": "rewritten" + (" (failed, typed kept)" if failed else ""), "text": rewritten,
                          "BERT level": lr, "confidence": cr}])
