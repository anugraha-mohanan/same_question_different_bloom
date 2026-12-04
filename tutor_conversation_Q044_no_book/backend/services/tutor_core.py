"""The pieces of the tutor pipeline that the tutor WITHOUT THE BOOK uses.

The blocks below are copied verbatim from the tutor pipeline, except
bloom_classifier, which loads the classifier from this folder's backend/. Nothing here searches a book: no database,
no embeddings, no chromadb. The first guiding question uses the evaluated version B ("target level, no book
text"): TUTOR_RULES without rule 3, and the prompt without the book text (tutor_prompt_no_book).
"""

import os
import re
import sys

import httpx

OLLAMA_URL = "http://127.0.0.1:11434"   # 127.0.0.1 instead of localhost: on Windows localhost is ~2 s slower

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]


def bloom_classifier(model_path):
    """Load our fine-tuned BERT Bloom classifier (6 levels) with the app's code, offline (never downloads)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))   # this folder (has backend/)
    if root not in sys.path:
        sys.path.insert(0, root)
    from backend.pedagogy.bert_bloom_classifier import BertBloomClassifier
    clf = BertBloomClassifier(model_path)
    clf.load()
    return clf


def predict_levels(clf, texts):
    """Predict the Bloom level of every text. Returns (levels, confidences); confidence = softmax probability."""
    preds = clf.predict_batch(list(texts))
    return [p.level.value.capitalize() for p in preds], [round(p.confidence, 3) for p in preds]


GEN_MODEL = "llama3"

GEN_OPTIONS = {"temperature": 0.3, "seed": 42, "num_ctx": 4096, "num_predict": 120}

TUTOR_RULES = """You are a Socratic tutor for a university course on Artificial Intelligence (textbook: Russell & Norvig).
Rules:
1. Reply with exactly ONE short guiding question (one sentence, at most about 25 words).
2. Never give the answer, a definition, a solution or a final result, not even partly. Do not state facts from the
   book text that answer the student's question: let the student find them.
3. Base your question only on the book text you are given.
4. Do not mention page, section, table or figure numbers.
5. Write your question at the cognitive level you are asked for.
6. Output exactly one line in this form: QUESTION: <your question>"""

# what a question at each level asks the student to do, typical question words, and one example (our own wording;
# the example topic, binary search, is not in the course and not in any evaluation question)
LEVEL_GUIDE = {
    "Remember": ("asks the student to recall a fact, term or definition from the text",
                 "what is, name, list, recall",
                 "What does binary search compare the target value with at each step?"),
    "Understand": ("asks the student to explain an idea in their own words",
                   "explain, why, describe, summarize",
                   "Why does binary search only work on a sorted list?"),
    "Apply": ("asks the student to use a method on a small concrete example",
              "use, compute, carry out, trace",
              "If you search for 7 in the list 1, 3, 5, 7, 9, 11, which elements does binary search look at, in order?"),
    "Analyze": ("asks the student to compare parts or work out how they relate",
                "compare, how does ... differ, what is the relation between",
                "How does the number of comparisons in binary search differ from checking every element one by one?"),
    "Evaluate": ("asks the student to judge, choose and justify",
                 "is it better, would you choose, justify, assess",
                 "Would you sort a list first just to use binary search once? Why or why not?"),
    "Create": ("asks the student to design or propose something new",
               "design, propose, how would you build, plan",
               "How would you change binary search so that it finds the first position of a repeated value?"),
}


def ask_generator(prompt, seed, rules=None):
    """One answer from the generator (system = the tutor rules; Step 7 passes the rules of its version)."""
    options = {**GEN_OPTIONS, "seed": seed}
    response = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": GEN_MODEL, "stream": False, "options": options,
        "messages": [{"role": "system", "content": rules or TUTOR_RULES}, {"role": "user", "content": prompt}]})
    response.raise_for_status()
    return response.json()["message"]["content"]


def parse_question(raw):
    """The question after 'QUESTION:' (must end with '?'). A single line like 'REMEMBER: ...?' or a bare question is
    accepted too (the label is dropped). None if no question is found."""
    match = re.search(r"QUESTION:\s*(.+?\?)", raw, re.S)
    if not match and len(raw.strip().splitlines()) == 1:
        match = re.match(r"\s*(?:[A-Za-z ]{1,20}:\s*)?(.+?\?)\s*$", raw.strip(), re.S)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else None


DROPPED_RULE = {"A": None, "B": "3", "C": "5"}     # B: "Base your question only on the book text"; C: "... level"
MAX_WORDS = 25
REFERENCE = re.compile(r"\b(?:page|pages|p\.|chapter|section|table|figure|fig\.)\s*\d|\b(?:chapter|section)\b", re.I)


def version_rules(version):
    """The tutor rules of a version: the Step 6 rules without the dropped rule, renumbered (A = unchanged)."""
    lines, number, skip = [], 0, False
    for line in TUTOR_RULES.splitlines():
        start = re.match(r"(\d)\. ", line)
        if start:
            skip = start.group(1) == DROPPED_RULE[version]
            if not skip:
                number += 1
                line = f"{number}." + line[1:].split(".", 1)[1]
        if not skip:
            lines.append(line)
    return "\n".join(lines)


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


STOPWORDS = set("""a an the and or but if then so of to in on at by for with from as is are was were be been being it
its this that these those there their they them we you your our he she his her what which who whom whose why how when
where do does did can could would should will shall may might must not no yes than more most less such each every any
all some one two about into over under between through after before during also only very just own same other
another both either neither whether while because up down out off again further once here think way
""".split())


def content_words(text):
    """Lower-case words of 3+ letters without common function words; a final 's' is dropped (plural = singular)."""
    words = re.findall(r"[a-z][a-z\-]{2,}", str(text).lower())
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if w not in STOPWORDS}


def word_ngrams(text, n):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


# ---------------------------------------------------------------- the tutor without the book (version B)
TUTOR_RULES_NO_BOOK = version_rules("B")     # the evaluated version B rules (rule 3 "only the book text" dropped)


def tutor_prompt_no_book(student_text, level):
    """The version B prompt: the evaluated tutor prompt without the book text (= version_prompt(..., "B"))."""
    explain, words, example = LEVEL_GUIDE[level]
    return (f"Cognitive level for your question: {level} - a question that {explain}. "
            f"Typical question words: {words}.\n"
            f"Example of a {level} question on another topic (binary search): {example}\n\n"
            f"Student question: {student_text}\n\n"
            f"Write your one guiding question now, as one line:\nQUESTION:")
