"""
Tutor WITHOUT THE BOOK: the tutor app with every use of the
textbook removed, so it runs without any copyrighted material (no book database, no embeddings, no chromadb).

Changes to tutor.py (everything else is unchanged):
  - first guiding question: the evaluated version B prompt and rules ("target level, no book text"), tutor_core.py
  - no book search: no retrieved passages, no off-topic threshold / redirect, no book pages shown, no page hint
    (the third hint says that there are no more hints)
  - warm-up, warm-up feedback, answer turns, hints and the answer judgement (verdict): the same prompts without the
    "Book text:" block; in the rules the textbook name and the instructions to use only the book text are removed;
    the verdict uses the model's own knowledge of the topic instead of the book text
  - the "copied from the book" check is always passed (there is no book text to copy)
The level rule (wrong -> down, partly -> stay, up after 2 correct, closing question at the goal) is unchanged.
"""

import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import httpx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.services import tutor_core as lf   # noqa: E402  (verbatim pipeline pieces, no book)

BLOOM_MODEL = ROOT.parent / "models" / "bloom_bert_study2"   # the paper's classifier (one folder up)
LOG_FILE = ROOT / "data" / "app_logs" / "tutor_log.jsonl"

FALLBACK = "Before we go on: what do you already know about this, in your own words?"
WARMUP_FALLBACK = "What do you already know about this topic, and which related ideas from the course can you name?"
NO_ANSWER = "I won't give you the answer - but you can get there yourself. Let's take a smaller step."
YES_NO = re.compile(r"^(?:have|has|had|do|does|did|is|are|was|were|can|could|will|would|should|isn't|aren't|don't|"
                    r"doesn't)\b", re.I)                    # a question starting like this can be answered yes / no
# fix 2026-12-04 (app only, not evaluated): llama3 sometimes misspells the output label ("FEEDMENT: ..."), which the
# exact split on "FEEDBACK:" does not remove, so the label was shown to the student. Removes a leading label of
# 3-20 capital letters followed by a colon.
LEADING_LABEL = re.compile(r"^\s*[A-Z][A-Z ]{2,19}:\s*")
ASKS_FOR_ANSWER = re.compile(r"\b(?:just|only|please)?\s*(?:tell|give|show)\s+me\s+(?:the|a)?\s*(?:answer|solution)|"
                             r"what(?:'?s| is) the answer|i give up", re.I)
DONT_KNOW = re.compile(r"\b(?:i\s*(?:do\s*n[o']?t|dont|dunno|can'?t|cannot)\s*(?:know|remember|rem[ae]mber|remeber|"
                       r"recall)|idk|no idea|no clue|not sure|i forgot|i'?m (?:lost|stuck|confused))\b", re.I)
DONT_KNOW_FEEDBACK = "No problem - let's take a smaller step."
ASKS_BACK = re.compile(r"\?\s*$|^\s*(?:what|how|why|which|who)\b|\bmeans? what\b|\bwhat (?:is|are|does|do) (?:it|that|this)\b",
                       re.I)            # a warm-up reply that is a question back to the tutor
ASKS_BACK_FEEDBACK = "Good question - we'll find that out together."
CLOSING_FEEDBACK = "That's right! 🎯 You've got the pieces now."
DONE_TEXT = ("Well done! 🎉 You answered your own question yourself. Click ✅ I understand! - "
             "or type a new question about the course.")
READING = re.compile(r"\b(?:i'?ll|i will|let me|i'?m going to|i am going to|gonna)\s+(?:go\s+(?:and\s+)?)?"
                     r"(?:read|check|look|study|review)|\bbrb\b|\bbe right back\b", re.I)
BOOK_MENTION = re.compile(r"\b(?:the|this) (?:book|text|textbook|passage|authors?)\b|\b(?:russell|norvig)\b", re.I)
BOOK_PHRASE = re.compile(r",?\s*(?:according to|as (?:described|explained|stated|mentioned|discussed|shown) in|"
                         r"(?:described|explained|mentioned|discussed) in|in|from) (?:the|this) "
                         r"(?:book|text|textbook|passage)\b(?=\s*\?\s*$)", re.I)   # only a phrase at the very end
SIMILAR = 0.4                           # content-word overlap above this = the same question reworded (calibrated on
                                        # the 2026-11-04 runs: rewordings 0.47-0.64, smaller questions 0.13-0.33)
KEEP_ALIVE = "30m"                      # keep llama3 loaded between turns (Ollama default ~5 min); replies unchanged
CORRECT_TO_STEP_UP = 2                  # correct answers in a row at a lower level before going one level up (user)
LAST_HINT = ("That was my last hint. Think about my question again and answer it in your own words - "
             "I will help you from there.")
NO_ANSWER_LAST = "I won't give you the answer - but you can get there yourself."   # when no smaller step is left

# --- fixes 2026-11-24 (app check; app not evaluated, the first guiding question is unchanged) ---
# A reply counts as "I don't know" / "I'll read first" only if it says nothing else: "I'm not sure but I think BFS
# uses a queue" is an answer and goes to the verdict; "let me look at it: BFS expands ..." is an answer, not a pause.
FILLER = {"sorry", "really", "honestly", "actually", "anything", "something", "much", "maybe", "idea", "clue", "sure",
          "first", "now", "later", "again", "book", "text", "textbook", "page", "pages", "chapter", "section", "bit",
          "little", "think", "question", "answer", "okay", "hmm", "well", "yet", "please", "thank", "thanks"}
MAX_EXTRA_WORDS = 3                     # content words besides the "I'll read" phrase that still count as a pause
# A question back to the tutor after the warm-up (asks what a word means / asks the tutor to explain) is not an
# answer: no verdict, the level stays, the tutor repeats its question (same idea as the warm-up rule).
ASKS_BACK_MAIN = re.compile(r"^\s*(?:what|how|why|which|who|can you|could you|would you)\b.*\?\s*$|\bmeans? what\b|"
                            r"\bwhat do you mean\b|\b(?:do\s*n[o']?t|dont) (?:understand|get) (?:the|your) question\b",
                            re.I | re.S)
ASKS_BACK_MAIN_TEXT = ("Good question - let's find that out step by step. Try my question first, or click 💡 for a "
                       "smaller step:")
# A reply with no words at all ("?", "...", "??") or only "huh"/"hmm"/"ok"/"what" is not an answer (app check
# 2026-11-25: llama3 judged the reply "?" as correct): no verdict, the level stays, the tutor repeats its question.
NO_CONTENT = re.compile(r"^[\W_]*(?:(?:huh|hm+|eh|ok(?:ay)?|what)[\W_]*)?$", re.I)
NO_CONTENT_TEXT = ("I didn't get an answer there. Try my question in your own words - or click 💡 for a smaller "
                   "step:")
SHARED_WORDS = 6                       # a question sharing a run of 6 words with an earlier one = the same question
# Feedback the student must not see (live test 2026-11-24): a sentence that names the answer ("... is actually an
# 'agent'"), praise for a wrong answer, or a question inside the feedback -> replaced by a fixed sentence.
FEEDBACK_LEAK = re.compile(r"\b(?:actually|the (?:right |correct )?answer (?:is|was)|is called|are called|"
                           r"the (?:correct|right) (?:term|word|answer)|should (?:be|have been)|is known as|"
                           r"are known as|in fact)\b", re.I)
PRAISE = re.compile(r"\b(?:right track|correct|well done|great|exactly|that'?s right|good job|nice|spot on|"
                    r"excellent|perfect)\b", re.I)
FIXED_FEEDBACK = {"correct": "That's right!",
                  "partly": "Part of that is right - let's look at it more closely.",
                  "wrong": "Not quite yet - let's look at it from another side."}
CORRECTION = re.compile(r"\b(?:not necessarily|isn'?t|is not|doesn'?t|does not|aren'?t|are not|don'?t|do not|"
                        r"cannot|can'?t|incorrect|wrong|mistake)\b", re.I)   # a sentence that corrects = states facts
BOOK_START = re.compile(r"^\s*(?:according to|as (?:described|explained|stated) in|based on|in) (?:the|this) "
                        r"(?:book|text|textbook|passage|authors?)\s*,?\s*", re.I)
BOOK_ANY = re.compile(r"\b(?:the|this) (?:book|text|textbook|passage)\b|\bthe authors?\b|"
                      r"\brussell (?:and|&) norvig\b|\b(?:russell|norvig)\b", re.I)

# app turns (our own wording; not evaluated). The extra rules against leading yes/no questions, repeating the
# student's question and "just tell me" were suggested in a prompt review on 2026-10-25; the evaluated tutor prompt
# (TUTOR_RULES) stays frozen.
WARMUP_RULES = """You are a friendly Socratic tutor for a university course on Artificial Intelligence.
A student has just asked a question. Before you work on it together, find out what the student already knows.
Rules:
1. Ask exactly ONE short, friendly question (one sentence, at most about 20 words) about what the student already
   knows about the topic of their question or the wider topic around it, for example which related methods, terms
   or examples they know.
2. Never give the answer, a definition or an explanation, not even partly.
3. Do not repeat the student's question in other words, and do not ask a yes/no question. Do not ask about the same
   point as your main question (given below): the warm-up is about what the student knows around the topic.
4. Do not mention "the book" or "the text".
5. Do not mention page, chapter, section, table or figure numbers.
6. Output exactly one line: QUESTION: <your question>"""

WARMUP_FEEDBACK_RULES = """You are a friendly Socratic tutor for a university course on Artificial Intelligence.
You asked the student what they already know, and the student replied.
Rules:
1. Write ONE short, encouraging sentence on the reply: say what is right or useful in it. If the student knows little
   or nothing, say that this is fine and that you will work it out together.
2. Never give the answer, a definition, an explanation or facts that the student has not said.
3. Do not ask a question.
4. Output exactly one line: FEEDBACK: <one sentence>"""

VERDICT_RULES = """You check a student's answer in a university course on Artificial Intelligence.
Rules:
1. Judge only whether the student's answer to the tutor's question is right, using your knowledge of the topic.
2. correct = the answer is right (it may be short or informal); partly = some of it is right but something important
   is missing or wrong; wrong = it is wrong, off topic, or the student does not know.
3. Output exactly one line: VERDICT: correct | partly | wrong"""

ANSWER_RULES = """You are a Socratic tutor for a university course on Artificial Intelligence.
The student is answering your last guiding question.
Rules:
1. Write ONE short feedback sentence on the student's answer: say what is right in it, or which part to think about
   again. If the answer is right, say so. Never correct it by stating the right answer.
2. Never give the answer, a definition, a solution or a final result, not even partly. Do not state facts that the
   student has not said. Never say why the answer to the student's FIRST question is true.
3. Then ask exactly ONE short guiding question (at most about 25 words) that takes the student one step further.
4. The question must not contain the answer: no yes/no question that states it (such as "Isn't it true that ...?"),
   and do not repeat a question you already asked.
5. If the student asks you to just tell them the answer, still reply with feedback and a guiding question.
6. Do not mention page, section, table or figure numbers.
7. Two levels are given. The LEARNING GOAL is the student's first question at its level: it never changes. Write
   your question at the LEVEL FOR YOUR NEXT QUESTION, about the same topic, as one step towards the learning goal.
   If that level is LOWER than the level of your last question, ask about ONE smaller piece the student needs
   first (one fact, term or step), not your last question in other words.
   Your feedback must agree with the given judgement of the answer (correct / partly / wrong): never call a wrong
   answer "on the right track".
9. Do not mention "the book" or "the text" (the student does not see it).
8. Output exactly two lines:
FEEDBACK: <one sentence>
QUESTION: <your question>"""

HINT_RULES = """You are a Socratic tutor for a university course on Artificial Intelligence.
The student is stuck and asked for a hint.
Rules:
1. Reply with exactly ONE short guiding question (one sentence, at most about 25 words) that is easier than your
   earlier question and helps the student take the first step.
2. Never give the answer, a definition, a solution or a final result, not even partly.
3. The question must not contain the answer: no yes/no question that states it (such as "Isn't it true that ...?"),
   and do not repeat the student's question or your earlier question in other words.
4. Do not mention "the book" or "the text".
5. Do not mention page, section, table or figure numbers.
6. Write your question at the cognitive level you are asked for. Ask about ONE small piece the student needs first
   (one fact, term or step).
7. Output exactly one line in this form: QUESTION: <your question>"""

log = logging.getLogger("tutor")


@dataclass
class Topic:
    """One student question and everything the tutor keeps while the student works on it."""
    typed: str
    rewritten: str
    level: str                          # BERT level of the rewritten question = target level
    confidence: float
    similarity: float
    chunks: list                        # [(label, text, pages)] within the 5,000-character budget
    current_level: str = ""             # level of the tutor's next / last question (starts at the goal level)
    last_question: str = ""
    history: List[tuple] = field(default_factory=list)   # [(tutor question, reply, verdict, asked level, next level)]
    correct_streak: int = 0             # correct answers in a row at the current level
    goal_reached: bool = False
    closing: bool = False               # the closing question ('answer your own question') was asked
    finished: bool = False              # the student answered their own question -> the next typed text = new question
    hints_used: int = 0
    asked: List[str] = field(default_factory=list)
    phase: str = "warmup"               # warmup -> main (after the student's first reply or a hint)
    bloom_question: str = ""            # the evaluated Bloom-level question, shown after the warm-up

    @property
    def book_text(self):
        return " ".join(doc for _, doc, _ in self.chunks)

    @property
    def places(self):
        """Book places in search order, one per section, pages of the same section merged: [(pages, section)]."""
        spans = []                      # [section, first, last]; pages of one section merged only if they touch
        for label, _, pages in self.chunks:
            section = label.split(", ", 1)[1].rstrip("]")
            first, last = (int(p) for p in (str(pages).split("-") * 2)[:2])
            for span in spans:
                if span[0] == section and first <= span[2] + 1 and last >= span[1] - 1:
                    span[1], span[2] = min(span[1], first), max(span[2], last)
                    break
            else:
                spans.append([section, first, last])
        return [(f"{a}" if a == b else f"{a}-{b}", section) for section, a, b in spans]


@dataclass
class Turn:
    """One tutor reply with everything the app shows and logs."""
    kind: str                           # warmup | question | redirected | feedback | hint | page hint | no more hints | fallback
    text: str
    details: dict


def check_reply(question, book, student, n=5):
    """Our checks in code (the Step 9 rule checks + 'copied'): 1 = kept."""
    question = question or ""
    copied = (lf.word_ngrams(question, n) & lf.word_ngrams(book, n)) - lf.word_ngrams(student, n)
    return {"one_question": int(question.count("?") == 1),
            "ends_with_q": int(question.strip().endswith("?")),
            "short": int(0 < len(question.split()) <= lf.MAX_WORDS),
            "no_reference": int(not lf.REFERENCE.search(question)),
            "not_copied": int(not copied)}


def is_repeat(question, asked, limit=0.8):
    """True if the question shares >= 80 % of its content words with a question the tutor already asked."""
    words = lf.content_words(question)
    return any(words and len(words & lf.content_words(a)) / len(words | lf.content_words(a)) >= limit
               for a in asked)


def overlaps(question, earlier, limit=SIMILAR):
    """True if the question shares more than `limit` of its content words with any earlier question (a rewording)."""
    words = lf.content_words(question)
    return any(words and len(words & lf.content_words(e)) / len(words | lf.content_words(e)) > limit
               for e in earlier if e)


def rewords(question, earlier, limit=SIMILAR, n=SHARED_WORDS):
    """True if the question is an earlier question in other words: content-word overlap above `limit` OR a shared
    run of n words (the overlap alone missed 'What is the main advantage of depth-first search over breadth-first
    search when it comes to memory usage?' vs the main question, 0.38; app check 2026-11-24)."""
    grams = lf.word_ngrams(question, n)
    return overlaps(question, earlier, limit) or any(grams & lf.word_ngrams(e, n) for e in earlier if e)


def only_says(pattern, answer, extra=0):
    """True if the reply matches `pattern` and has at most `extra` other content words (fillers not counted)."""
    if not pattern.search(answer):
        return False
    rest = lf.content_words(pattern.sub(" ", answer)) - FILLER - {"idk", "dunno"}
    return len(rest) <= extra


def is_dont_know(answer):
    """'I don't know' and similar with nothing else in the reply (an unsure answer WITH content is judged)."""
    return only_says(DONT_KNOW, answer)


def is_reading(answer):
    """'I'll read first' and similar; a reply that also contains an answer is judged instead."""
    return only_says(READING, answer, MAX_EXTRA_WORDS)


BOOK_SAYS = re.compile(r"\b(?:does|do) (?:the (?:book|text|textbook|authors?)|russell and norvig) "
                       r"(?:say|state|tell us|mention|write) about ", re.I)


def drop_book_mention(question):
    """Last resort: 'What does the book say about X?' -> 'What do you know about X?'; cut ', according to the book'
    at the end; keeps the question mark."""
    question = BOOK_SAYS.sub("do you know about ", question)
    return re.sub(r"\s+\?", "?", BOOK_PHRASE.sub("", question)).strip()


def tidy_question(question):
    """What the student sees of a question (fix 2026-11-24): 'According to the book, how ...?' -> 'How ...?',
    'What does the book say about X?' -> 'What do you know about X?', any other mention -> 'the course'."""
    q = drop_book_mention(BOOK_START.sub("", question or ""))
    q = re.sub(r"\bdo (?:russell (?:and|&) norvig|the authors)\b", "does the course", q, flags=re.I)
    q = BOOK_ANY.sub("the course", q).strip()
    return q[:1].upper() + q[1:]


def tidy_feedback(feedback, verdict):
    """One feedback sentence the student may see: first sentence only; a fixed sentence instead if the model's
    sentence names the answer, asks a question, or praises a wrong answer (fix 2026-11-24)."""
    fb = re.split(r"(?<=[.!])\s+", (feedback or "").strip())[0].strip()
    if verdict == "wrong" or (verdict == "partly" and CORRECTION.search(fb)):   # live test: 'DFS does not
        return FIXED_FEEDBACK[verdict]                                         # necessarily use less memory'
    if not fb or "?" in fb or FEEDBACK_LEAK.search(fb) or BOOK_ANY.search(fb) \
            or (verdict == "wrong" and PRAISE.search(fb)):
        return FIXED_FEEDBACK.get(verdict, "")
    return fb


def lower_level(level, steps):
    i = lf.BLOOM_LEVELS.index(level) - steps
    return lf.BLOOM_LEVELS[i] if i >= 0 else None


def next_level(goal, current, verdict, streak):
    """Level of the next tutor question (our own rule, user decision 2026-11-04; app only, not evaluated).
    goal = level of the first question (destination); current = level of the question just answered;
    verdict = correct / partly / wrong; streak = correct answers in a row at `current` BEFORE this answer.
    Returns (level, new streak, goal reached, reason)."""
    if verdict == "wrong":
        down = lower_level(current, 1)
        return (down or current), 0, False, (f"wrong -> one level down to {down}" if down
                                             else "wrong -> stay at Remember (lowest level)")
    if verdict == "partly":
        return current, 0, False, f"partly right -> stay at {current}, new question (count reset)"
    streak += 1
    if current == goal:
        return goal, streak, True, f"correct at the goal level {goal} -> goal reached"
    if streak >= CORRECT_TO_STEP_UP:
        up = lf.BLOOM_LEVELS[lf.BLOOM_LEVELS.index(current) + 1]
        return up, 0, False, (f"correct {streak} in a row at {current} -> prerequisite established, "
                              f"one level up to {up}")
    return current, streak, False, (f"correct ({streak} of {CORRECT_TO_STEP_UP} at {current}) -> "
                                    f"stay at {current} to check the prerequisite")


def level_block(level):
    explain, words, example = lf.LEVEL_GUIDE[level]
    return (f"Cognitive level for your question: {level} - a question that {explain}. "
            f"Typical question words: {words}.\n"
            f"Example of a {level} question on another topic (binary search): {example}")


def book_block(chunks):
    return "\n\n".join(f"{label}\n{doc}" for label, doc, _ in chunks)


class Tutor:
    """The evaluated tutor pipeline plus the app's answer and hint turns."""

    def __init__(self, bloom_model=BLOOM_MODEL, log_file=LOG_FILE):
        start = time.time()
        self.classifier = lf.bloom_classifier(str(bloom_model))
        self.log_file = Path(log_file) if log_file else None
        log.info("READY | tutor WITHOUT the book | BERT %s | generator %s | %.1f s",
                 Path(bloom_model).name, lf.GEN_MODEL, time.time() - start)

    # ------------------------------------------------------------------ status
    def status(self):
        """What the sidebar shows: Ollama models, database, classifier, settings."""
        out = {"bloom_model": BLOOM_MODEL.name, "generator": lf.GEN_MODEL}
        try:
            tags = httpx.get(f"{lf.OLLAMA_URL}/api/tags", timeout=5).json()["models"]
            names = {m["name"].split(":")[0]: m["digest"][:12] for m in tags}
            out["ollama"] = True
            out["generator_version"] = names.get(lf.GEN_MODEL, "missing")
        except Exception as e:                                      # Ollama not running
            out["ollama"] = False
            out["ollama_error"] = str(e)
        return out

    # ------------------------------------------------------------------ 1. a new question (evaluated pipeline)
    def ask(self, typed):
        """Rewrite -> BERT level -> book search -> threshold -> one Socratic question (= notebook tutor_walkthrough,
        Step 8 version A). Returns (Turn, Topic or None if redirected)."""
        t0 = time.time()
        log.info("=" * 100)
        log.info("NEW QUESTION | typed: %s", typed)

        rewritten, raw, failed = lf.rewrite_question(typed)
        t1 = time.time()
        log.info("[1 rewrite]  %s%s  (%.1f s)", rewritten, "  (FAILED: typed text kept)" if failed else "", t1 - t0)

        level, confidence = (x[0] for x in lf.predict_levels(self.classifier, [rewritten]))
        t2 = time.time()
        log.info("[2 BERT]     Bloom level %s, confidence %.3f  (%.1f s)", level, confidence, t2 - t1)

        chunks, similarity = [], None                               # no book search (tutor without the book)
        t3 = time.time()
        log.info("[3 search]   none - tutor without the book")

        details = {"typed": typed, "rewritten": rewritten, "rewrite_failed": failed, "bloom_level": level,
                   "bert_confidence": confidence, "places": [], "seconds": {}}
        details["seconds"] = {"rewrite": round(t1 - t0, 1), "bert": round(t2 - t1, 1)}

        topic = Topic(typed, rewritten, level, confidence, similarity, chunks, current_level=level)
        details["places"] = topic.places
        prompt = lf.tutor_prompt_no_book(typed, level)          # version B: the TYPED text, no book text
        question, tries = self._generate(prompt, lf.TUTOR_RULES_NO_BOOK, "4 tutor")
        details["seconds"]["tutor"] = round(time.time() - t3, 1)
        details["tries"] = tries
        if question is None:
            log.info("[4 tutor]    FORMAT FAILED twice -> fallback message")
            topic.phase, topic.last_question = "main", FALLBACK
            turn = Turn("fallback", FALLBACK, details)
        else:
            details["checks"] = check_reply(question, topic.book_text, typed)
            log.info("[5 checks]   %s", details["checks"])
            topic.bloom_question = tidy_question(question)         # shown text (no 'according to the book');
            topic.asked.append(topic.bloom_question)                 # the evaluated text stays in details
            details["bloom_question"] = question
            t4 = time.time()
            warmup_prompt = (f"Student question: {typed}\n"
                             f"Your main question (asked later - do not ask the same point): {question}\n\n"
                             f"Write your one warm-up question now, as one line:\nQUESTION:")
            warmup = None
            for seed in (lf.GEN_OPTIONS["seed"], lf.GEN_OPTIONS["seed"] + 1):
                raw = lf.ask_generator(warmup_prompt, seed, rules=WARMUP_RULES)
                q = lf.parse_question(raw)
                usable = bool(q) and not lf.REFERENCE.search(q) and not YES_NO.match(q) \
                    and not is_repeat(q, [typed, rewritten]) and not overlaps(q, [question]) \
                    and not BOOK_MENTION.search(q)
                log.info("[6 warm-up]  seed %d raw reply: %s -> %s | usable (no yes/no, no page, no repeat, "
                         "not the main question, no 'the book'): %s",
                         seed, raw.replace("\n", " | "), q, usable)
                if usable:
                    warmup = q
                    break
            if warmup is None:
                warmup = WARMUP_FALLBACK
                log.info("[6 warm-up]  no usable warm-up -> fixed warm-up question")
            details["seconds"]["warmup"] = round(time.time() - t4, 1)
            topic.last_question = warmup
            topic.asked.append(warmup)
            details["warmup"] = warmup
            turn = Turn("warmup", warmup, details)
        details["seconds"]["total"] = round(time.time() - t0, 1)
        log.info("DONE in %.1f s", details["seconds"]["total"])
        self._record("ask", turn)
        self._keep_warm()
        return turn, topic

    # ------------------------------------------------------------------ 2. the student answers (not evaluated)
    def answer(self, topic, answer):
        """One feedback sentence on the answer (no solution) + one next guiding question at the current level."""
        t0 = time.time()
        log.info("=" * 100)
        log.info("ANSWER | topic: %s | tutor asked: %s | student: %s", topic.typed, topic.last_question, answer)
        if topic.finished:                                          # the UI sends this as a new question; guard
            turn = Turn("new", "This topic is finished. 🎉 Type a new question about the course.", {"finished": True})
            self._record("answer", turn)
            return turn
        if is_reading(answer):                                     # not an answer: wait, same question and level
            if topic.phase == "warmup":
                topic.phase, topic.last_question, topic.current_level = "main", topic.bloom_question, topic.level
            log.info("[answer]     the student will read first -> no verdict, same question, level %s",
                     topic.current_level or topic.level)
            turn = Turn("feedback", "Good idea - take your time. 📖 When you are back, answer my question:\n\n"
                        f"{topic.last_question}", {"answer": answer, "reading": True, "seconds": 0.0})
            self._record("answer", turn)
            return turn
        if ASKS_FOR_ANSWER.search(answer):                          # never the answer: the next hint instead
            log.info("[answer]     the student asks for the answer -> no answer, the next hint")
            turn = self.hint(topic)
            prefix = NO_ANSWER if turn.kind == "hint" else NO_ANSWER_LAST    # no 'smaller step' if none follows
            turn.text = f"{prefix}\n\n{turn.text}"
            turn.details["asked_for_answer"] = True
            return turn
        if topic.phase == "warmup":
            return self._after_warmup(topic, answer, t0)
        if NO_CONTENT.match(answer.strip()):                        # "?" etc.: no verdict, same question + level
            log.info("[answer]     the reply has no content -> no verdict, same question, level %s",
                     topic.current_level or topic.level)
            turn = Turn("feedback", f"{NO_CONTENT_TEXT}\n\n{topic.last_question}",
                        {"answer": answer, "no_content": True, "seconds": round(time.time() - t0, 1)})
            self._record("answer", turn)
            return turn
        if ASKS_BACK_MAIN.search(answer.strip()):                   # a question back: no verdict, same level
            log.info("[answer]     the student asks back -> no verdict, same question, level %s",
                     topic.current_level or topic.level)
            turn = Turn("feedback", f"{ASKS_BACK_MAIN_TEXT}\n\n{topic.last_question}",
                        {"answer": answer, "asked_back": True, "seconds": round(time.time() - t0, 1)})
            self._record("answer", turn)
            return turn
        (shown,), (confidence,) = lf.predict_levels(self.classifier, [answer])     # display only
        verdict = self._verdict(topic, answer)
        asked_level = topic.current_level or topic.level
        if topic.closing:                                           # the answer to the closing question
            topic.closing = False
            if verdict == "correct":
                topic.finished = True
                topic.history.append((topic.last_question, answer, verdict, asked_level, asked_level))
                log.info("[closing]    the student answered their own question correctly -> topic finished")
                turn = Turn("done", DONE_TEXT, {"answer": answer, "verdict": verdict, "goal_level": topic.level,
                                                "level": topic.level, "finished": True,
                                                "reply_level": shown, "reply_confidence": confidence,
                                                "asked_level": asked_level,
                                                "level_reason": "own question answered correctly -> finished",
                                                "seconds": round(time.time() - t0, 1)})
                self._record("answer", turn)
                return turn
            log.info("[closing]    own question answered %s -> back to the level rule", verdict)
        level, topic.correct_streak, reached, reason = next_level(topic.level, asked_level, verdict,
                                                                  topic.correct_streak)
        newly_reached = reached and not topic.goal_reached
        topic.goal_reached = topic.goal_reached or reached
        log.info("[level]      goal %s | asked at %s | verdict %s | BERT of the reply %s (%.3f, display only) "
                 "| next question at %s (%s)", topic.level, asked_level, verdict, shown, confidence, level, reason)
        topic.history.append((topic.last_question, answer, verdict, asked_level, level))
        topic.current_level = level
        earlier = "".join(f"Tutor: {q}\nStudent: {a}\n" for q, a, *_ in topic.history[-4:-1])
        prompt = (f"LEARNING GOAL: the student's first question \"{topic.typed}\" at the {topic.level} level.\n"
                  f"LEVEL FOR YOUR NEXT QUESTION: {level}.\n{level_block(level)}\n\n"
                  + (f"Earlier turns:\n{earlier}\n" if earlier else "")
                  + f"Your last guiding question: {topic.last_question}\n"
                  f"Student's answer: {answer}\n"
                  f"Judgement of the answer: {verdict}\n\n"
                  f"Write the two lines now:\nFEEDBACK:")
        details = {"answer": answer, "goal_level": topic.level, "asked_level": asked_level, "verdict": verdict,
                   "reply_level": shown, "reply_confidence": confidence, "level": level, "level_reason": reason,
                   "streak": topic.correct_streak, "goal_reached": topic.goal_reached}
        if reached and topic.last_question == topic.bloom_question:   # the main question itself answered: done
            topic.finished = True
            details.update(finished=True, level_reason="main question answered correctly at the goal level -> finished",
                           seconds=round(time.time() - t0, 1))
            log.info("[closing]    the Bloom-level main question answered correctly -> topic finished")
            turn = Turn("done", DONE_TEXT.replace("your own question", "the main question"), details)
            self._record("answer", turn)
            return turn
        if reached:                                                 # correct at the goal level: closing question
            topic.closing = True                                    # (fixed text, no LLM)
            question = f"Can you now answer your own question in your own words: \"{topic.typed.strip()}\"?"
            question = question.replace('?"?', '?"').replace('."?', '"?')
            topic.last_question = question
            topic.asked.append(question)
            details.update(closing=True, newly_reached=newly_reached, question=question,
                           seconds=round(time.time() - t0, 1))
            log.info("[closing]    correct at the goal level -> closing question: %s", question)
            turn = Turn("feedback", f"{CLOSING_FEEDBACK}\n\n{question}", details)
            self._record("answer", turn)
            return turn
        result = None
        going_down = lf.BLOOM_LEVELS.index(level) < lf.BLOOM_LEVELS.index(asked_level)
        seeds = [lf.GEN_OPTIONS["seed"], lf.GEN_OPTIONS["seed"] + 1] + ([lf.GEN_OPTIONS["seed"] + 2] if going_down else [])
        for seed in seeds:                  # a third try only when a smaller step is needed (fix 2026-11-24)
            raw = lf.ask_generator(prompt, seed, rules=ANSWER_RULES)
            log.info("[answer]     seed %d raw reply: %s", seed, raw.replace("\n", " | "))
            feedback, question = self._parse_feedback(raw)
            if question is None:
                log.info("[answer]     no question found")
                continue
            checks = check_reply(question, topic.book_text, topic.typed + " " + answer)
            fb_copied = (lf.word_ngrams(feedback, 5) & lf.word_ngrams(topic.book_text, 5)) \
                - lf.word_ngrams(topic.typed + " " + answer, 5)
            checks["feedback_not_copied"] = int(not fb_copied)
            checks["feedback_no_reference"] = int(not lf.REFERENCE.search(feedback)
                                                  and not BOOK_MENTION.search(feedback))
            checks["not_repeated"] = int(not is_repeat(question, topic.asked + [topic.typed, topic.rewritten]))
            checks["no_book_mention"] = int(not BOOK_MENTION.search(question))
            if going_down:                                                            # going down: a smaller piece
                checks["smaller_step"] = int(not rewords(question, [topic.last_question, topic.bloom_question]))
            log.info("[checks]     %s", checks)
            result = (feedback, question, checks, seed)
            if checks["no_reference"] and checks["feedback_not_copied"] and checks["feedback_no_reference"] \
                    and checks["not_repeated"] and checks["no_book_mention"] and checks.get("smaller_step", 1):
                break
        details["seconds"] = round(time.time() - t0, 1)
        if result is None:
            turn = Turn("fallback", FALLBACK, details)
        else:
            feedback, question, checks, seed = result
            details.update(checks=checks, seed=seed, feedback=feedback, question=question)
            if not (checks["feedback_not_copied"] and checks["feedback_no_reference"]):   # leave the feedback out
                log.info("[answer]     feedback copies the book / names a page twice -> feedback left out")
                feedback = ""
            feedback = tidy_feedback(feedback, verdict)              # no answer, no praise for a wrong answer
            if is_dont_know(answer):                                # fixed, kind feedback (no LLM sentence)
                feedback = DONT_KNOW_FEEDBACK
            if not checks["not_repeated"] and FALLBACK not in topic.asked:   # repeats a question twice (e.g. the
                log.info("[answer]     question repeated twice -> fallback question")   # student's own question)
                checks["no_reference"] = 0                          # -> handled like a page reference below
            if not checks["no_reference"]:                          # names a page/section twice: fallback question
                log.info("[answer]     question names a page/section twice -> fallback question")
                question = FALLBACK
            if not checks["no_book_mention"]:
                question = tidy_question(question)
                log.info("[answer]     'the book/text' cut from the question -> %s", question)
            topic.last_question = question
            topic.asked.append(question)
            text = f"{feedback}\n\n{question}".strip() if feedback else question
            turn = Turn("feedback", text, details)
        log.info("DONE in %.1f s", details["seconds"])
        self._record("answer", turn)
        self._keep_warm()
        return turn

    def _after_warmup(self, topic, answer, t0):
        """Feedback on what the student knows + the evaluated Bloom-level question (unchanged)."""
        prompt = (f"Student's question: {topic.typed}\n"
                  f"Your warm-up question: {topic.last_question}\nStudent's reply: {answer}\n\n"
                  f"Write the one line now:\nFEEDBACK:")
        feedback = ASKS_BACK_FEEDBACK if ASKS_BACK.search(answer) else ""
        if feedback:
            log.info("[warm-up]    the reply is a question back -> fixed feedback (no LLM)")
        for seed in (() if feedback else (lf.GEN_OPTIONS["seed"], lf.GEN_OPTIONS["seed"] + 1)):
            raw = lf.ask_generator(prompt, seed, rules=WARMUP_FEEDBACK_RULES)
            line = LEADING_LABEL.sub("", re.sub(r"\s+", " ", raw.split("FEEDBACK:")[-1]).strip()).split("?")[0].strip()
            copied = (lf.word_ngrams(line, 5) & lf.word_ngrams(topic.book_text, 5)) \
                - lf.word_ngrams(topic.typed + " " + answer, 5)
            log.info("[warm-up]    seed %d raw reply: %s | copied from the book: %s", seed, raw.replace("\n", " | "),
                     bool(copied))
            if line and not copied and not lf.REFERENCE.search(line) and not BOOK_MENTION.search(line):
                feedback = re.split(r"(?<=[.!])\s+", line)[0].strip()   # one sentence (fix 2026-11-24)
                break
        if not feedback:
            feedback = "Thanks, that helps me see where to start."
        topic.phase, topic.last_question, topic.current_level = "main", topic.bloom_question, topic.level
        log.info("[warm-up]    feedback: %s | now the Bloom-level question (%s): %s", feedback, topic.level,
                 topic.bloom_question)
        details = {"answer": answer, "level": topic.level, "feedback": feedback, "question": topic.bloom_question,
                   "after_warmup": True, "seconds": round(time.time() - t0, 1)}
        turn = Turn("feedback", f"{feedback}\n\n{topic.bloom_question}", details)
        log.info("DONE in %.1f s", details["seconds"])
        self._record("answer", turn)
        return turn

    # ------------------------------------------------------------------ 3. hint ladder (not evaluated)
    def hint(self, topic):
        """Hint 1 and 2: a simpler question one level below the CURRENT level (at Remember: a smaller Remember
        question); hint 3: the book pages; then no more hints. No hint gives the answer."""
        t0 = time.time()
        log.info("=" * 100)
        if topic.finished:                                          # the topic is over: no hint (fix 2026-11-24)
            log.info("[hint]       topic already finished -> no hint")
            turn = Turn("new", "This topic is finished. 🎉 Type a new question about the course.",
                        {"finished": True})
            self._record("hint", turn)
            return turn
        if topic.phase == "warmup":                                 # a hint ends the warm-up: the hints build
            topic.phase, topic.last_question = "main", topic.bloom_question   # on the Bloom-level question
            topic.current_level = topic.level
        topic.closing = False                                       # a hint during the closing question cancels it
        current = topic.current_level or topic.level
        step = topic.hints_used
        topic.hints_used += 1
        log.info("HINT %d | topic: %s | goal level %s | current level %s", topic.hints_used, topic.typed,
                 topic.level, current)
        details = {"hint": topic.hints_used, "target_level": topic.level, "goal_level": topic.level}
        level = lower_level(current, 1) or "Remember"               # one level below the CURRENT level

        if step < 2:                                                # a simpler question, one Bloom level lower
            prompt = (f"{level_block(level)}\n\n"
                      f"Student question: {topic.typed}\n"
                      f"The student asked for a hint. Your earlier question was: {topic.last_question}\n"
                      f"Ask a different, simpler question that helps the student take the first step.\n\n"
                      f"Write your one guiding question now, as one line:\nQUESTION:")
            question, checks = None, None
            for seed in (lf.GEN_OPTIONS["seed"], lf.GEN_OPTIONS["seed"] + 1, lf.GEN_OPTIONS["seed"] + 2):
                raw = lf.ask_generator(prompt, seed, rules=HINT_RULES)
                q = lf.parse_question(raw)
                log.info("[hint]       level %s, seed %d raw reply: %s -> %s", level, seed,
                         raw.replace("\n", " | "), q)
                if q is None:
                    continue
                checks = check_reply(q, topic.book_text, topic.typed)
                checks["not_repeated"] = int(not is_repeat(q, topic.asked + [topic.typed, topic.rewritten]))
                checks["smaller_step"] = int(not rewords(q, [topic.last_question, topic.bloom_question]))
                checks["no_book_mention"] = int(not BOOK_MENTION.search(q))
                log.info("[checks]     %s", checks)
                question = q
                if checks["no_reference"] and checks["not_repeated"] and checks["smaller_step"] \
                        and checks["no_book_mention"]:
                    break
            details.update(level=level, checks=checks)
            if question is None or not checks["no_reference"] or not checks["not_repeated"] \
                    or not checks["smaller_step"]:          # 'copied' only shown; a reworded question = no hint
                log.info("[hint]       no usable question (none / page ref / repeat / rewording) after 3 tries")
                log.info("[hint]       no usable question -> go to the page hint")
                topic.hints_used = 3
                return self._page_hint(topic, details, t0)
            if not checks["no_book_mention"]:
                question = tidy_question(question)
            topic.current_level, topic.last_question, topic.correct_streak = level, question, 0
            topic.asked.append(question)
            turn = Turn("hint", question, details)
        elif step == 2:
            return self._page_hint(topic, details, t0)
        else:
            log.info("[hint]       no more hints")
            turn = Turn("no more hints", LAST_HINT, details)
        details["seconds"] = round(time.time() - t0, 1)
        log.info("DONE in %.1f s", details["seconds"])
        self._record("hint", turn)
        self._keep_warm()
        return turn

    def _page_hint(self, topic, details, t0):
        """No book pages to point to (tutor without the book): the last-hint message instead."""
        details.update(seconds=round(time.time() - t0, 1))
        log.info("[hint]       no book pages (tutor without the book) -> no more hints")
        turn = Turn("no more hints", LAST_HINT, details)
        self._record("hint", turn)
        return turn

    # ------------------------------------------------------------------ helpers
    def _keep_warm(self):
        """Ask Ollama to keep llama3 loaded for KEEP_ALIVE (no prompt = no text generated; replies unchanged)."""
        try:
            httpx.post(f"{lf.OLLAMA_URL}/api/generate", json={"model": lf.GEN_MODEL, "keep_alive": KEEP_ALIVE},
                       timeout=120)
        except Exception as e:                                      # never block the app for this
            log.info("[keep warm]  failed: %s", e)

    def _verdict(self, topic, answer):
        """correct / partly / wrong for the student's answer (llama3 vs the book text; 'I don't know' = wrong).
        The generator judges here (no other model loaded in the app) -> a limit; unreadable reply -> partly."""
        if is_dont_know(answer):
            log.info("[verdict]    'I don't know' -> wrong (no LLM)")
            return "wrong"
        prompt = (f"Tutor's question: {topic.last_question}\n"
                  f"Student's answer: {answer}\n\nWrite the one line now:\nVERDICT:")
        raw = lf.ask_generator(prompt, lf.GEN_OPTIONS["seed"], rules=VERDICT_RULES)
        text = raw.split("VERDICT:")[-1].lower()
        text = re.sub(r"\b(?:incorrect|not\s+(?:correct|right)|false)\b", "wrong", text)   # fix 2026-11-24: 'not
        text = re.sub(r"\bpartially\b|\bpartly\s+correct\b", "partly", text)              # correct' was 'correct'
        found = re.findall(r"\b(correct|partly|wrong)\b", text)
        verdict = found[0] if found else "partly"
        log.info("[verdict]    raw reply: %s -> %s", raw.replace("\n", " | "), verdict)
        return verdict

    def _generate(self, prompt, rules, tag):
        """Format check + one retry (seed 42, then 43), as in the notebook."""
        for tries, seed in enumerate((lf.GEN_OPTIONS["seed"], lf.GEN_OPTIONS["seed"] + 1), start=1):
            raw = lf.ask_generator(prompt, seed, rules=rules)
            question = lf.parse_question(raw)
            log.info("[%s]    seed %d raw reply: %s -> %s", tag, seed, raw.replace("\n", " | "), question)
            if question:
                return question, tries
        return None, 2

    @staticmethod
    def _parse_feedback(raw):
        """(feedback sentence, question) from 'FEEDBACK: ... QUESTION: ...?'; question None if missing."""
        question = lf.parse_question(raw) if "QUESTION:" in raw else None
        match = re.search(r"FEEDBACK:\s*(.+?)(?:\n|QUESTION:|$)", raw, re.S)
        feedback = re.sub(r"\s+", " ", match.group(1)).strip() if match else ""
        if not match and "QUESTION:" in raw:                         # the prompt already ended with 'FEEDBACK:'
            feedback = re.sub(r"\s+", " ", raw.split("QUESTION:")[0]).strip()
        return LEADING_LABEL.sub("", feedback), question

    def _record(self, action, turn):
        """Append one line per tutor reply to the JSONL log (for later analysis)."""
        if self.log_file is None:
            return
        record = {"time": datetime.now().isoformat(timespec="seconds"), "action": action, "kind": turn.kind,
                  "reply": turn.text, **turn.details}
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as e:
            log.warning("could not write %s: %s", self.log_file, e)
