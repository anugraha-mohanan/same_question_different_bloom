"""Same Question, Different Bloom Level? -- demo app.

A student-style question -> BERT Bloom level -> llama3 rewrite in textbook style -> BERT Bloom level again.
Start with run_app.bat (or: python -m streamlit run app/rewrite_app.py). Needs Ollama with llama3 for the rewrite.
Uses exactly the rewrite prompt/settings and the BERT classifier of the experiment (src/rewrite_bloom.py).
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from rewrite_bloom import BLOOM_LEVELS, GEN_MODEL, BloomBert, generator_version, rewrite_question  # noqa: E402

# 5 student-style questions from the TEST set (one per level; in the official run rewriting moved BERT to the
# question's level for all five). level = the question's level in the evaluation set.
EXAMPLES = [
    {"id": "Q002", "text": "what was that turing test thing again", "level": "Remember"},
    {"id": "Q092", "text": "passive vs active rl?", "level": "Understand"},
    {"id": "Q020", "text": "whats the actual difference between bfs and dfs, they both just visit nodes??", "level": "Analyze"},
    {"id": "Q082", "text": "is the gittins index thing actually a good way to solve bandits", "level": "Evaluate"},
    {"id": "Q036", "text": "how do i make a function that scores a checkers position", "level": "Create"},
]

LEVEL_COLORS = {"Remember": "#2a78d6", "Understand": "#1baf7a", "Apply": "#eda100",
                "Analyze": "#eb6834", "Evaluate": "#e34948", "Create": "#6250d6"}

st.set_page_config(page_title="Same Question, Different Bloom Level?", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Loading the BERT Bloom classifier ...")
def load_bert():
    return BloomBert()


@st.cache_data(show_spinner=False)
def rewrite(text):
    """llama3 rewrite (temperature 0, seed 42 -> the same text gives the same rewrite, so it is cached)."""
    return rewrite_question(text)


@st.cache_data(ttl=60, show_spinner=False)
def ollama_status():
    try:
        return True, generator_version()
    except Exception as error:  # Ollama not running or llama3 not pulled
        return False, f"{type(error).__name__}: {error}"


def classify(bert, text):
    levels, confs = bert.predict([text])
    return levels[0], confs[0]


def level_badge(level, confidence):
    color = LEVEL_COLORS[level]
    number = BLOOM_LEVELS.index(level) + 1
    return (f"<div style='margin:6px 0 18px 0'>"
            f"<span style='background:{color};color:white;padding:5px 14px;border-radius:14px;font-weight:600;"
            f"font-size:1.05rem'>{number} · {level}</span>"
            f"<span style='margin-left:10px;color:#6b6a66'>BERT confidence {confidence:.0%}</span></div>")


def question_box(label, text):
    st.markdown(f"<div style='font-size:0.85rem;color:#6b6a66;text-transform:uppercase;letter-spacing:.04em'>{label}</div>"
                f"<div style='border:1px solid #d8d7d2;border-radius:10px;padding:14px 16px;font-size:1.15rem;"
                f"margin-top:4px'>{text}</div>", unsafe_allow_html=True)


#  sidebar: pick or type a question

if "question" not in st.session_state:
    st.session_state.question = None

with st.sidebar:
    st.header("Student questions")
    st.caption("Pick an example (informal student wording) or type your own.")
    for ex in EXAMPLES:
        if st.button(ex["text"], key=ex["id"], use_container_width=True):
            st.session_state.question = ex
    st.divider()
    with st.form("own", clear_on_submit=False):
        own = st.text_area("Your own question", placeholder="e.g. whats the diff between bfs and dfs", height=90)
        if st.form_submit_button("Classify and rewrite", type="primary", use_container_width=True) and own.strip():
            st.session_state.question = {"id": None, "text": own.strip(), "level": None}
    st.divider()
    ok, info = ollama_status()
    st.caption(f"Rewriter: {GEN_MODEL} {info}" if ok else f"⚠️ Ollama / {GEN_MODEL} not reachable: rewriting will fail. {info}")
    st.caption("Classifier: fine-tuned BERT-base, 6 Bloom levels")

#  main page

st.title("Same Question, Different Bloom Level?")
st.markdown("Rewriting informal questions before Bloom classification: **student question → BERT level → "
            "textbook-style rewrite (llama3) → BERT level again**.")

q = st.session_state.question
if q is None:
    st.info("Pick a question in the sidebar or type your own.")
    st.stop()

bert = load_bert()
left, right = st.columns(2, gap="large")

# step 1: the question as the student typed it
with left:
    question_box("1 · Student's question (as typed)", q["text"])
    typed_level, typed_conf = classify(bert, q["text"])
    st.markdown(level_badge(typed_level, typed_conf), unsafe_allow_html=True)

# step 2: rewrite in textbook style, classify again
with right:
    with st.spinner(f"{GEN_MODEL} is rewriting the question (the first call can take a few minutes while the model loads) ..."):
        try:
            rewritten, raw, failed = rewrite(q["text"])
        except Exception as error:
            st.error(f"Rewriting failed, is Ollama running with {GEN_MODEL}? ({type(error).__name__}: {error})")
            st.stop()
    question_box("2 · Rewritten in textbook style" + (" (no rewrite found, typed text kept)" if failed else ""), rewritten)
    rw_level, rw_conf = classify(bert, rewritten)
    st.markdown(level_badge(rw_level, rw_conf), unsafe_allow_html=True)

# result line
if rw_level == typed_level:
    st.markdown(f"**Same Bloom level** before and after rewriting: {typed_level}.")
else:
    step = BLOOM_LEVELS.index(rw_level) - BLOOM_LEVELS.index(typed_level)
    st.markdown(f"**The Bloom level changed:** {typed_level} → {rw_level} "
                f"({abs(step)} level{'s' if abs(step) > 1 else ''} {'up' if step > 0 else 'down'}).")
if q.get("level"):
    st.caption(f"Level of this question in our evaluation set ({q['id']}): {q['level']}. "
               f"Typed: {'✓' if typed_level == q['level'] else '✗'} · Rewritten: {'✓' if rw_level == q['level'] else '✗'}")
