"""
Tutor App

The tutor app WITHOUT THE BOOK (no textbook content, no retrieval). The backend is
backend/services/tutor_no_book.py.

    new question -> rewrite -> BERT Bloom level -> one Socratic question at that level (version B prompt)
    answer       -> verdict correct / partly / wrong -> next level (wrong: down; partly: stay; up only after 2 correct
                    in a row; goal = first question's level) -> one feedback sentence (no answer) + one next question
    hint         -> simpler question one / two Bloom levels lower -> no more hints

Start: run_tutor_app.bat (Windows) - every step is printed in that terminal.
"""

import copy
import logging
import os
import sys

import streamlit as st

# Project root (parent of frontend/) must be importable before the backend imports
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
os.environ.setdefault("HF_HUB_OFFLINE", "1")             # BERT is loaded from models/, never downloaded

from backend.services.tutor_no_book import Tutor  # noqa: E402

log = logging.getLogger("tutor")

# our own example questions (student style; not in the evaluation set)
EXAMPLES = ["forward vs backward chaining?",
            "whats the difference between bfs and dfs",
            "how does minimax decide which move to make"]

KIND_LABEL = {"warmup": "warm-up question (what you already know)", "question": "Socratic question", "redirected": "not in the course", "feedback": "feedback + next question",
              "hint": "hint: simpler question", "page hint": "hint: book pages", "no more hints": "no more hints",
              "fallback": "fallback (no usable reply)", "new": "new question", "done": "own question answered"}


@st.cache_resource(show_spinner="Loading BERT and checking Ollama...")
def get_tutor():
    """One tutor for the whole app (BERT is loaded once)."""
    if not log.handlers:                                  # print every step in the terminal
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return Tutor()


def init_session_state():
    st.session_state.setdefault("messages", [])          # {"role", "text", "kind", "details"}
    st.session_state.setdefault("topic", None)           # the question the student is working on


def add(role, text, kind="", details=None):
    st.session_state.messages.append({"role": role, "text": text, "kind": kind, "details": details or {}})


# ---------------------------------------------------------------------- actions
# Fixes 2026-11-24 (app check):
# - every tutor call is wrapped: if Ollama is down or fails (e.g. HTTP 500 after a GPU problem) the student sees a
#   friendly message instead of a Python error, and the topic is restored to its state before the call;
# - the reply is saved INSIDE the spinner: a click during the 1-5 min wait makes Streamlit stop the script when the
#   spinner closes, which used to lose the finished reply.
ERROR_TEXT = ("Sorry - the tutor could not reply just now (the language model is not reachable or failed). "
              "Please check that Ollama is running and send your message again.")


def call_tutor(spinner, call, text=None):
    """Run one tutor call; add the user message, then the reply (or a friendly error). Returns True if it worked."""
    if text is not None:
        add("user", text)
    saved = copy.deepcopy(st.session_state.topic)        # the backend changes the topic in place
    with st.spinner(spinner):
        try:
            result = call()
            turn, topic = result if isinstance(result, tuple) else (result, st.session_state.topic)
            st.session_state.topic = topic
            add("assistant", turn.text, turn.kind, turn.details)           # saved before the spinner closes
            return True
        except Exception as e:                                             # Ollama down, HTTP 500, timeout ...
            log.exception("[UI] tutor call failed: %s", e)
            st.session_state.topic = saved
            add("assistant", ERROR_TEXT, "error", {"error": f"{type(e).__name__}: {e}"})
            return False


def new_question(tutor, text):
    log.info("[UI] new question typed / example clicked")
    call_tutor("Rewriting, finding the Bloom level, writing a question "
               "(the first question can take 3-5 min while the models load; later ones about 1-2 min)...",
               lambda: tutor.ask(text), text)


def answer(tutor, text):
    log.info("[UI] answer typed")
    call_tutor("Reading your answer...", lambda: tutor.answer(st.session_state.topic, text), text)


def hint(tutor):
    log.info("[UI] button 'Hint' clicked")
    call_tutor("Finding a hint...", lambda: tutor.hint(st.session_state.topic), "💡 Can I have a hint?")


def understood():
    log.info("[UI] button 'I understand!' clicked")
    st.balloons()
    st.session_state.topic = None
    add("assistant", "Great job working it out yourself! 🎉 Ask your next question whenever you are ready.", "new")


def choose_example(text):
    st.session_state.example = text
    st.session_state.topic = None


def clear_conversation():
    log.info("[UI] button 'Clear conversation' clicked")
    st.session_state.messages, st.session_state.topic = [], None


def ask_for_hint():
    st.session_state.action = "hint"        # the hint (an LLM call with a spinner) is made in main(), see there


def start_over():
    log.info("[UI] button 'New question' clicked")
    st.session_state.topic = None
    add("assistant", "Okay! Type your next question about the course.", "new")


# ---------------------------------------------------------------------- display
def tutor_text(message):
    """What the student sees: the tutor's reply with a short framing sentence (system text, the LLM's question is
    not changed)."""
    text, kind = message["text"], message["kind"]
    if kind == "warmup":
        return (f"Good question! Before we start, tell me a bit about what you already know. 🤔\n\n**{text}**\n\n"
                f"_Type your answer below - it is fine if you don't know much yet._")
    if kind == "question":
        return (f"Good question! Let's work it out together. 🤔\n\n**{text}**\n\n"
                f"_Type your answer below, or click 💡 if you are stuck._")
    if kind == "feedback":
        feedback, _, question = text.rpartition("\n\n")
        return f"{feedback}\n\n**{question}**" if feedback else f"**{question}**"
    if kind == "hint":                  # bold only the question (bold cannot span a paragraph break)
        intro, _, question = text.rpartition("\n\n")
        return (f"{intro}\n\n" if intro else "Let's take a smaller step first:\n\n") + f"**{question}**"
    if kind == "error":
        return f"⚠️ {text}"
    if kind == "fallback":
        return f"**{text}**"
    return text


def render_details(message, show):
    """The book pages (always) and the pipeline details (if 'Show pipeline details' is on)."""
    d, kind = message["details"], message["kind"]
    if kind in ("warmup", "question", "fallback"):
        st.caption(f"🧠 Your question is at the **{d.get('bloom_level')}** level of Bloom's taxonomy")
    elif kind == "feedback" and d.get("after_warmup"):
        st.caption(f"🧠 Now a question at the **{d.get('level')}** level - the level of your question")
    elif kind == "feedback" and d.get("verdict"):
        st.caption(f"🧠 Your answer: **{d['verdict']}** → next question at **{d['level']}** "
                   f"(goal: **{d['goal_level']}**)")
        if d.get("closing"):
            st.caption("🎯 You answered at the level of your own question - now put it all together.")
    elif kind == "done":
        st.caption(f"✅ Your own question ({d.get('goal_level')} level) answered")
    elif kind == "hint":
        st.caption(f"💡 Hint {d.get('hint')}: a simpler question ({d.get('level')} level)")
    if not show or not d or kind == "new":
        return
    if kind == "error":
        with st.expander("Teacher view: error"):
            st.code(d.get("error", ""))
        return
    with st.expander("Teacher view: how the tutor got here"):
        if "rewritten" in d:
            st.markdown(
                f"1. **Rewritten** (llama3): {d['rewritten']}\n"
                f"2. **Bloom level** (BERT classifier): {d['bloom_level']}, confidence {d['bert_confidence']:.3f}\n"
                f"3. **No book search** (tutor without the book)\n"
                f"4. **Bloom-level question** (version B prompt, as generated): {d.get('bloom_question', '-')}"
                + (f" (tries: {d['tries']})" if "tries" in d else "") + "\n"
                f"5. **Shown now**: {KIND_LABEL.get(kind, kind)}"
                + (f" - warm-up question: {d['warmup']}" if d.get("warmup") else ""))
        if d.get("level_reason"):
            st.markdown(f"**Level choice:** goal {d['goal_level']} · question you answered at {d['asked_level']} · "
                        f"verdict (llama3) **{d['verdict']}** → next question at **{d['level']}** "
                        f"({d['level_reason']}). BERT level of your reply (shown only, not used): "
                        f"{d['reply_level']}, confidence {d['reply_confidence']:.3f}")
        if d.get("checks"):
            st.markdown("**Checks in code** (1 = kept): " + ", ".join(f"{k} {v}" for k, v in d["checks"].items()))
        if "seconds" in d:
            secs = d["seconds"]
            st.caption("Time: " + (" · ".join(f"{k} {v} s" for k, v in secs.items()) if isinstance(secs, dict)
                                   else f"{secs} s"))


def render_sidebar(tutor):
    with st.sidebar:
        st.header("Tutor")
        topic = st.session_state.topic
        if topic is None:
            st.info("Ask a question about the AI course.")
        else:
            st.markdown(f"**Your question:** {topic.typed}")
            st.markdown(f"**Goal level** (your first question): {topic.level}")
            st.markdown(f"**Current level** (next tutor question): **{topic.current_level or topic.level}**")
            if topic.history:
                st.caption("Level path: " + topic.level + " → " + " → ".join(
                    f"{nxt} (you: {verdict})" for _, _, verdict, _, nxt in topic.history))
            st.markdown(f"**Correct in a row at this level:** {topic.correct_streak} of 2")
            st.markdown(f"**Hints used:** {topic.hints_used}")

        st.subheader("Try an example")
        for i, text in enumerate(EXAMPLES):
            st.button(text, key=f"example_{i}", use_container_width=True, on_click=choose_example, args=(text,))

        st.divider()
        st.toggle("Teacher view (pipeline details)", value=False, key="show_details")
        st.button("Clear conversation", key="clear", use_container_width=True, on_click=clear_conversation)

        with st.expander("System status"):
            s = tutor.status()
            st.write(("✅" if s["ollama"] else "❌") + " Ollama " + ("running" if s["ollama"] else "NOT reachable"))
            st.write(f"Generator: {s['generator']} ({s.get('generator_version', '?')})")
            st.write("Course material: none (tutor without the book)")
            st.write(f"Bloom classifier: BERT {s['bloom_model']}")


def main():
    st.set_page_config(page_title="AI Course Socratic Tutor", page_icon="🎓", layout="wide",
                       initial_sidebar_state="expanded")
    init_session_state()
    tutor = get_tutor()

    st.title("🎓 AI Course Socratic Tutor")
    st.caption("I ask you guiding questions at your level - I never give you the answer.")
    render_sidebar(tutor)

    show = st.session_state.get("show_details", False)
    topic = st.session_state.topic
    messages = st.session_state.messages
    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["text"])
                continue
            st.markdown(tutor_text(message))
            render_details(message, show)

    # Buttons only set state in on_click callbacks (Streamlit runs these before the script). The tutor calls (typed
    # text, example, hint) are made here, BEFORE the quick-action buttons are drawn: no buttons are shown while the
    # tutor is thinking, and no stale second copy of a button exists in a run that ends with st.rerun() (live test
    # 2026-11-24: such a stale copy made the next click get lost).
    if st.session_state.pop("action", None) == "hint" and topic is not None and not topic.finished:
        hint(tutor)
        st.rerun()

    example = st.session_state.pop("example", None)
    placeholder = ("Ask a question about the AI course..." if topic is None or topic.finished
                   else "Answer the tutor's question (or click 🆕 New question)...")
    typed = st.chat_input(placeholder)
    if example or typed:
        if example or st.session_state.topic is None or st.session_state.topic.finished:
            new_question(tutor, example or typed)
        else:
            answer(tutor, typed)
        st.rerun()

    if topic is not None and messages:      # quick actions right under the tutor's last reply (outside the message:
        col1, col2, col3, _ = st.columns([1.2, 1.2, 1.2, 2])   # inside it every second click was lost)
        if not topic.finished:
            col1.button("💡 Give me a hint", key="hint", use_container_width=True, on_click=ask_for_hint)
        col2.button("🆕 New question", key="new_question", use_container_width=True, on_click=start_over)
        col3.button("✅ I understand!", key="understood", use_container_width=True, on_click=understood)


if __name__ == "__main__":
    main()
