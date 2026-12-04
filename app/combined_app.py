"""Same Question, Different Bloom Level? -- both demos in one app.

Two pages, chosen in the sidebar:
  1. Rewriting demo -- app/rewrite_app.py (student question -> BERT level -> llama3 rewrite -> BERT level again)
  2. Tutor          -- tutor_conversation_Q044_no_book/frontend/tutor_app.py (the Socratic tutor without the textbook)

Both pages are the existing app files, used unchanged; this file only puts them under one menu.
Start with run_tutor_app.bat in the main folder (or: python -m streamlit run app/combined_app.py).
Needs Ollama with llama3.
"""

import importlib.util
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
REWRITE_PAGE = HERE / "rewrite_app.py"
TUTOR_FILE = HERE.parent / "tutor_conversation_Q044_no_book" / "frontend" / "tutor_app.py"


def tutor_page():
    """Load the tutor app file once and run its main(); the file starts main() only when run directly."""
    module = sys.modules.get("tutor_app")
    if module is None:
        spec = importlib.util.spec_from_file_location("tutor_app", TUTOR_FILE)
        module = importlib.util.module_from_spec(spec)
        sys.modules["tutor_app"] = module
        spec.loader.exec_module(module)
    module.main()


page = st.navigation([
    st.Page(REWRITE_PAGE, title="Rewriting demo", icon="🧭", default=True),
    st.Page(tutor_page, title="Tutor", icon="🎓", url_path="tutor"),
])
page.run()
