"""Streamlit chat UI for InsightRAG.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import pandas as pd
import plotly.io as pio
import streamlit as st

from insightrag.loaders import DOC_SUFFIXES, TABLE_SUFFIXES
from insightrag.profiling import describe_profile
from insightrag.service import Analyst

st.set_page_config(page_title="InsightRAG", page_icon=":bar_chart:", layout="wide")

EXAMPLES = [
    "Which region's revenue dropped the most from Q2 to Q3 2025, and why?",
    "Show monthly revenue by region as a line chart.",
    "Why did Apparel returns spike in April 2025?",
    "What drove Electronics sales in late November?",
    "How is the new Austin Lakeline store performing?",
]


@st.cache_resource
def get_analyst() -> Analyst:
    return Analyst()


analyst = get_analyst()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.history = []  # list of (role, payload)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("InsightRAG")
    st.caption("Agentic RAG data analyst: numbers from SQL, reasons from documents.")
    st.markdown(f"**Model:** `{analyst.settings.llm_provider}:{analyst.settings.llm_model}`  \n"
                f"**Database:** {analyst.kb.dialect}")

    st.subheader("Data")
    if st.button("Load retail demo data", use_container_width=True):
        with st.spinner("Generating and indexing the BrightCart demo pack..."):
            stats = analyst.load_demo(log=lambda *_: None)
        st.success(f"Loaded {stats['tables']} tables and {stats['documents']} documents.")

    uploads = st.file_uploader(
        "Or upload your own CSV / Excel / PDF / Word / Markdown files",
        type=[s.lstrip(".") for s in sorted(TABLE_SUFFIXES | DOC_SUFFIXES)],
        accept_multiple_files=True,
    )
    if uploads and st.button("Ingest uploaded files", use_container_width=True):
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Loading files..."):
            paths = []
            for f in uploads:
                p = Path(tmp) / Path(f.name).name
                p.write_bytes(f.getbuffer())
                paths.append(p)
            stats = analyst.ingest(paths, log=lambda *_: None)
        st.success(f"Loaded {stats['tables']} tables and {stats['documents']} documents.")

    profiles = analyst.kb.profiles()
    if profiles:
        with st.expander(f"Data dictionary ({len(profiles)} tables)"):
            for p in profiles:
                st.markdown(f"```\n{describe_profile(p)}\n```")

    if st.button("New conversation", use_container_width=True):
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.history = []
        st.rerun()


# ------------------------------------------------------------------ chat
def render_answer(ans: dict) -> None:
    st.markdown(ans["answer"])
    for chart in ans.get("charts", []):
        st.plotly_chart(pio.from_json(chart["figure"]), use_container_width=True, key=uuid.uuid4().hex)
    with st.expander(f"How I got this: {len(ans['sql_queries'])} queries, {len(ans['sources'])} sources, "
                     f"{ans['steps']} steps, {ans['latency_s']}s"):
        for i, q in enumerate(ans["sql_queries"], 1):
            st.markdown(f"**Query {i}**")
            st.code(q["sql"], language="sql")
            if q["rows"]:
                st.dataframe(pd.DataFrame(q["rows"], columns=q["columns"]), hide_index=True)
        if ans["sources"]:
            st.markdown("**Document sources**")
            for s in ans["sources"]:
                st.markdown(f"- `{s['source']}` ({s['title']})")
                st.caption(s["snippet"])


st.header("Ask a question about your data")
if not analyst.kb.table_names():
    st.info("No data loaded yet. Click **Load retail demo data** in the sidebar, or upload your own files.")

for role, payload in st.session_state.history:
    with st.chat_message(role):
        render_answer(payload) if role == "assistant" else st.markdown(payload)

clicked = None
if not st.session_state.history and analyst.kb.table_names():
    st.markdown("Try one of these:")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex, use_container_width=True):
            clicked = ex

question = st.chat_input("e.g. Which store had the highest revenue last quarter, and why?") or clicked
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking: querying data and searching documents..."):
            try:
                ans = analyst.ask(question, thread_id=st.session_state.thread_id).to_dict()
            except Exception as e:  # noqa: BLE001 - show errors (e.g. missing API key) in the UI
                st.error(f"{type(e).__name__}: {e}")
                st.stop()
        render_answer(ans)
    st.session_state.history.append(("assistant", ans))
