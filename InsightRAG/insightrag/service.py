"""High-level API used by the CLI, FastAPI backend, Streamlit app and eval runner."""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .agent import build_agent
from .config import Settings, get_settings
from .knowledge import KnowledgeBase
from .retrieval import build_retriever
from .tools import make_tools

THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class Answer:
    question: str
    answer: str
    sql_queries: list[dict] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    charts: list[dict] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    tool_errors: int = 0
    steps: int = 0
    latency_s: float = 0.0
    thread_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class Analyst:
    def __init__(self, settings: Settings | None = None, llm: BaseChatModel | None = None):
        self.settings = settings or get_settings()
        self.kb = KnowledgeBase(self.settings)
        self.retriever = build_retriever(self.kb)
        self._llm = llm
        self._graph = None

    @property
    def llm(self) -> BaseChatModel:
        if self._llm is None:
            from .llm import get_chat_model

            self._llm = get_chat_model(self.settings)
        return self._llm

    @property
    def graph(self):
        if self._graph is None:
            tools = make_tools(self.kb, self.retriever)
            self._graph = build_agent(self.llm, tools, self.kb, max_steps=self.settings.max_agent_steps)
        return self._graph

    # ---------------------------------------------------------------- data
    def load_demo(self, reset: bool = True, log=print) -> dict:
        from .demo.retail import write_demo_pack

        if reset:
            self.kb.reset()
        pack = write_demo_pack(self.settings.home / "demo" / "retail")
        stats = self.kb.ingest_paths([pack], log=log)
        self.retriever.refresh()
        return stats

    def ingest(self, paths: list[Path], log=print) -> dict:
        stats = self.kb.ingest_paths(paths, log=log)
        self.retriever.refresh()
        return stats

    # ---------------------------------------------------------------- ask
    def ask(self, question: str, thread_id: str | None = None) -> Answer:
        thread_id = thread_id or uuid.uuid4().hex
        config = {"configurable": {"thread_id": thread_id},
                  "recursion_limit": 4 * self.settings.max_agent_steps + 5}
        start = time.perf_counter()
        state = self.graph.invoke({"messages": [HumanMessage(question)], "steps": 0}, config)
        result = self._collect(question, state["messages"])
        result.latency_s = round(time.perf_counter() - start, 2)
        result.steps = state.get("steps", 0)
        result.thread_id = thread_id
        return result

    @staticmethod
    def _collect(question: str, messages: list) -> Answer:
        # Only look at the messages produced for this question (after the last human turn).
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        turn = messages[last_human + 1:]
        final = next((m for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), None)
        text = final.text if final is not None else "I could not produce an answer."
        out = Answer(question=question, answer=THINK.sub("", text).strip())
        seen_sources = set()
        for m in turn:
            if isinstance(m, AIMessage):
                out.tool_calls.extend(tc["name"] for tc in m.tool_calls)
            if not isinstance(m, ToolMessage):
                continue
            if m.status == "error":
                out.tool_errors += 1
                continue
            art = m.artifact or {}
            kind = art.get("type")
            if kind == "sql":
                out.sql_queries.append(art)
            elif kind == "chart":
                out.charts.append(art)
            elif kind == "docs":
                for s in art.get("sources", []):
                    if s["chunk_id"] not in seen_sources:
                        seen_sources.add(s["chunk_id"])
                        out.sources.append(s)
        return out
