"""The LangGraph agent: a reason -> act -> observe loop with a step budget.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END

The agent node calls the LLM with the tools bound. If the LLM asks for tools, the
tools node runs them (errors are returned to the LLM so it can fix its SQL and try
again). When the step budget runs out, the agent must answer with what it has.
"""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .knowledge import KnowledgeBase
from .profiling import compact_schema

SYSTEM_PROMPT = """You are InsightRAG, a careful data analyst. You answer business questions
using two kinds of evidence:
1. NUMBERS from the SQL database (tool: run_sql). Never guess or estimate a number.
2. CONTEXT from business documents (tool: search_docs): reasons, events, decisions, definitions.

Database dialect: {dialect}. Tables:
{schema}

How to work:
- Plan briefly, then call tools. Use describe_table if you need column details or values.
- For "why" questions, get the numbers with run_sql AND look for the cause with search_docs.
  Only state a cause if a document supports it; otherwise say the documents don't explain it.
- Write efficient SQL: aggregate with GROUP BY, filter dates with ranges.{date_hint}
- If a query fails, read the error, fix the SQL and retry.
- Call make_chart when the user asks for a chart, or when a trend or comparison would be
  much clearer as one.

Final answer format (markdown):
- Start with a direct 1-2 sentence answer.
- Then the key numbers (rounded sensibly, with units like $ or %).
- Then the explanation, citing documents as [file_name.md].
- Keep it concise. Do not describe the tools you used or show raw SQL."""

DATE_HINTS = {
    "sqlite": " Dates are ISO text ('YYYY-MM-DD'): use strftime('%Y-%m', col) for months.",
    "postgresql": " Use date_trunc('month', col) or EXTRACT(...) for date parts.",
}

FINAL_NUDGE = ("You have used your tool budget. Answer the user now with the evidence you already have, "
               "and say clearly if something could not be verified.")


class AgentState(MessagesState):
    steps: int


def system_prompt(kb: KnowledgeBase) -> str:
    profiles = kb.profiles()
    schema = compact_schema(profiles) if profiles else "(no tables loaded)"
    return SYSTEM_PROMPT.format(dialect=kb.dialect, schema=schema, date_hint=DATE_HINTS.get(kb.dialect, ""))


def build_agent(llm: BaseChatModel, tools: list[BaseTool], kb: KnowledgeBase, max_steps: int = 8,
                checkpointer=None):
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: AgentState) -> dict:
        steps = state.get("steps", 0)
        messages = [SystemMessage(system_prompt(kb)), *state["messages"]]
        if steps >= max_steps:
            response = llm.invoke([*messages, SystemMessage(FINAL_NUDGE)])
        else:
            response = llm_with_tools.invoke(messages)
        return {"messages": [response], "steps": steps + 1}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
