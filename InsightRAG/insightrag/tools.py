"""Tools the agent can call. Each returns (text for the LLM, artifact for the UI)."""
from __future__ import annotations

import json
from typing import Literal

import pandas as pd
import plotly.express as px
from langchain_core.tools import BaseTool, tool

from .knowledge import KnowledgeBase
from .profiling import describe_profile
from .retrieval import HybridRetriever

MAX_ROWS_FOR_LLM = 40


def _to_markdown(df: pd.DataFrame, max_rows: int = MAX_ROWS_FOR_LLM) -> str:
    if df.empty:
        return "(no rows)"
    shown = df.head(max_rows)
    header = "| " + " | ".join(map(str, shown.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in shown.columns) + " |"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    text = "\n".join([header, sep, *body])
    if len(df) > max_rows:
        text += f"\n... {len(df) - max_rows} more rows not shown. Aggregate further if you need them."
    return text


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}" if abs(v) >= 1 else f"{v:.4f}"
    return str(v)


def make_tools(kb: KnowledgeBase, retriever: HybridRetriever) -> list[BaseTool]:
    @tool(response_format="content_and_artifact")
    def list_tables() -> tuple[str, dict]:
        """List the available database tables with their row counts and columns."""
        profiles = kb.profiles()
        if not profiles:
            return "No tables loaded yet.", {"type": "tables", "tables": []}
        lines = [f"- {p['table']} ({p['rows']:,} rows): " + ", ".join(c["name"] for c in p["columns"])
                 for p in profiles]
        return "\n".join(lines), {"type": "tables", "tables": [p["table"] for p in profiles]}

    @tool(response_format="content_and_artifact")
    def describe_table(table: str) -> tuple[str, dict]:
        """Show a table's columns with types, value ranges and example values.
        Use this before writing SQL against a table you have not inspected yet."""
        for p in kb.profiles():
            if p["table"] == table.strip().strip('"').lower():
                return describe_profile(p), {"type": "describe", "table": p["table"]}
        return f"Unknown table '{table}'. Available: {', '.join(kb.table_names())}", {"type": "describe"}

    @tool(response_format="content_and_artifact")
    def run_sql(query: str) -> tuple[str, dict]:
        """Run ONE read-only SQL SELECT query and get the result rows.
        Use it for every number you report. Aggregate in SQL (SUM, COUNT, GROUP BY)
        rather than fetching raw rows."""
        df = kb.run_select(query)
        note = " (truncated)" if df.attrs.get("truncated") else ""
        content = f"{len(df)} row(s){note}:\n{_to_markdown(df)}"
        artifact = {
            "type": "sql",
            "sql": query.strip(),
            "columns": list(map(str, df.columns)),
            # JSON round-trip turns dates/decimals into plain values the UI and API can serialize
            "rows": json.loads(df.head(50).to_json(orient="values", date_format="iso", default_handler=str)),
            "row_count": len(df),
        }
        return content, artifact

    @tool(response_format="content_and_artifact")
    def search_docs(query: str) -> tuple[str, dict]:
        """Search business documents (reports, meeting notes, incident reports, the data
        dictionary) for context and explanations: WHY something happened, definitions,
        events, decisions. Write a specific query, e.g. 'West region August outage'."""
        docs = retriever.invoke(query)
        if not docs:
            return "No matching documents.", {"type": "docs", "query": query, "sources": []}
        parts, sources = [], []
        for d in docs:
            src = d.metadata["source"]
            parts.append(f"[{src}] {d.metadata.get('title', '')}\n{d.page_content}")
            sources.append({
                "source": src,
                "title": d.metadata.get("title", ""),
                "chunk_id": d.metadata.get("chunk_id"),
                "snippet": d.page_content[:400],
                "score": d.metadata.get("rerank_score", d.metadata.get("rrf_score")),
            })
        return "\n\n---\n\n".join(parts), {"type": "docs", "query": query, "sources": sources}

    @tool(response_format="content_and_artifact")
    def make_chart(
        query: str,
        chart_type: Literal["bar", "line", "pie", "scatter"],
        x: str,
        y: str,
        title: str,
        color: str | None = None,
    ) -> tuple[str, dict]:
        """Draw a chart for the user from a read-only SQL query.
        x and y must be column names returned by the query; color is an optional
        column to split series by. Use line for trends over time, bar for comparisons."""
        df = kb.run_select(query, limit=500)
        missing = [c for c in (x, y, color) if c and c not in df.columns]
        if missing:
            raise ValueError(f"Columns {missing} not in query result; got {list(df.columns)}")
        if chart_type == "pie":
            fig = px.pie(df, names=x, values=y, title=title)
        else:
            fig = getattr(px, chart_type)(df, x=x, y=y, color=color, title=title)
        return (
            f"Chart '{title}' created with {len(df)} data points. It is shown to the user.",
            {"type": "chart", "title": title, "sql": query.strip(), "figure": fig.to_json()},
        )

    return [list_tables, describe_table, run_sql, search_docs, make_chart]
