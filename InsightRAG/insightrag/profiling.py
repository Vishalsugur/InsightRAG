"""Automatic data dictionary: profile every column so the agent knows the data
without the user writing a schema description."""
from __future__ import annotations

import pandas as pd

MAX_TOP_VALUES = 8


def profile_frame(name: str, df: pd.DataFrame) -> dict:
    cols = []
    for col in df.columns:
        s = df[col]
        info: dict = {
            "name": col,
            "dtype": _kind(s),
            "nulls": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
        }
        non_null = s.dropna()
        if info["dtype"] in {"integer", "float"} and len(non_null):
            info.update(min=_py(non_null.min()), max=_py(non_null.max()), mean=round(float(non_null.mean()), 3))
        elif info["dtype"] == "date" and len(non_null):
            info.update(min=str(non_null.min()), max=str(non_null.max()))
        elif len(non_null):
            top = non_null.astype(str).value_counts().head(MAX_TOP_VALUES)
            info["top_values"] = list(top.index)
        cols.append(info)
    return {"table": name, "rows": int(len(df)), "columns": cols}


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    sample = s.dropna().head(50)
    if len(sample) and all(hasattr(v, "isoformat") for v in sample):
        return "date"
    return "text"


def _py(v):
    return v.item() if hasattr(v, "item") else v


def describe_profile(p: dict) -> str:
    """Full, human-readable description of one table (used by the describe_table tool)."""
    lines = [f"Table `{p['table']}` ({p['rows']:,} rows)", ""]
    for c in p["columns"]:
        extra = []
        if "min" in c:
            extra.append(f"range {c['min']} to {c['max']}")
        if "mean" in c:
            extra.append(f"mean {c['mean']}")
        if "top_values" in c:
            vals = ", ".join(repr(v) for v in c["top_values"])
            more = "" if c["unique"] <= len(c["top_values"]) else f" ... ({c['unique']} distinct)"
            extra.append(f"values: {vals}{more}")
        if c["nulls"]:
            extra.append(f"{c['nulls']} nulls")
        lines.append(f"- {c['name']} ({c['dtype']}): " + "; ".join(extra))
    return "\n".join(lines)


def compact_schema(profiles: list[dict]) -> str:
    """One line per table, for the agent's system prompt."""
    lines = []
    for p in profiles:
        cols = ", ".join(f"{c['name']}:{c['dtype']}" for c in p["columns"])
        lines.append(f"- {p['table']} ({p['rows']:,} rows): {cols}")
    return "\n".join(lines)


def data_dictionary_markdown(profiles: list[dict]) -> str:
    parts = ["# Data Dictionary (auto-generated)", ""]
    for p in profiles:
        parts.append("## " + p["table"])
        parts.append(describe_profile(p))
        parts.append("")
    return "\n".join(parts)
