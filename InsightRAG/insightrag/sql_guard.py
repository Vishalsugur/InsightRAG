"""Make sure the agent can only read data, never change it."""
from __future__ import annotations

import re

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|merge|attach|detach|"
    r"pragma|vacuum|copy|execute|reindex)\b",
    re.I,
)


class UnsafeSQLError(ValueError):
    pass


def _strip_comments_and_strings(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    # Remove quoted literals so words inside strings ('Delete me') don't trip the check.
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate_select(sql: str) -> str:
    """Return the cleaned query if it is a single read-only SELECT/WITH statement."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Empty query.")
    body = _strip_comments_and_strings(cleaned)
    if ";" in body:
        raise UnsafeSQLError("Only one statement is allowed.")
    first = body.strip().split(None, 1)[0].lower() if body.strip() else ""
    if first not in {"select", "with"}:
        raise UnsafeSQLError("Only SELECT (or WITH ... SELECT) queries are allowed.")
    bad = FORBIDDEN.search(body)
    if bad:
        raise UnsafeSQLError(f"Keyword '{bad.group(0)}' is not allowed in read-only queries.")
    return cleaned
