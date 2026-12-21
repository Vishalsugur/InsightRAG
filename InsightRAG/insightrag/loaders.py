"""Read tabular files into DataFrames and documents into LangChain Documents."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document

TABLE_SUFFIXES = {".csv", ".xlsx", ".xls"}
DOC_SUFFIXES = {".md", ".txt", ".pdf", ".docx"}
DATE_NAME = re.compile(r"(date|_at$|_on$|day$|month$|time)", re.I)


def table_name(stem: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower()
    if not name or name[0].isdigit():
        name = f"t_{name}"
    return name


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [table_name(str(c)) for c in df.columns]
    for col in df.columns:
        if (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])) and DATE_NAME.search(col):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.9:
                # Whole dates become DATE (Postgres) / ISO text (SQLite).
                if (parsed.dropna().dt.normalize() == parsed.dropna()).all():
                    df[col] = parsed.dt.date
                else:
                    df[col] = parsed
    return df


def read_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Return {table_name: DataFrame}. Excel files give one table per sheet."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return {table_name(path.stem): _clean_frame(pd.read_csv(path))}
    if suffix in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        if len(sheets) == 1:
            return {table_name(path.stem): _clean_frame(next(iter(sheets.values())))}
        return {table_name(f"{path.stem}_{s}"): _clean_frame(df) for s, df in sheets.items()}
    raise ValueError(f"Unsupported table file: {path.name}")


def read_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    elif suffix == ".docx":
        import docx

        lines = []
        for p in docx.Document(str(path)).paragraphs:
            style = (p.style.name if p.style is not None else "").lower()
            lines.append(f"## {p.text}" if style.startswith("heading") and p.text.strip() else p.text)
        text = "\n".join(lines)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), path.stem)
    return Document(page_content=text, metadata={"source": path.name, "title": title[:200]})


def discover(paths: list[Path]) -> tuple[list[Path], list[Path]]:
    """Split files (or folders, searched recursively) into table files and documents."""
    files: list[Path] = []
    for p in paths:
        files.extend(sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p])
    tables = [f for f in files if f.suffix.lower() in TABLE_SUFFIXES]
    docs = [f for f in files if f.suffix.lower() in DOC_SUFFIXES]
    return tables, docs
