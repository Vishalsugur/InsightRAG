"""The knowledge base: SQL tables + document chunks + vector index, in one database.

- Tables live in a normal SQL database (SQLite file by default, or Postgres).
- Document chunks are stored in the `_doc_chunks` table (used for BM25 keyword search).
- Embeddings live in pgvector (Postgres) or a local JSON vector store (SQLite mode).
- Table profiles (the auto data dictionary) live in `_table_profiles`.
Tables whose names start with "_" or "langchain_" are internal and hidden from the agent.
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import pandas as pd
import sqlalchemy as sa
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from .config import Settings, get_settings
from .embeddings import get_embeddings
from .loaders import discover, read_document, read_tables
from .profiling import data_dictionary_markdown, profile_frame
from .sql_guard import validate_select

COLLECTION = "insightrag_docs"
DICTIONARY_SOURCE = "data_dictionary.md"


def _is_internal(name: str) -> bool:
    return name.startswith("_") or name.startswith("langchain_")


class KnowledgeBase:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.engine = sa.create_engine(self.settings.database_url, pool_pre_ping=True)
        self._vectorstore: VectorStore | None = None

    # ------------------------------------------------------------------ setup
    @property
    def dialect(self) -> str:
        return self.engine.dialect.name  # "sqlite" or "postgresql"

    @cached_property
    def embeddings(self):
        return get_embeddings(self.settings.embedding_model)

    @property
    def _vector_path(self) -> Path:
        return self.settings.home / "vectors.json"

    @property
    def vectorstore(self) -> VectorStore:
        if self._vectorstore is None:
            if self.settings.is_postgres:
                from langchain_postgres import PGVector

                self._vectorstore = PGVector(
                    embeddings=self.embeddings,
                    connection=self.engine,
                    collection_name=COLLECTION,
                    use_jsonb=True,
                )
            elif self._vector_path.exists():
                self._vectorstore = InMemoryVectorStore.load(str(self._vector_path), self.embeddings)
            else:
                self._vectorstore = InMemoryVectorStore(self.embeddings)
        return self._vectorstore

    def _save_vectors(self) -> None:
        if isinstance(self._vectorstore, InMemoryVectorStore):
            self._vectorstore.dump(str(self._vector_path))

    # ------------------------------------------------------------------ ingest
    def reset(self) -> None:
        """Drop every user table, document chunk and vector."""
        insp = sa.inspect(self.engine)
        with self.engine.begin() as conn:
            for name in insp.get_table_names():
                if not name.startswith("langchain_"):
                    conn.execute(sa.text(f'DROP TABLE IF EXISTS "{name}"'))
        if self.settings.is_postgres:
            self.vectorstore.delete_collection()  # type: ignore[attr-defined]
            self._vectorstore = None
        else:
            self._vector_path.unlink(missing_ok=True)
            self._vectorstore = None

    def add_table(self, name: str, df: pd.DataFrame) -> dict:
        if self.settings.is_postgres:
            # Multi-row INSERTs are much faster over the network (stay under 65k bind params).
            rows_per_insert = max(1, 60000 // max(1, len(df.columns)))
            df.to_sql(name, self.engine, if_exists="replace", index=False,
                      chunksize=min(rows_per_insert, 5000), method="multi")
        else:
            df.to_sql(name, self.engine, if_exists="replace", index=False, chunksize=20000)
        profile = profile_frame(name, df)
        self._save_profile(profile)
        return profile

    def _save_profile(self, profile: dict) -> None:
        with self.engine.begin() as conn:
            conn.execute(sa.text("CREATE TABLE IF NOT EXISTS _table_profiles (tbl TEXT PRIMARY KEY, profile TEXT)"))
            conn.execute(sa.text("DELETE FROM _table_profiles WHERE tbl = :t"), {"t": profile["table"]})
            conn.execute(
                sa.text("INSERT INTO _table_profiles (tbl, profile) VALUES (:t, :p)"),
                {"t": profile["table"], "p": json.dumps(profile, default=str)},
            )

    def add_documents(self, docs: list[Document]) -> int:
        splitter = RecursiveCharacterTextSplitter.from_language(
            Language.MARKDOWN, chunk_size=900, chunk_overlap=120
        )
        chunks = splitter.split_documents(docs)
        sources = sorted({c.metadata["source"] for c in chunks})
        self._delete_sources(sources)
        rows, ids = [], []
        for i, c in enumerate(chunks):
            same_source_index = sum(1 for x in chunks[:i] if x.metadata["source"] == c.metadata["source"])
            cid = f"{c.metadata['source']}::{same_source_index}"
            c.metadata["chunk_id"] = cid
            ids.append(cid)
            rows.append({"id": cid, "source": c.metadata["source"], "title": c.metadata.get("title", ""),
                         "text": c.page_content})
        with self.engine.begin() as conn:
            conn.execute(sa.text(
                "CREATE TABLE IF NOT EXISTS _doc_chunks (id TEXT PRIMARY KEY, source TEXT, title TEXT, text TEXT)"
            ))
            if rows:
                conn.execute(sa.text(
                    "INSERT INTO _doc_chunks (id, source, title, text) VALUES (:id, :source, :title, :text)"
                ), rows)
        if chunks:
            self.vectorstore.add_documents(chunks, ids=ids)
            self._save_vectors()
        return len(chunks)

    def _delete_sources(self, sources: list[str]) -> None:
        if not sources or "_doc_chunks" not in sa.inspect(self.engine).get_table_names():
            return
        with self.engine.begin() as conn:
            old = [r[0] for r in conn.execute(
                sa.text("SELECT id FROM _doc_chunks WHERE source IN :s").bindparams(sa.bindparam("s", expanding=True)),
                {"s": sources},
            )]
            conn.execute(
                sa.text("DELETE FROM _doc_chunks WHERE source IN :s").bindparams(sa.bindparam("s", expanding=True)),
                {"s": sources},
            )
        if old:
            try:
                self.vectorstore.delete(ids=old)
            except Exception:  # noqa: BLE001 - stale vectors are harmless; they're filtered on lookup
                pass

    def refresh_data_dictionary(self) -> None:
        """Index the auto-generated data dictionary so search_docs can find column meanings."""
        profiles = self.profiles()
        if profiles:
            doc = Document(page_content=data_dictionary_markdown(profiles),
                           metadata={"source": DICTIONARY_SOURCE, "title": "Data Dictionary (auto-generated)"})
            self.add_documents([doc])

    def ingest_paths(self, paths: list[Path], log=print) -> dict:
        table_files, doc_files = discover(paths)
        tables = 0
        for f in table_files:
            for name, df in read_tables(f).items():
                self.add_table(name, df)
                log(f"  table  {name:<20} {len(df):>8,} rows  <- {f.name}")
                tables += 1
        docs = [read_document(f) for f in doc_files]
        n_chunks = self.add_documents(docs) if docs else 0
        for f in doc_files:
            log(f"  doc    {f.name}")
        self.refresh_data_dictionary()
        return {"tables": tables, "documents": len(docs), "chunks": n_chunks}

    # ------------------------------------------------------------------ read
    def table_names(self) -> list[str]:
        return sorted(n for n in sa.inspect(self.engine).get_table_names() if not _is_internal(n))

    def profiles(self) -> list[dict]:
        if "_table_profiles" not in sa.inspect(self.engine).get_table_names():
            return []
        names = set(self.table_names())
        with self.engine.connect() as conn:
            rows = conn.execute(sa.text("SELECT profile FROM _table_profiles ORDER BY tbl")).fetchall()
        return [p for p in (json.loads(r[0]) for r in rows) if p["table"] in names]

    def chunks(self) -> list[Document]:
        if "_doc_chunks" not in sa.inspect(self.engine).get_table_names():
            return []
        with self.engine.connect() as conn:
            rows = conn.execute(sa.text("SELECT id, source, title, text FROM _doc_chunks ORDER BY id")).fetchall()
        return [Document(page_content=r[3], metadata={"chunk_id": r[0], "source": r[1], "title": r[2]}) for r in rows]

    def run_select(self, sql: str, limit: int | None = None) -> pd.DataFrame:
        """Run a validated read-only query. Rows beyond `limit` are cut off."""
        query = validate_select(sql)
        limit = limit or self.settings.sql_row_limit
        with self.engine.connect() as conn:
            if self.dialect == "postgresql":
                conn.execute(sa.text("SET TRANSACTION READ ONLY"))
                conn.execute(sa.text("SET LOCAL statement_timeout = '15s'"))
            elif self.dialect == "sqlite":
                conn.exec_driver_sql("PRAGMA query_only = ON")
            try:
                result = conn.execute(sa.text(query))
                cols = list(result.keys())
                rows = result.fetchmany(limit + 1)
            finally:
                if self.dialect == "sqlite":
                    conn.exec_driver_sql("PRAGMA query_only = OFF")
                conn.rollback()
        df = pd.DataFrame(rows, columns=cols)
        df.attrs["truncated"] = len(df) > limit
        return df.head(limit)
