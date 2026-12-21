"""Hybrid retrieval: BM25 keywords + vector similarity, fused with reciprocal rank
fusion (RRF), then reranked with a cross-encoder.

Why hybrid? Keyword search nails exact terms ("Reno", "Loomcraft", product codes);
embeddings catch paraphrases ("warehouse flooded" vs "DC outage"). RRF merges the two
ranked lists without having to calibrate their very different score scales.
"""
from __future__ import annotations

import re

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from .embeddings import get_reranker
from .knowledge import KnowledgeBase

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an and are as at be by for from has have in is it of on or the to was were what when where which who why how did does do with this that".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class HybridRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    kb: KnowledgeBase
    k: int = 4
    candidates: int = 12
    rrf_k: int = 60
    use_reranker: bool = True
    _chunks: list[Document] | None = None
    _bm25: BM25Okapi | None = None

    def _ensure_index(self) -> None:
        if self._chunks is None:
            self._chunks = self.kb.chunks()
            corpus = [tokenize(f"{d.metadata.get('title', '')} {d.page_content}") for d in self._chunks]
            self._bm25 = BM25Okapi(corpus) if corpus else None

    def refresh(self) -> None:
        self._chunks, self._bm25 = None, None

    def _keyword_ranking(self, query: str) -> list[str]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self._chunks[i].metadata["chunk_id"] for i in order[: self.candidates] if scores[i] > 0]

    def _vector_ranking(self, query: str) -> list[str]:
        if self.kb.settings.embedding_model == "fake":
            return []  # hash-based test vectors carry no meaning; don't let them add noise
        try:
            hits = self.kb.vectorstore.similarity_search(query, k=self.candidates)
        except Exception:  # noqa: BLE001 - empty store or missing collection
            return []
        return [h.metadata.get("chunk_id") for h in hits if h.metadata.get("chunk_id")]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        self._ensure_index()
        if not self._chunks:
            return []
        by_id = {d.metadata["chunk_id"]: d for d in self._chunks}

        fused: dict[str, float] = {}
        for ranking in (self._keyword_ranking(query), self._vector_ranking(query)):
            for rank, cid in enumerate(ranking):
                if cid in by_id:
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ranked = sorted(fused, key=lambda c: -fused[c])[: self.candidates]
        docs = [by_id[c].model_copy(update={"metadata": {**by_id[c].metadata, "rrf_score": round(fused[c], 5)}})
                for c in ranked]

        if self.use_reranker and len(docs) > 1:
            scores = get_reranker(self.kb.settings.reranker_model).scores(query, [d.page_content for d in docs])
            for d, s in zip(docs, scores):
                d.metadata["rerank_score"] = round(s, 4)
            docs.sort(key=lambda d: -d.metadata["rerank_score"])
        return docs[: self.k]


def build_retriever(kb: KnowledgeBase, k: int = 4) -> HybridRetriever:
    return HybridRetriever(kb=kb, k=k, use_reranker=kb.settings.use_reranker)
