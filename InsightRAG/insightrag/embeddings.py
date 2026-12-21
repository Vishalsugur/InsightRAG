"""Local embedding and reranking models via fastembed (ONNX, no PyTorch needed)."""
from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings


class FastEmbedEmbeddings(Embeddings):
    """LangChain Embeddings wrapper around fastembed's TextEmbedding."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed([text]))).tolist()


@lru_cache(maxsize=4)
def get_embeddings(model_name: str) -> Embeddings:
    # "fake" gives hash-based vectors: used by the offline test suite and CI.
    if model_name == "fake":
        return DeterministicFakeEmbedding(size=384)
    return FastEmbedEmbeddings(model_name)


class Reranker:
    """Cross-encoder reranker: scores (query, passage) pairs jointly, which is more
    accurate than comparing two separately computed embeddings."""

    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def scores(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, passages)]


@lru_cache(maxsize=2)
def get_reranker(model_name: str) -> Reranker:
    return Reranker(model_name)
