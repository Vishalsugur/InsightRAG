import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from insightrag.config import Settings  # noqa: E402
from insightrag.service import Analyst  # noqa: E402


def make_settings(tmp: Path) -> Settings: 
    # Offline settings: SQLite, hash-based fake embeddings, no reranker download.
    return Settings(
        database_url=f"sqlite:///{tmp / 'test.db'}",
        home=tmp,
        embedding_model="fake",
        reranker_model="none",
        llm_provider="fake",
        llm_model="fake",
    )


@pytest.fixture(scope="session")
def loaded_home(tmp_path_factory) -> Path:
    tmp = tmp_path_factory.mktemp("insightrag")
    Analyst(make_settings(tmp)).load_demo(log=lambda *_: None)
    return tmp


@pytest.fixture()
def analyst_factory(loaded_home):
    def factory(llm=None) -> Analyst:
        return Analyst(make_settings(loaded_home), llm=llm)

    return factory
