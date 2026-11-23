from pathlib import Path

import pytest

from ragbot.config import Settings
from ragbot.service import RAGService

KB = Path(__file__).resolve().parents[1] / "data" / "kb"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(provider="fake", index_dir=tmp_path / "index", _env_file=None)


@pytest.fixture
def service(settings) -> RAGService:
    svc = RAGService(settings)
    svc.ingest(KB)
    return svc
