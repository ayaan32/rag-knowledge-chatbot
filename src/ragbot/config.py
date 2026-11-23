"""Typed configuration loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAGBOT_", extra="ignore")

    provider: Literal["openai", "azure", "fake"] = "openai"
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 64

    # Provider credentials (read without the RAGBOT_ prefix, matching the official SDK conventions)
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    azure_endpoint: str | None = Field(default=None, validation_alias="AZURE_OPENAI_ENDPOINT")
    azure_api_key: str | None = Field(default=None, validation_alias="AZURE_OPENAI_API_KEY")
    azure_api_version: str = Field(default="2024-06-01", validation_alias="AZURE_OPENAI_API_VERSION")

    chunk_strategy: Literal["fixed", "recursive", "markdown"] = "markdown"
    chunk_size: int = 350  # tokens
    chunk_overlap: int = 50  # tokens

    retriever: Literal["vector", "bm25", "hybrid"] = "hybrid"
    top_k: int = 5
    min_vector_score: float = 0.2  # cosine floor; below this a chunk is treated as irrelevant
    max_rewrites: int = 1

    index_dir: Path = Path(".index")


@lru_cache
def get_settings() -> Settings:
    return Settings()
