from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Hybrid RAG"
    data_dir: Path = Path("./data")
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "company_docs"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_enabled: bool = True
    chunk_size: int = Field(default=1400, ge=300, le=6000)
    chunk_overlap: int = Field(default=220, ge=0, le=1000)
    default_top_k: int = Field(default=5, ge=1, le=10)
    upload_max_mb: int = Field(default=20, ge=1, le=100)

    llm_provider: Literal["none", "openai", "anthropic", "ollama"] = "none"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-6.2-sol"
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_model: str = "claude-sonnet-5"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.1"
    llm_timeout_seconds: float = Field(default=75, ge=5, le=300)

    demo_enabled: bool = True
    rag_api_key: str | None = None

    @model_validator(mode="after")
    def validate_chunk_sizes(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
