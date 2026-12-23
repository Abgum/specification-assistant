"""Settings: config.toml for behaviour, environment (or .env) for secrets and URLs."""

import os
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

SearchMode = Literal["hybrid", "vector", "keyword"]


class LLMSettings(BaseModel):
    answer_model: str
    judge_model: str
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    max_tokens: int


class EmbeddingSettings(BaseModel):
    provider: Literal["ollama", "fake"]
    model: str
    dimensions: int


class RetrievalSettings(BaseModel):
    mode: SearchMode
    candidates: int
    context_chunks: int
    rrf_k: int


class ChunkingSettings(BaseModel):
    max_chars: int


class Price(BaseModel):
    """USD per million tokens."""

    input: float
    output: float


class Settings(BaseSettings):
    """Environment variables win, e.g. ``EMBEDDING__PROVIDER=fake``."""

    model_config = SettingsConfigDict(
        env_file=".env", env_nested_delimiter="__", extra="ignore", env_ignore_empty=True
    )

    database_url: str = "postgresql://tender:tender@localhost:5544/tender"
    ollama_url: str = "http://localhost:11435"
    anthropic_api_key: SecretStr | None = None

    llm: LLMSettings
    embedding: EmbeddingSettings
    retrieval: RetrievalSettings
    chunking: ChunkingSettings
    prices: dict[str, Price]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml = TomlConfigSettingsSource(
            settings_cls, toml_file=os.environ.get("TENDER_CONFIG", "config.toml")
        )
        return init_settings, env_settings, dotenv_settings, toml


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from config.toml
