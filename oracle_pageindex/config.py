"""Settings, read from the environment (and a ``.env`` file in the working directory)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv


class SettingsError(ValueError):
    pass


@dataclass(slots=True)
class Settings:
    oracle_user: str = "pageindex"
    oracle_password: str = "pageindex"  # pragma: allowlist secret
    oracle_dsn: str = "localhost:1521/FREEPDB1"
    ollama_url: str = "http://localhost:11434"
    muse_url: str = "http://127.0.0.1:8020/v1"
    model: str = "gemma4:12b"
    embed_model: str = "embeddinggemma"
    num_ctx: int = 16384
    workers: int = 4  # parallel LLM calls while indexing; match OLLAMA_NUM_PARALLEL

    @classmethod
    def from_env(cls) -> Settings:
        """Defaults overridden by ``ORACLE_USER``, ``OLLAMA_URL``, ``PAGEINDEX_MODEL``, ``PAGEINDEX_MUSE_URL`` and friends."""
        load_dotenv(find_dotenv(usecwd=True))
        settings = cls()
        for name in cls.__slots__:
            key = name.upper() if name.startswith(("oracle_", "ollama_")) else f"PAGEINDEX_{name.upper()}"
            if value := os.environ.get(key):
                kind = type(getattr(settings, name))
                try:
                    setattr(settings, name, kind(value))
                except ValueError:
                    raise SettingsError(f"{key} must be a whole number, not {value!r}") from None
        return settings
