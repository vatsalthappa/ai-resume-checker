"""Application configuration.

Loads environment variables from `.env` (via python-dotenv) and exposes
a single `Settings` object plus centralised logging setup.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from utils.constants import EMBEDDING_MODEL_NAME, GROQ_MODEL, OUTPUT_DIR

# Load .env from the project root regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from the environment."""

    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", GROQ_MODEL)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL_NAME)
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )
    output_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("OUTPUT_DIR", OUTPUT_DIR)
    )

    @property
    def has_groq_key(self) -> bool:
        """True when a Groq API key is configured."""
        return bool(self.groq_api_key.strip())


def setup_logging(level: str | None = None) -> None:
    """Configure root logging once for the whole app."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, (level or settings.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        force=False,
    )
    # Quieten noisy third-party loggers.
    for noisy in ("sentence_transformers", "urllib3", "httpx", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
