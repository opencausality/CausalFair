"""Application configuration via Pydantic settings.

Reads from environment variables (prefixed ``CAUSALFAIR_``) and ``.env`` files.
All settings have sensible defaults so the tool works out of the box.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("causalfair")


class CausalFairSettings(BaseSettings):
    """Central configuration for CausalFair.

    Values are loaded in this priority order:
    1. Explicit constructor arguments
    2. Environment variables (prefixed ``CAUSALFAIR_``)
    3. ``.env`` file in the working directory
    4. Built-in defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="CAUSALFAIR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Statistical settings ──────────────────────────────────────────────

    significance_level: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="p-value threshold for declaring a path effect statistically significant.",
    )

    effect_threshold: float = Field(
        default=0.05,
        ge=0.0,
        description=(
            "Minimum absolute standardised effect size to report a violation. "
            "Paths with |effect| < this value are noted but not flagged."
        ),
    )

    # ── Discovery settings ────────────────────────────────────────────────

    auto_discover: bool = Field(
        default=False,
        description=(
            "Automatically discover the causal DAG from data when no explicit "
            "DAG is provided. Uses correlation-based structure learning."
        ),
    )

    # ── Logging ──────────────────────────────────────────────────────────

    log_level: str = Field(
        default="INFO",
        description="Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL.",
    )

    # ── API server ───────────────────────────────────────────────────────

    api_host: str = Field(default="127.0.0.1", description="API listen address.")
    api_port: int = Field(default=8000, description="API listen port.", ge=1, le=65535)

    # ── Validators ────────────────────────────────────────────────────────

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, v: str) -> str:
        v = v.upper()
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v not in valid:
            raise ValueError(f"Invalid log level '{v}'. Must be one of: {', '.join(sorted(valid))}")
        return v


# ── Singleton accessor ────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_settings() -> CausalFairSettings:
    """Return the cached application settings singleton."""
    return CausalFairSettings()


def configure_logging(settings: CausalFairSettings | None = None) -> None:
    """Set up Python logging based on application settings."""
    settings = settings or get_settings()
    level = getattr(logging, settings.log_level, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(name)-16s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quieten noisy third-party loggers
    for noisy in ("httpx", "httpcore", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logger.debug("CausalFair logging configured at %s level", settings.log_level)
