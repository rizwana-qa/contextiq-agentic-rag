"""Paths, brand and runtime settings. Secrets are read here and nowhere else."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
WEB_DIR = ROOT / "web"

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-5.4-mini"
DEFAULT_LEAVE_DB = DATA_DIR / "contextiq_leave.db"
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ConfigError(ValueError):
    """Raised when a setting is unsafe or malformed."""


def load_brand(path: Path | None = None) -> dict:
    with open(path or DATA_DIR / "brand.json", encoding="utf-8") as handle:
        return json.load(handle)


def read_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines. No variable expansion, no code execution."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def validate_base_url(url: str) -> str:
    """Only send the API key to OpenRouter, or to a local test server."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.username or parts.password:
        raise ConfigError("LLM_BASE_URL must not contain credentials.")
    if host == "openrouter.ai" and parts.scheme == "https":
        return url.rstrip("/")
    if host in LOCAL_HOSTS and parts.scheme in ("http", "https"):
        return url.rstrip("/")
    raise ConfigError("LLM_BASE_URL must be https://openrouter.ai/... or a local address.")


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default="", repr=False)  # never printed
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    max_tokens: int = 350
    max_ai_calls: int = 50
    timeout_seconds: float = 30.0
    # The agent needs more room than a short wording reply: reasoning counts against this limit.
    agent_max_tokens: int = 1500
    leave_db: Path = DEFAULT_LEAVE_DB  # the records feature is off if this file does not exist

    @property
    def ai_available(self) -> bool:
        return bool(self.api_key) and self.max_ai_calls > 0


def _positive_int(value: str | None, default: int, ceiling: int) -> int:
    if value is None or value == "":
        return default
    try:
        number = int(value)
    except ValueError as exc:
        raise ConfigError(f"Expected a whole number, got {value!r}.") from exc
    if number < 0 or number > ceiling:
        raise ConfigError(f"Number must be between 0 and {ceiling}.")
    return number


def load_settings(environ: dict[str, str] | None = None, env_file: Path | None = None) -> Settings:
    """Environment variables win over the .env file."""
    merged = read_env_file(env_file if env_file is not None else ROOT / ".env")
    merged.update(os.environ if environ is None else environ)

    key = merged.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        fallback = merged.get("OPENAI_API_KEY", "").strip()
        # An OpenAI key must never be sent to OpenRouter, so only accept OpenRouter-style keys.
        if fallback.startswith("sk-or-"):
            key = fallback

    leave_db = Path(merged.get("LEAVE_DB_PATH") or DEFAULT_LEAVE_DB)

    return Settings(
        api_key=key,
        base_url=validate_base_url(merged.get("LLM_BASE_URL") or DEFAULT_BASE_URL),
        model=merged.get("LLM_MODEL") or DEFAULT_MODEL,
        max_tokens=_positive_int(merged.get("LLM_MAX_TOKENS"), 350, 1000) or 350,
        max_ai_calls=_positive_int(merged.get("MAX_AI_CALLS"), 50, 1000),
        agent_max_tokens=_positive_int(merged.get("AGENT_MAX_TOKENS"), 1500, 4000) or 1500,
        leave_db=leave_db if leave_db.is_absolute() else ROOT / leave_db,
    )
