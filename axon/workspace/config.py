"""Local user configuration for the workspace coding app."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel, Field

from axon.workspace.models import ExecutionMode, ProviderProfile

logger = logging.getLogger(__name__)

# Curated fallback model lists used when live API queries fail.
_FALLBACK_MODELS: dict[ProviderProfile, list[str]] = {
    ProviderProfile.OPENAI: [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4.1-mini",
        "gpt-4.1",
    ],
    ProviderProfile.ANTHROPIC: [
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-6",
        "claude-3-5-sonnet-latest",
        "claude-3-5-haiku-latest",
    ],
    ProviderProfile.GROQ: [
        "groq/llama-3.3-70b-versatile",
        "groq/llama-3.1-8b-instant",
        "groq/mixtral-8x7b-32768",
    ],
    ProviderProfile.OPENROUTER: [
        "openrouter/openai/gpt-4o-mini",
        "openrouter/anthropic/claude-3.5-sonnet",
    ],
}

# Approximate USD cost per 1K tokens (input, output). Used for /model hints.
_COST_PER_1K_USD: dict[tuple[ProviderProfile, str], tuple[float, float]] = {
    (ProviderProfile.ANTHROPIC, "claude-haiku-4-5"): (0.001, 0.005),
    (ProviderProfile.ANTHROPIC, "claude-sonnet-4-6"): (0.003, 0.015),
    (ProviderProfile.ANTHROPIC, "claude-3-5-sonnet"): (0.003, 0.015),
    (ProviderProfile.ANTHROPIC, "claude-3-5-haiku"): (0.0008, 0.004),
    (ProviderProfile.OPENAI, "gpt-4o-mini"): (0.00015, 0.0006),
    (ProviderProfile.OPENAI, "gpt-4o"): (0.0025, 0.01),
    (ProviderProfile.OPENAI, "gpt-4.1-mini"): (0.0004, 0.0016),
    (ProviderProfile.OPENAI, "gpt-4.1"): (0.002, 0.008),
    (ProviderProfile.GROQ, "llama-3.3-70b"): (0.00059, 0.00079),
    (ProviderProfile.GROQ, "llama-3.1-8b"): (0.00005, 0.00008),
    (ProviderProfile.OLLAMA, ""): (0.0, 0.0),
}


def estimate_cost_per_1k(provider: ProviderProfile, model: str) -> tuple[float, float] | None:
    """Look up best-matching (input, output) cost per 1K tokens, or None."""
    name = (model or "").lower()
    best: tuple[float, float] | None = None
    best_match_len = -1
    for (prov, prefix), cost in _COST_PER_1K_USD.items():
        if prov != provider:
            continue
        if not prefix:
            if best_match_len < 0:
                best = cost
                best_match_len = 0
            continue
        if prefix.lower() in name and len(prefix) > best_match_len:
            best = cost
            best_match_len = len(prefix)
    return best


def format_cost_hint(provider: ProviderProfile, model: str) -> str:
    if provider == ProviderProfile.OLLAMA:
        return "Local Ollama: no API cost."
    cost = estimate_cost_per_1k(provider, model)
    if cost is None:
        return "Cost: unknown for this model."
    in_cost, out_cost = cost
    return (
        f"Approx cost: ${in_cost:.4f} per 1K input tokens, "
        f"${out_cost:.4f} per 1K output tokens."
    )


class ProviderConfig(BaseModel):
    provider: ProviderProfile
    api_key: str = ""
    base_url: str = ""
    default_model: str = ""


class AppConfig(BaseModel):
    default_provider: ProviderProfile = ProviderProfile.OLLAMA
    default_model: str = ""
    default_mode: str = "ask"
    default_execution_mode: ExecutionMode = ExecutionMode.GIT_WORKTREE
    recent_workspaces: list[str] = Field(default_factory=list)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


class ConfigManager:
    """Load and store local user config without touching project files."""

    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path).resolve() if path else self.default_path()

    @staticmethod
    def default_path() -> Path:
        return app_data_dir() / "config.json"

    def load(self) -> AppConfig:
        if not self.path.exists():
            return AppConfig()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return AppConfig.model_validate(data)
        except Exception:
            return AppConfig()

    def save(self, config: AppConfig) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(config.model_dump(mode="json"), indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not save axon config to %s: %s", self.path, exc)

    def update_provider(self, provider_config: ProviderConfig) -> AppConfig:
        config = self.load()
        config.providers[provider_config.provider.value] = provider_config
        if provider_config.default_model:
            config.default_model = provider_config.default_model
        config.default_provider = provider_config.provider
        self.save(config)
        return config

    def record_workspace(self, workspace_path: str) -> AppConfig:
        config = self.load()
        workspaces = [workspace_path, *config.recent_workspaces]
        deduped: list[str] = []
        for item in workspaces:
            if item not in deduped:
                deduped.append(item)
        config.recent_workspaces = deduped[:10]
        self.save(config)
        return config

    def resolve_provider(
        self,
        provider: ProviderProfile,
        model: str,
    ) -> ProviderConfig:
        config = self.load()
        provider_config = config.providers.get(provider.value, ProviderConfig(provider=provider))
        env_key = _provider_env_key(provider)
        api_key = os.getenv(env_key, provider_config.api_key)
        base_url = provider_config.base_url
        default_model = model or provider_config.default_model or config.default_model
        if provider == ProviderProfile.OLLAMA:
            discovered = detect_ollama_models()
            normalized_default = _strip_ollama_prefix(default_model)
            if discovered:
                default_model = (
                    normalized_default
                    if normalized_default in discovered
                    else discovered[0]
                )
            else:
                default_model = normalized_default
        return ProviderConfig(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            default_model=default_model,
        )


def detect_ollama_models() -> list[str]:
    """Return locally installed Ollama model names, preferring chat/generation models."""
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
    except Exception:
        return []

    if proc.returncode != 0:
        return []

    candidates: list[str] = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("name "):
            continue
        model = stripped.split()[0]
        lowered = model.lower()
        if "embed" in lowered:
            continue
        if model not in candidates:
            candidates.append(model)

    if candidates:
        return candidates

    fallbacks: list[str] = []
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("name "):
            continue
        model = stripped.split()[0]
        if model not in fallbacks:
            fallbacks.append(model)
    return fallbacks


def _provider_env_key(provider: ProviderProfile) -> str:
    mapping = {
        ProviderProfile.OPENAI: "OPENAI_API_KEY",
        ProviderProfile.ANTHROPIC: "ANTHROPIC_API_KEY",
        ProviderProfile.GROQ: "GROQ_API_KEY",
        ProviderProfile.OPENROUTER: "OPENROUTER_API_KEY",
        ProviderProfile.OLLAMA: "OLLAMA_API_KEY",
    }
    return mapping[provider]


def _strip_ollama_prefix(model: str) -> str:
    normalized = (model or "").strip()
    if normalized.startswith("ollama/"):
        return normalized.split("/", 1)[1]
    return normalized


def fetch_provider_models(
    provider: ProviderProfile,
    *,
    api_key: str | None = None,
    timeout_seconds: float = 2.0,
    cache_ttl_seconds: int = 24 * 60 * 60,
) -> list[str]:
    """Return models for a provider, preferring live API but falling back.

    Tries: 24h on-disk cache → live HTTP query (best-effort, short timeout)
    → curated fallback list. Never raises; returns at least the fallback.
    Ollama is handled separately because it's local-only.
    """
    if provider == ProviderProfile.OLLAMA:
        return [f"ollama/{name}" for name in detect_ollama_models()]

    cache_path = app_data_dir() / "model-cache.json"
    cached = _load_model_cache(cache_path)
    cache_key = provider.value
    now = int(time.time())
    cached_entry = cached.get(cache_key) if isinstance(cached, dict) else None
    if (
        isinstance(cached_entry, dict)
        and isinstance(cached_entry.get("models"), list)
        and isinstance(cached_entry.get("ts"), int)
        and now - int(cached_entry["ts"]) < cache_ttl_seconds
    ):
        models = [str(item) for item in cached_entry["models"] if str(item).strip()]
        if models:
            return models

    api_key = api_key or os.environ.get(_provider_env_key(provider), "")
    live = _live_provider_models(provider, api_key, timeout_seconds)
    models = live or _FALLBACK_MODELS.get(provider, [])
    if live:
        _save_model_cache(cache_path, {**cached, cache_key: {"models": live, "ts": now}})
    return list(dict.fromkeys(models))


def _live_provider_models(
    provider: ProviderProfile,
    api_key: str,
    timeout_seconds: float,
) -> list[str]:
    """Best-effort live model lookup. Returns [] on any failure."""
    if not api_key:
        return []
    try:
        import urllib.request
        import urllib.error
    except Exception:
        return []

    endpoints = {
        ProviderProfile.OPENAI: ("https://api.openai.com/v1/models", {"Authorization": f"Bearer {api_key}"}),
        ProviderProfile.ANTHROPIC: (
            "https://api.anthropic.com/v1/models",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        ),
        ProviderProfile.GROQ: (
            "https://api.groq.com/openai/v1/models",
            {"Authorization": f"Bearer {api_key}"},
        ),
        ProviderProfile.OPENROUTER: (
            "https://openrouter.ai/api/v1/models",
            {"Authorization": f"Bearer {api_key}"},
        ),
    }
    if provider not in endpoints:
        return []
    url, headers = endpoints[provider]
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []

    raw = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        return []
    ids: list[str] = []
    for entry in raw:
        if isinstance(entry, dict):
            model_id = entry.get("id") or entry.get("name")
        else:
            model_id = entry
        if not isinstance(model_id, str) or not model_id:
            continue
        if provider == ProviderProfile.GROQ and not model_id.startswith("groq/"):
            model_id = f"groq/{model_id}"
        if provider == ProviderProfile.OPENROUTER and not model_id.startswith("openrouter/"):
            model_id = f"openrouter/{model_id}"
        ids.append(model_id)
    return ids


def _load_model_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_model_cache(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def app_data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.getenv("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "axon"
