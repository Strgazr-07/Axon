"""Interactive first-run setup for the workspace coding agent.

The wizard runs at most once per user (when no provider credentials are
present and stdin is a TTY). It detects a local Ollama install, prompts
for any API keys the user wants to provide, and persists everything via
ConfigManager. In non-TTY contexts (CI, piped input) the wizard returns
silently so automation never blocks.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from axon.workspace.config import (
    ConfigManager,
    ProviderConfig,
    _provider_env_key,
    detect_ollama_models,
)
from axon.workspace.models import ProviderProfile


@dataclass
class WizardResult:
    ran: bool
    configured_providers: list[ProviderProfile]
    default_provider: ProviderProfile | None = None
    default_model: str = ""


def needs_first_time_setup(manager: ConfigManager) -> bool:
    """Return True only if no creds are configured anywhere we look."""
    config = manager.load()
    for provider, provider_config in config.providers.items():
        if provider_config.api_key:
            return False
    for env_var in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        if os.environ.get(env_var):
            return False
    if detect_ollama_models():
        return False
    return True


def run_first_time_setup(
    manager: ConfigManager | None = None,
    *,
    input_func=input,
    print_func=print,
) -> WizardResult:
    """Run the interactive setup. Skips silently when stdin is not a TTY."""
    manager = manager or ConfigManager()

    if not sys.stdin.isatty():
        return WizardResult(ran=False, configured_providers=[])

    print_func("")
    print_func("axon first-run setup")
    print_func("--------------------------")
    print_func(
        "Configure at least one model provider. Press Enter to skip any prompt."
    )

    configured: list[ProviderProfile] = []

    # 1. Ollama (local)
    discovered = detect_ollama_models()
    if discovered:
        print_func(f"Detected local Ollama with {len(discovered)} model(s).")
        configured.append(ProviderProfile.OLLAMA)
        manager.update_provider(
            ProviderConfig(
                provider=ProviderProfile.OLLAMA,
                default_model=discovered[0],
            )
        )
    else:
        print_func("No local Ollama detected (skip with Enter to use API providers).")

    # 2. API providers
    api_providers = [
        (ProviderProfile.ANTHROPIC, "Anthropic"),
        (ProviderProfile.OPENAI, "OpenAI"),
        (ProviderProfile.GROQ, "Groq"),
        (ProviderProfile.OPENROUTER, "OpenRouter"),
    ]
    for provider, label in api_providers:
        env_key = _provider_env_key(provider)
        if os.environ.get(env_key):
            print_func(f"{label}: using {env_key} from environment.")
            configured.append(provider)
            continue
        try:
            entered = input_func(f"{label} API key (or Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            print_func("\nSetup interrupted.")
            break
        if entered:
            manager.update_provider(
                ProviderConfig(provider=provider, api_key=entered)
            )
            configured.append(provider)

    if not configured:
        print_func("No providers configured. You can re-run setup later via `axon config`.")
        return WizardResult(ran=True, configured_providers=[])

    config = manager.load()
    default_provider = configured[0]
    config.default_provider = default_provider
    manager.save(config)

    print_func("")
    print_func(f"Setup saved to {manager.path}.")
    print_func(f"Default provider: {default_provider.value}")
    print_func("")

    return WizardResult(
        ran=True,
        configured_providers=configured,
        default_provider=default_provider,
        default_model=config.default_model,
    )
