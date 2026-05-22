"""Tiered model router — cost-optimal model selection per operation.

Axon automatically routes different agent operations to the most cost-effective
model tier. Research and file retrieval use a cheap/fast model. Planning and
editing use the user's chosen model. Adversarial critique uses the most capable
available model — because catching bugs is worth the extra tokens.

This is different from other tools that use one model for everything. The
result: you spend almost nothing on mechanical operations and concentrate
model capacity where it matters.

Model budget levels:
    economy     — cheapest available model for every operation
    balanced    — economy for research, standard for editing, performance for critique
    performance — best available model for every operation
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from axon.llm.client import LLMClient, CompletionResult
from axon.workspace.models import ModelBudget, ProviderProfile


class OperationTier(str, Enum):
    RESEARCH = "research"       # retrieval, context scanning → cheapest
    STANDARD = "standard"       # planning, editing → user's chosen model
    CRITIQUE = "critique"       # adversarial review → most capable


_ECONOMY_MODELS: dict[ProviderProfile, str] = {
    ProviderProfile.ANTHROPIC: "claude-haiku-4-5-20251001",
    ProviderProfile.OPENAI: "gpt-4o-mini",
    ProviderProfile.OLLAMA: "",  # falls back to user default
    ProviderProfile.GROQ: "llama-3.1-8b-instant",
    ProviderProfile.OPENROUTER: "anthropic/claude-haiku-4-5",
}

_PERFORMANCE_MODELS: dict[ProviderProfile, str] = {
    ProviderProfile.ANTHROPIC: "claude-opus-4-7",
    ProviderProfile.OPENAI: "gpt-4o",
    ProviderProfile.OLLAMA: "",  # falls back to user default
    ProviderProfile.GROQ: "llama-3.3-70b-versatile",
    ProviderProfile.OPENROUTER: "anthropic/claude-opus-4-7",
}


@dataclass
class TierStats:
    research_calls: int = 0
    standard_calls: int = 0
    critique_calls: int = 0
    research_tokens: int = 0
    standard_tokens: int = 0
    critique_tokens: int = 0

    def record(self, tier: OperationTier, tokens: int) -> None:
        if tier == OperationTier.RESEARCH:
            self.research_calls += 1
            self.research_tokens += tokens
        elif tier == OperationTier.STANDARD:
            self.standard_calls += 1
            self.standard_tokens += tokens
        else:
            self.critique_calls += 1
            self.critique_tokens += tokens

    def summary(self) -> str:
        total = self.research_tokens + self.standard_tokens + self.critique_tokens
        if total == 0:
            return "No tiered calls yet."
        return (
            f"Tier usage — "
            f"research: {self.research_tokens:,} tok ({self.research_calls} calls) | "
            f"standard: {self.standard_tokens:,} tok ({self.standard_calls} calls) | "
            f"critique: {self.critique_tokens:,} tok ({self.critique_calls} calls)"
        )


LLMClientFactory = Callable[[str], LLMClient]


class TieredRouter:
    """Routes operations to the appropriate model tier.

    Usage:
        router = TieredRouter(budget, provider, standard_client, factory)
        critic_client = router.get(OperationTier.CRITIQUE)
        result = await critic_client.complete(...)
    """

    def __init__(
        self,
        budget: ModelBudget,
        provider: ProviderProfile,
        standard_client: LLMClient,
        client_factory: LLMClientFactory | None = None,
    ) -> None:
        self.budget = budget
        self.provider = provider
        self._standard = standard_client
        self._factory = client_factory
        self._cache: dict[OperationTier, LLMClient] = {}
        self.stats = TierStats()

    def get(self, tier: OperationTier) -> LLMClient:
        """Return the appropriate LLM client for this operation tier."""
        if self.budget == ModelBudget.ECONOMY:
            effective = OperationTier.RESEARCH
        elif self.budget == ModelBudget.PERFORMANCE:
            effective = OperationTier.CRITIQUE
        else:
            effective = tier  # balanced: use the requested tier

        if effective == OperationTier.STANDARD or self._factory is None:
            return self._standard

        if effective not in self._cache:
            self._cache[effective] = self._build_client(effective)
        return self._cache[effective]

    def record(self, tier: OperationTier, tokens: int) -> None:
        self.stats.record(tier, tokens)

    def _build_client(self, tier: OperationTier) -> LLMClient:
        assert self._factory is not None
        if tier == OperationTier.RESEARCH:
            model = _ECONOMY_MODELS.get(self.provider, "")
        else:
            model = _PERFORMANCE_MODELS.get(self.provider, "")
        if not model:
            return self._standard
        return self._factory(model)


class TrackedClient:
    """Wraps an LLMClient and records stats on the TieredRouter."""

    def __init__(self, client: LLMClient, router: TieredRouter, tier: OperationTier) -> None:
        self._client = client
        self._router = router
        self._tier = tier

    async def complete(self, prompt: str, system_prompt: str = "", **kwargs: object) -> CompletionResult:
        result = await self._client.complete(prompt=prompt, system_prompt=system_prompt, **kwargs)
        self._router.record(self._tier, result.total_tokens)
        return result

    def __getattr__(self, name: str) -> object:
        return getattr(self._client, name)
