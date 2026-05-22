"""
Model Client — single-model architecture (v0.5).

v0.5 removes multi-model routing entirely. One model handles all roles.
Differentiation happens via prompt routing, not model routing.

Usage:
    client = ModelClient(model="groq/llama-3.3-70b-versatile")
    result = await client.call(system="You are a coder.", prompt="Write hello world.")
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from axon.llm.client import CompletionResult, LLMClient


@dataclass
class ModelClient:
    """
    Single-model client for all axon operations.

    v0.5 architecture: one model, all roles, different prompts.
    The model is a single injected dependency — swap it without
    touching any other code.
    """

    model: str = "groq/llama-3.3-70b-versatile"
    api_key: str | None = None
    base_url: str | None = None

    def __post_init__(self) -> None:
        self._client = LLMClient(
            default_model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
        )

    async def call(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        response_format: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """
        Call the single model with a role-specific prompt.

        Args:
            prompt: The user message / main prompt
            system: System-level instructions (role prompt)
            temperature: Sampling temperature
            max_tokens: Max output tokens
            response_format: Optional structured output format

        Returns:
            CompletionResult with content, tokens, cost
        """
        return await self._client.complete(
            prompt=prompt,
            system_prompt=system or None,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )

    @property
    def client(self) -> LLMClient:
        """Access the underlying LLMClient directly when needed."""
        return self._client

    @property
    def total_cost_usd(self) -> float:
        """Total cost across all calls."""
        return self._client.total_cost_usd

    @property
    def total_tokens_used(self) -> int:
        """Total tokens across all calls."""
        return self._client.total_tokens_used

    @classmethod
    def from_name(cls, model_name: str) -> "ModelClient":
        """Create a ModelClient from a model name string."""
        return cls(model=model_name)


# ── Backward-compatibility shim ────────────────────────────────────────────
# These are kept so existing imports don't break during migration.
# They wrap ModelClient to provide the old ModelRouter interface.

class ModelTier:
    """Deprecated. v0.5 uses a single model for all operations."""
    MASTER = "master"
    WORKER = "worker"
    VERIFIER = "verifier"
    NONE = "none"


class OperationType:
    """Deprecated. v0.5 uses prompt routing, not operation routing."""
    TASK_DECOMPOSITION = "task_decomposition"
    BRIEF_WRITING = "brief_writing"
    CRYSTAL_GENERATION = "crystal_generation"
    AGENT_EXECUTION = "agent_execution"
    RISK_CLASSIFICATION = "risk_classification"
    COT_ENFORCEMENT = "cot_enforcement"
    CISC_SAMPLING = "cisc_sampling"
    MAV_VERIFICATION = "mav_verification"
    STRUCTURED_CRITIQUE = "structured_critique"
    MEMORY_COMPRESSION = "memory_compression"


@dataclass
class ModelConfig:
    """Deprecated. v0.5 uses a single model field."""
    master_model: str = "groq/llama-3.3-70b-versatile"
    worker_model: str = "groq/llama-3.3-70b-versatile"
    verifier_model: str = "groq/llama-3.3-70b-versatile"

    @property
    def large_model(self) -> str:
        return self.master_model

    @property
    def small_model(self) -> str:
        return self.worker_model

    @classmethod
    def from_preset(cls, preset: str) -> "ModelConfig":
        """All presets now point to the same single model."""
        PRESETS = {
            "free": "groq/llama-3.3-70b-versatile",
            "anthropic": "claude-sonnet-4-6",
            "openai": "gpt-4o",
            "local": "ollama/llama3.1:70b",
        }
        model = PRESETS.get(preset, "groq/llama-3.3-70b-versatile")
        return cls(master_model=model, worker_model=model, verifier_model=model)


class ModelRouter:
    """
    Deprecated backward-compatibility shim.

    Wraps ModelClient to provide the old get_client() interface so that
    existing code in accuracy/, master/, and agents/ can continue working
    during migration.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._client = LLMClient(default_model=self.config.master_model)

    def get_client(self, operation: str | None = None) -> LLMClient:
        """Returns the single LLMClient regardless of operation type."""
        return self._client

    def get_model_name(self, operation: str | None = None) -> str:
        """Returns the single model name."""
        return self.config.master_model

    @property
    def total_cost_usd(self) -> float:
        return self._client.total_cost_usd

    @property
    def total_tokens_used(self) -> int:
        return self._client.total_tokens_used
