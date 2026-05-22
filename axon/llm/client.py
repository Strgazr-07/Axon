"""
LLM Client — model-agnostic completions via LiteLLM.

Wraps LiteLLM to provide a unified interface for any LLM provider
(Anthropic, OpenAI, local models) with token tracking and cost computation.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

import litellm

logger = logging.getLogger(__name__)

# Suppress all LiteLLM output — it bypasses Python logging and prints to stdout
litellm.set_verbose = False
litellm.suppress_debug_info = True
os.environ.setdefault("LITELLM_LOG", "ERROR")


def _load_env() -> None:
    """Load .env file from project root if it exists."""
    # Walk up from this file to find .env
    current = Path(__file__).resolve().parent
    for _ in range(5):
        env_path = current / ".env"
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, value = line.partition("=")
                        os.environ.setdefault(key.strip(), value.strip())
            break
        current = current.parent

    # LiteLLM reads these env vars automatically:
    #   OPENROUTER_API_KEY → for openrouter/ models
    #   GROQ_API_KEY       → for groq/ models
    #   GEMINI_API_KEY     → for gemini/ models
    loaded = []
    for key in ["OPENROUTER_API_KEY", "GROQ_API_KEY", "MASTER_GROQ_API_KEY", "GEMINI_API_KEY"]:
        if os.environ.get(key):
            loaded.append(key)
    if loaded:
        logger.info(f"API keys loaded: {', '.join(loaded)}")
    else:
        logger.warning("No API keys found. Set them in .env file.")


_load_env()


@dataclass
class CompletionResult:
    """Result of an LLM completion call."""
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    raw_response: dict[str, Any] = field(default_factory=dict)

    def parse_json(self) -> dict[str, Any]:
        """Attempt to parse the content as JSON."""
        # Try to extract JSON from markdown code blocks
        content = self.content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            # Remove first and last lines (```json and ```)
            json_lines = []
            in_block = False
            for line in lines:
                if line.strip().startswith("```") and not in_block:
                    in_block = True
                    continue
                elif line.strip() == "```" and in_block:
                    break
                elif in_block:
                    json_lines.append(line)
            content = "\n".join(json_lines)

        return json.loads(content)


class LLMClient:
    """
    Model-agnostic LLM client using LiteLLM.

    Supports any provider through LiteLLM's unified interface:
    - Anthropic: claude-haiku-4-5, claude-sonnet-4-6
    - OpenAI: gpt-4o-mini, gpt-4o
    - Local: ollama/llama3, etc.
    """

    def __init__(
        self,
        default_model: str = "claude-haiku-4-5",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.default_model = default_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.base_url = base_url
        self._total_tokens_used = 0
        self._total_cost_usd = 0.0

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """
        Send a completion request to the LLM.

        Args:
            prompt: The user message / main prompt
            model: Override model (uses default if not specified)
            system_prompt: Optional system-level instructions
            temperature: Override temperature
            max_tokens: Override max output tokens
            response_format: JSON schema for structured output
        """
        model = model or self.default_model
        temperature = temperature if temperature is not None else self.temperature
        max_tokens = max_tokens or self.max_tokens

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Ollama models need a higher context window and longer timeout.
        # The Ollama default num_ctx is only 2048 tokens — far too small for
        # any non-trivial prompt. Bump it to 16 K.
        # Timeout: local inference is slow (CPU, cold start, large context).
        # 300 s covers even 7B+ models on CPU with a full 16 K context.
        is_ollama = model.startswith("ollama")
        timeout = 300.0 if is_ollama else 60.0

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
        }
        if is_ollama:
            kwargs["extra_body"] = {"options": {"num_ctx": 16384}}
        if response_format:
            kwargs["response_format"] = response_format
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["api_base"] = self.base_url

        response = None
        final_model = model

        if getattr(self, "is_first_call", True):
            import asyncio
            await asyncio.sleep(0.5)  # Warmup delay
            self.is_first_call = False

        try:
            response = await litellm.acompletion(**kwargs)
        except Exception as e:
            fallback_models = self._fallback_models_for_error(model, str(e))
            for fallback_model in fallback_models:
                fallback_kwargs = dict(kwargs)
                fallback_kwargs["model"] = fallback_model
                try:
                    response = await litellm.acompletion(**fallback_kwargs)
                    final_model = fallback_model
                    logger.warning(
                        f"LLM model fallback: {model} -> {fallback_model} "
                        f"after error: {str(e)[:120]}"
                    )
                    break
                except Exception:
                    continue

            if response is None:
                logger.error(f"LLM call failed: {e}")
                raise

        # Extract usage
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        total_tokens = input_tokens + output_tokens

        # Compute cost via litellm (may return 0 for free-tier providers)
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:
            cost = 0.0

        # Fallback: estimate cost when provider reports $0 (e.g. Groq free tier)
        # This lets developers reason about cost tradeoffs even on free providers
        if cost == 0.0 and total_tokens > 0:
            cost = self._estimate_cost(
                model=final_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        # Track cumulative usage
        self._total_tokens_used += total_tokens
        self._total_cost_usd += cost

        content = response.choices[0].message.content or ""

        logger.debug(
            f"LLM call: model={final_model}, "
            f"tokens={input_tokens}+{output_tokens}={total_tokens}, "
            f"cost=${cost:.6f}"
        )

        return CompletionResult(
            content=content,
            model=final_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost,
            raw_response=response.model_dump() if hasattr(response, "model_dump") else {},
        )

    async def stream(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream completion tokens as they arrive."""
        model = model or self.default_model
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await litellm.acompletion(
            model=model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        async for chunk in response:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    @property
    def total_tokens_used(self) -> int:
        return self._total_tokens_used

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost_usd

    @staticmethod
    def _fallback_models_for_error(model: str, error_text: str) -> list[str]:
        text = (error_text or "").lower()
        if "not found" not in text and "not supported" not in text:
            return []

        fallbacks: list[str] = []
        if model.startswith("gemini/"):
            base = model.split("/", 1)[1]
            if "-preview-" in base:
                fallbacks.append(f"gemini/{base.split('-preview-', 1)[0]}")
            fallbacks.extend(
                [
                    "gemini/gemini-2.5-flash",
                    "gemini/gemini-2.0-flash",
                    "gemini/gemini-1.5-flash",
                ]
            )

        seen: set[str] = set()
        ordered: list[str] = []
        for candidate in fallbacks:
            if candidate == model:
                continue
            if candidate in seen:
                continue
            seen.add(candidate)
            ordered.append(candidate)
        return ordered

    @staticmethod
    def _estimate_cost(
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """
        Estimate cost when litellm.completion_cost() returns $0.

        Uses conservative per-token rates based on model provider/size.
        This lets developers reason about cost tradeoffs even on
        free-tier providers like Groq.

        Rates are per 1K tokens (input_rate, output_rate) in USD.
        """
        # Per-1K-token rates: (input, output)
        RATE_TABLE: dict[str, tuple[float, float]] = {
            # Groq — free tier, but estimate at Llama API market rates
            "groq/": (0.00059, 0.00079),
            # OpenAI
            "gpt-4o-mini": (0.00015, 0.0006),
            "gpt-4o": (0.0025, 0.01),
            # Anthropic
            "claude-haiku": (0.0008, 0.004),
            "claude-sonnet": (0.003, 0.015),
            # Google
            "gemini/": (0.000075, 0.0003),
            # Local / Ollama — essentially free but estimate for comparison
            "ollama/": (0.0001, 0.0002),
        }

        # Find matching rate
        model_lower = model.lower()
        input_rate, output_rate = 0.0003, 0.0006  # default fallback

        for prefix, (ir, or_) in RATE_TABLE.items():
            if model_lower.startswith(prefix) or prefix in model_lower:
                input_rate, output_rate = ir, or_
                break

        estimated = (input_tokens / 1000 * input_rate) + (output_tokens / 1000 * output_rate)
        return round(estimated, 8)

