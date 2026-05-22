"""
Accuracy Profiles — output-type-aware verification levels (v0.5).

The fundamental rule:
    The accuracy engine must never cost more than the output it is verifying.
    If the original agent call cost X tokens, verification cannot exceed X tokens total.

Layer selection is now driven by output type, not just profile level:

    Output Type          L1     L2              L3          L4          L5
    ───────────────────────────────────────────────────────────────────────
    code (runnable)      yes    execute it      if L2 fail  if weak     if quorum fail
    data transform       yes    spot-check      if L2 fail  if weak     if quorum fail
    research/analysis    yes    skip (N/A)      skip        skip        1 critique pass
    comparison/report    yes    skip (N/A)      skip        skip        1 critique pass
    file operations      yes    verify exists   skip        skip        skip
    reasoning            yes    skip (N/A)      skip        skip        1 critique pass

FAST     = L1 + L2 only — routine, low-risk tasks
STANDARD = L1 + L2 + type-appropriate next layer
HIGH     = L1 + L2 + type-appropriate verification (capped)
MAXIMUM  = All applicable layers for the output type (still capped)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from axon.protocol.brief import OutputType


class AccuracyProfileLevel(Enum):
    FAST = auto()
    STANDARD = auto()
    HIGH = auto()
    MAXIMUM = auto()
    CUSTOM = auto()


@dataclass
class AccuracyProfileConfig:
    """Configuration for which accuracy layers are active."""

    name: str
    level: AccuracyProfileLevel

    # Layer toggles (these are now MAX layers — actual layers depend on output type)
    forced_cot: bool = True           # L1 — always on
    executable_grounding: bool = True  # L2 — on for code/data, skipped for research
    cisc: bool = False                 # L3 — only for code when L2 fails
    mav: bool = False                  # L4 — only for code when L3 is weak
    critique: bool = False             # L5 — single challenger+judge pass

    # L3 CISC parameters
    cisc_min_samples: int = 3
    cisc_max_samples: int = 5          # reduced from 12 — cost cap
    cisc_early_stop_confidence: float = 0.88

    # L4 MAV parameters
    mav_quorum: float = 0.80
    mav_verifiers: list[str] | None = None

    # L5 Critique parameters
    critique_max_rounds: int = 1       # default 1 pass, not 2

    # ── Cost control (v0.5) ────────────────────────────────────────────
    # Hard cap: verification cannot use more tokens than the agent call itself
    verification_token_budget_ratio: float = 1.0  # max 1x agent tokens
    verification_token_budget_cap: int = 2000      # absolute max tokens per verification call


def resolve_layers(
    profile,
    output_type=None,
) -> list[str]:
    """
    Determine which layers should run for a given output type + profile.

    This is the core of the cost fix: non-code outputs never trigger L3/L4.
    Research/reasoning outputs get a single critique pass (L5) instead.

    Argument order is detected by type so callers may pass
    (profile, output_type) or (output_type, profile).

    Returns a list of layer names that should be attempted.
    """
    if isinstance(profile, OutputType) and isinstance(output_type, AccuracyProfileConfig):
        profile, output_type = output_type, profile
    layers = []

    # L1: Always on
    if profile.forced_cot:
        layers.append("L1_forced_cot")

    # Output-type-specific layers ─────────────────────────────────────────
    if output_type in (OutputType.CODE, OutputType.SHELL_COMMAND):
        # Code outputs: L2 (execute) → L3 (if L2 fails) → L4 (if weak) → L5 (if quorum fail)
        if profile.executable_grounding:
            layers.append("L2_executable")
        if profile.cisc:
            layers.append("L3_cisc_if_L2_fails")
        if profile.mav:
            layers.append("L4_mav_if_weak")
        if profile.critique:
            layers.append("L5_critique")

    elif output_type == OutputType.FILE_WRITE:
        # File operations: L2 (verify file exists), nothing more
        if profile.executable_grounding:
            layers.append("L2_executable")
        # No L3/L4/L5 — file ops are deterministically checkable

    elif output_type in (OutputType.RESEARCH, OutputType.REASONING):
        # Research/analysis: L2 is N/A, L3/L4 are skipped, L5 = single critique
        # This is the key fix: no CISC sampling, no MAV panel for research
        if profile.critique or profile.level in (
            AccuracyProfileLevel.HIGH,
            AccuracyProfileLevel.MAXIMUM,
        ):
            layers.append("L5_critique_single_pass")

    elif output_type == OutputType.COMPARISON:
        # Comparison/reports: same as research
        if profile.critique or profile.level in (
            AccuracyProfileLevel.HIGH,
            AccuracyProfileLevel.MAXIMUM,
        ):
            layers.append("L5_critique_single_pass")

    else:
        # Unknown output types: conservative — L2 if code-like, L5 if not
        if profile.executable_grounding:
            layers.append("L2_executable")
        if profile.critique:
            layers.append("L5_critique_single_pass")

    return layers


# Pre-defined profiles ────────────────────────────────────────────────────
PROFILES: dict[AccuracyProfileLevel, AccuracyProfileConfig] = {
    AccuracyProfileLevel.FAST: AccuracyProfileConfig(
        name="FAST",
        level=AccuracyProfileLevel.FAST,
        forced_cot=True,
        executable_grounding=True,
        cisc=False,
        mav=False,
        critique=False,
        verification_token_budget_ratio=0.5,
        verification_token_budget_cap=1000,
    ),
    AccuracyProfileLevel.STANDARD: AccuracyProfileConfig(
        name="STANDARD",
        level=AccuracyProfileLevel.STANDARD,
        forced_cot=True,
        executable_grounding=True,
        cisc=True,
        cisc_min_samples=3,
        cisc_max_samples=5,          # was 8, capped for cost
        mav=False,
        critique=False,
        verification_token_budget_ratio=1.0,
        verification_token_budget_cap=2000,
    ),
    AccuracyProfileLevel.HIGH: AccuracyProfileConfig(
        name="HIGH",
        level=AccuracyProfileLevel.HIGH,
        forced_cot=True,
        executable_grounding=True,
        cisc=True,
        cisc_min_samples=3,
        cisc_max_samples=5,          # was 12, capped for cost
        mav=True,
        mav_quorum=0.80,
        critique=True,               # L5 now handles research/reasoning
        critique_max_rounds=1,
        verification_token_budget_ratio=1.0,
        verification_token_budget_cap=2000,
    ),
    AccuracyProfileLevel.MAXIMUM: AccuracyProfileConfig(
        name="MAXIMUM",
        level=AccuracyProfileLevel.MAXIMUM,
        forced_cot=True,
        executable_grounding=True,
        cisc=True,
        cisc_min_samples=3,
        cisc_max_samples=8,          # was 12
        mav=True,
        mav_quorum=0.80,
        mav_verifiers=["correctness", "safety", "completeness"],  # was 5 verifiers, now 3
        critique=True,
        critique_max_rounds=1,
        verification_token_budget_ratio=1.5,
        verification_token_budget_cap=3000,
    ),
}


def get_profile(level: AccuracyProfileLevel) -> AccuracyProfileConfig:
    """Get a pre-defined accuracy profile."""
    return PROFILES[level]


def create_custom_profile(**kwargs) -> AccuracyProfileConfig:
    """Create a custom accuracy profile with specific layer settings."""
    return AccuracyProfileConfig(
        name="CUSTOM",
        level=AccuracyProfileLevel.CUSTOM,
        **kwargs,
    )


def compute_verification_budget(
    profile: AccuracyProfileConfig,
    agent_tokens_used: int,
) -> int:
    """
    Compute the max tokens the accuracy engine can spend on this verification.

    Hard rule: verification ≤ min(agent_tokens × ratio, absolute_cap).
    This prevents the 15-call blowout by design.
    """
    proportional = int(agent_tokens_used * profile.verification_token_budget_ratio)
    return min(proportional, profile.verification_token_budget_cap)
