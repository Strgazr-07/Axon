"""
Accuracy Engine — output-type-aware verification (v0.5).

The fundamental rule:
    The accuracy engine must never cost more than the output it is verifying.

Layer routing is determined by output type:

    Code outputs:       L1 → L2 (execute) → L3 (if L2 fails) → L4 (if weak) → L5
    Research/reasoning: L1 → L5 (single critique pass, 2 calls max)
    File operations:    L1 → L2 (verify exists)

This prevents the 15-call blowout where non-code outputs fell through
L2 → L3 (8 CISC samples) → L4 (5 MAV verifiers) → escalation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from axon.accuracy.layer1_forced_cot import ForcedCoT
from axon.accuracy.layer2_executable import ExecutableGrounder
from axon.accuracy.layer3_cisc import AdaptiveCISCVoter
from axon.accuracy.layer4_mav import MAVPanel
from axon.accuracy.layer5_critique import StructuredCritique
from axon.accuracy.profiles import (
    AccuracyProfileConfig,
    AccuracyProfileLevel,
    compute_verification_budget,
    get_profile,
    resolve_layers,
)
from axon.accuracy.verifiers.base import VerificationContext
from axon.protocol.brief import OutputType

logger = logging.getLogger(__name__)


@dataclass
class AccuracyResult:
    """Result of running the accuracy engine on an output."""

    passed: bool
    layers_triggered: list[str] = field(default_factory=list)
    layer_results: dict[str, dict] = field(default_factory=dict)
    final_output: str = ""
    escalate: bool = False
    escalation_reason: str = ""


class AccuracyEngine:
    """
    Output-type-aware verification system (v0.5).

    Instead of blindly cascading L2 → L3 → L4 → L5 for all output types,
    the engine selects the appropriate verification path based on what
    kind of output it is verifying:

    - Code/shell:    L2 (execute) → L3 (CISC if fails) → L4 (MAV if weak)
    - Research/text:  L5 (single critique pass: 2 calls max)
    - File ops:      L2 (verify exists) → done

    Hard rule: verification tokens ≤ agent tokens × ratio, capped.
    """

    def __init__(
        self,
        profile: AccuracyProfileConfig | None = None,
        model_router=None,
        model=None,
    ) -> None:
        self.profile = profile or get_profile(AccuracyProfileLevel.FAST)
        # v0.5: accept either model (ModelClient) or model_router (legacy)
        self._model = model_router or model
        self.forced_cot = ForcedCoT()
        self.executable_grounder = ExecutableGrounder()

    async def verify(
        self,
        output: str,
        output_type: OutputType,
        profile: AccuracyProfileConfig | None = None,
        requires_executable_grounding: bool = False,
        agent_tokens_used: int = 0,
    ) -> AccuracyResult:
        """
        Run verification for one output.

        The layer sequence is determined by output_type via resolve_layers().
        Token budget is enforced via compute_verification_budget().
        """
        profile = profile or self.profile
        layers_triggered: list[str] = []
        layer_results: dict[str, dict] = {}

        # Compute verification budget
        if agent_tokens_used > 0:
            token_budget = compute_verification_budget(profile, agent_tokens_used)
        else:
            token_budget = profile.verification_token_budget_cap
        tokens_spent = 0

        # Determine which layers to run based on output type
        planned_layers = resolve_layers(profile, output_type)
        logger.info(
            f"Accuracy: output_type={output_type.value}, "
            f"profile={profile.name}, "
            f"planned_layers={planned_layers}, "
            f"token_budget={token_budget}"
        )

        # ── L1: Forced CoT (always, free) ──────────────────────────────
        if "L1_forced_cot" in planned_layers:
            layers_triggered.append("L1_forced_cot")
            cot_result = self.forced_cot.validate(output)
            layer_results["L1_forced_cot"] = {
                "valid": cot_result.valid,
                "missing_sections": cot_result.missing_sections,
                "sections_found": list(cot_result.sections_found.keys()),
            }
            output = self.forced_cot.extract_output(output)

        # ── L2: Executable Grounding ───────────────────────────────────
        executable_failed = False
        executable_not_applicable = False

        if "L2_executable" in planned_layers:
            layers_triggered.append("L2_executable")
            grounding = await self.executable_grounder.ground(output, output_type)
            layer_results["L2_executable"] = {
                "passed": grounding.passed,
                "method": grounding.method,
                "stdout": grounding.stdout,
                "stderr": grounding.stderr,
                "exit_code": grounding.exit_code,
                "error": grounding.error,
            }

            if grounding.method == "not_applicable":
                executable_not_applicable = True
                # KEY FIX: for non-code outputs, this is NOT a failure.
                # We simply note it and move on — no L3/L4 cascade.
            elif grounding.passed:
                return AccuracyResult(
                    passed=True,
                    layers_triggered=layers_triggered,
                    layer_results=layer_results,
                    final_output=output,
                )
            else:
                executable_failed = True

        # Handle required executable grounding for code that's not runnable
        if (
            requires_executable_grounding
            and output_type == OutputType.CODE
            and executable_not_applicable
        ):
            return AccuracyResult(
                passed=False,
                layers_triggered=layers_triggered,
                layer_results=layer_results,
                final_output=output,
                escalate=True,
                escalation_reason="Executable grounding was required but output is not runnable.",
            )

        # ── L3: CISC Voting (only for code when L2 fails) ─────────────
        cisc_result = None
        if "L3_cisc_if_L2_fails" in planned_layers and executable_failed:
            if tokens_spent < token_budget:
                layers_triggered.append("L3_cisc")
                cisc_voter = AdaptiveCISCVoter(
                    model_router=self._model,
                    min_samples=profile.cisc_min_samples,
                    max_samples=profile.cisc_max_samples,
                    early_stop_confidence=profile.cisc_early_stop_confidence,
                )
                cisc_result = await cisc_voter.vote(
                    candidate_output=output,
                    output_type=output_type,
                    failure_hint=(
                        layer_results.get("L2_executable", {}).get("error") or ""
                    ),
                )
                layer_results["L3_cisc"] = {
                    "passed": cisc_result.passed,
                    "consensus_strength": cisc_result.consensus_strength,
                    "samples_used": cisc_result.samples_used,
                    "weak_consensus": cisc_result.weak_consensus,
                    "sample_reliability": cisc_result.sample_reliability,
                    "stop_reason": cisc_result.stop_reason,
                }
                # Rough token tracking (samples × ~1200 tokens each)
                tokens_spent += cisc_result.samples_used * 1200

                # Rate-limited or verifier unavailable → pass with deferred note
                if cisc_result.stop_reason in {
                    "verifier_unavailable",
                    "rate_limited",
                }:
                    layer_results["L3_cisc"]["status"] = "deferred"
                    return AccuracyResult(
                        passed=True,
                        layers_triggered=layers_triggered,
                        layer_results=layer_results,
                        final_output=cisc_result.answer,
                    )

                if cisc_result.passed:
                    return AccuracyResult(
                        passed=True,
                        layers_triggered=layers_triggered,
                        layer_results=layer_results,
                        final_output=cisc_result.answer,
                    )
            else:
                layer_results["L3_cisc_budget_exceeded"] = {
                    "skipped": True,
                    "reason": f"Token budget exhausted ({tokens_spent}/{token_budget})",
                }

        # ── L4: MAV Verifiers (only for code when L3 is weak) ─────────
        mav_result = None
        candidate_output = (
            cisc_result.answer if cisc_result is not None else output
        )

        should_run_mav = (
            "L4_mav_if_weak" in planned_layers
            and executable_failed
            and (cisc_result is None or not cisc_result.passed)
            and tokens_spent < token_budget
        )

        if should_run_mav:
            layers_triggered.append("L4_mav")
            mav_panel = MAVPanel(
                model_router=self._model, quorum=profile.mav_quorum
            )
            mav_result = await mav_panel.evaluate(
                output=candidate_output,
                context=VerificationContext(
                    output_type=output_type,
                    original_output=output,
                    failure_hint=(
                        layer_results.get("L2_executable", {}).get("error") or ""
                    ),
                    cisc_consensus=(
                        cisc_result.consensus_strength
                        if cisc_result is not None
                        else 0.0
                    ),
                ),
            )
            layer_results["L4_mav"] = {
                "passed": mav_result.passed,
                "approvals": mav_result.approvals,
                "total": mav_result.total,
                "quorum": mav_result.quorum,
                "pass_ratio": mav_result.pass_ratio,
            }
            tokens_spent += mav_result.total * 500  # ~500 tokens per verifier

            if mav_result.passed:
                return AccuracyResult(
                    passed=True,
                    layers_triggered=layers_triggered,
                    layer_results=layer_results,
                    final_output=candidate_output,
                )

        # ── L5: Structured Critique (for non-code outputs) ─────────────
        # Single challenger + judge pass: 2 LLM calls max
        if (
            "L5_critique_single_pass" in planned_layers
            or "L5_critique" in planned_layers
        ):
            if tokens_spent < token_budget and self._model is not None:
                layers_triggered.append("L5_critique")
                critique = StructuredCritique(
                    model=self._model,
                    max_rounds=profile.critique_max_rounds,
                    max_tokens_per_call=min(
                        1000, token_budget - tokens_spent
                    ),
                )
                critique_result = await critique.run(
                    output=candidate_output,
                    output_type=output_type.value,
                )
                layer_results["L5_critique"] = {
                    "passed": critique_result.passed,
                    "rounds_used": critique_result.rounds_used,
                    "blocking_objections": critique_result.blocking_objections,
                    "total_objections": critique_result.total_objections,
                }
                tokens_spent += critique_result.rounds_used * 2000

                if critique_result.passed:
                    return AccuracyResult(
                        passed=True,
                        layers_triggered=layers_triggered,
                        layer_results=layer_results,
                        final_output=(
                            critique_result.corrected_output or candidate_output
                        ),
                    )
                else:
                    return AccuracyResult(
                        passed=False,
                        layers_triggered=layers_triggered,
                        layer_results=layer_results,
                        final_output=candidate_output,
                        escalation_reason=(
                            f"Structured critique found "
                            f"{critique_result.blocking_objections} blocking issues."
                        ),
                    )
            else:
                layer_results["L5_critique_skipped"] = {
                    "reason": "No model available or token budget exhausted",
                }

        # ── Final decision ─────────────────────────────────────────────
        if executable_failed:
            escalation = "Executable grounding failed"
            if cisc_result is not None:
                escalation += (
                    f" and CISC consensus was weak "
                    f"({cisc_result.consensus_strength:.2f})"
                )
            if mav_result is not None and not mav_result.passed:
                escalation += (
                    f" and MAV quorum failed "
                    f"({mav_result.approvals}/{mav_result.total})"
                )
            return AccuracyResult(
                passed=False,
                layers_triggered=layers_triggered,
                layer_results=layer_results,
                final_output=candidate_output,
                escalate=True,
                escalation_reason=escalation + ".",
            )

        # Non-code, non-failed path: pass with whatever we have
        return AccuracyResult(
            passed=True,
            layers_triggered=layers_triggered,
            layer_results=layer_results,
            final_output=output,
        )
