"""Brief quality scoring before dispatch."""

from __future__ import annotations

from dataclasses import dataclass

from axon.protocol.brief import AgentBrief


@dataclass
class BriefQualityScore:
    """Scores a brief across key completeness dimensions."""

    clarity: float
    specificity: float
    context_coverage: float
    constraints_coverage: float
    actionability: float

    @property
    def overall(self) -> float:
        return (
            0.28 * self.clarity
            + 0.24 * self.specificity
            + 0.16 * self.context_coverage
            + 0.16 * self.constraints_coverage
            + 0.16 * self.actionability
        )


class BriefQualityScorer:
    """Heuristic quality scorer with enrichment hints."""

    def score(self, brief: AgentBrief) -> BriefQualityScore:
        instructions = (brief.instructions or "").strip()
        constraints = brief.constraints or []
        expected = brief.expected_output_schema or {}
        zone_b = brief.zone_b or []

        clarity = self._score_clarity(instructions)
        specificity = self._score_specificity(instructions, expected)
        context_coverage = min(1.0, 0.5 + 0.1 * len(zone_b)) if zone_b else 0.35
        constraints_coverage = min(1.0, 0.35 + 0.15 * len(constraints))
        actionability = self._score_actionability(instructions)

        return BriefQualityScore(
            clarity=clarity,
            specificity=specificity,
            context_coverage=context_coverage,
            constraints_coverage=constraints_coverage,
            actionability=actionability,
        )

    @staticmethod
    def needs_enrichment(score: BriefQualityScore, threshold: float = 0.62) -> bool:
        return score.overall < threshold

    def build_enrichment(self, score: BriefQualityScore) -> str:
        notes: list[str] = [
            "## Brief Refinement Requirements",
        ]
        if score.clarity < 0.6:
            notes.append("- Restate the exact output expected before execution.")
        if score.specificity < 0.6:
            notes.append("- Use explicit filenames/functions/schema keys in your output.")
        if score.context_coverage < 0.6:
            notes.append("- Incorporate provided dependency context and avoid assumptions.")
        if score.constraints_coverage < 0.6:
            notes.append("- Check every listed constraint and verify compliance explicitly.")
        if score.actionability < 0.6:
            notes.append("- Produce concrete steps and a directly usable final artifact.")
        return "\n".join(notes)

    @staticmethod
    def _score_clarity(instructions: str) -> float:
        if not instructions:
            return 0.0
        length = len(instructions)
        if length < 30:
            return 0.35
        if length < 80:
            return 0.55
        if length < 180:
            return 0.75
        return 0.9

    @staticmethod
    def _score_specificity(instructions: str, expected_schema: dict) -> float:
        text = instructions.lower()
        anchors = [
            "file",
            "function",
            "class",
            "test",
            "json",
            "schema",
            "return",
            "output",
        ]
        hit_count = sum(1 for anchor in anchors if anchor in text)
        schema_boost = 0.15 if expected_schema else 0.0
        return min(1.0, 0.35 + 0.07 * hit_count + schema_boost)

    @staticmethod
    def _score_actionability(instructions: str) -> float:
        text = instructions.lower()
        verbs = [
            "implement",
            "write",
            "add",
            "refactor",
            "validate",
            "run",
            "create",
            "update",
        ]
        hit_count = sum(1 for verb in verbs if verb in text)
        if hit_count == 0:
            return 0.35
        return min(1.0, 0.5 + 0.1 * hit_count)
