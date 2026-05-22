"""Benchmark runner orchestration for axon."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from axon.benchmark.grading import BenchmarkGrader, CodeGrade, RubricGrade
from axon.benchmark.suite import BenchmarkTask, GradingMode
from axon.llm.router import ModelClient
from axon.mesh import axon


BASELINE_SYSTEM_PROMPT = (
    "You are a senior software and systems assistant. "
    "Answer directly and accurately. No hidden chain-of-thought."
)


@dataclass(frozen=True)
class BenchmarkConfig:
    """One model runtime configuration."""

    kind: Literal["raw", "mesh"]
    model: str
    profile: str | None = None

    @property
    def spec(self) -> str:
        if self.kind == "raw":
            return f"raw/{self.model}"
        return f"mesh/{self.model}/{(self.profile or 'FAST').upper()}"


@dataclass
class GenerationResult:
    """Raw generation output and runtime metrics."""

    content: str
    tokens: int
    cost_usd: float
    wall_time_ms: float
    status: str = "ok"
    error: str = ""


@dataclass
class BenchmarkRunResult:
    """Single run result for one task/config pair."""

    task_id: str
    config_spec: str
    grading_mode: str
    run_index: int
    quality_score: float
    quality_raw: float
    quality_max: float
    passed: bool
    tokens: int
    cost_usd: float
    wall_time_ms: float
    status: str = "ok"
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkAggregate:
    """Aggregate stats over multiple runs for a task/config pair."""

    task_id: str
    config_spec: str
    grading_mode: str
    runs: int
    quality_raw_mean: float
    quality_raw_std: float
    quality_max: float
    quality_score_mean: float
    quality_score_std: float
    pass_rate: float
    tokens_mean: float
    cost_mean: float
    wall_time_ms_mean: float


@dataclass
class ConfigSummary:
    """Cross-task summary for one config."""

    config_spec: str
    task_count: int
    quality_mean: float
    cost_mean: float
    tokens_mean: float
    wall_time_ms_mean: float


@dataclass
class ClaimEvaluation:
    """Benchmark thesis claim evaluation."""

    claim: str
    passed: bool | None
    detail: str


@dataclass
class BenchmarkReport:
    """Complete benchmark report."""

    run_results: list[BenchmarkRunResult]
    aggregates: list[BenchmarkAggregate]
    config_summaries: list[ConfigSummary]
    claims: list[ClaimEvaluation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_results": [asdict(item) for item in self.run_results],
            "aggregates": [asdict(item) for item in self.aggregates],
            "config_summaries": [asdict(item) for item in self.config_summaries],
            "claims": [asdict(item) for item in self.claims],
        }


class BenchmarkRunner:
    """Executes benchmark suites across raw and axon configs."""

    def __init__(
        self,
        *,
        small_model: str,
        large_model: str,
        judge_model: str | None = None,
        audit_dir: str = "benchmarks/.audit",
    ) -> None:
        self.small_model = small_model
        self.large_model = large_model
        self._raw_clients: dict[str, ModelClient] = {}
        self._mesh_clients: dict[tuple[str, str], axon] = {}
        self._audit_dir = Path(audit_dir)
        self._audit_dir.mkdir(parents=True, exist_ok=True)

        judge_client = ModelClient(model=judge_model) if judge_model else None
        self.grader = BenchmarkGrader(judge_model=judge_client)

    def default_configs(self, include_high: bool = True) -> list[BenchmarkConfig]:
        """Default config ladder for claim validation."""
        configs = [
            BenchmarkConfig(kind="raw", model=self.small_model),
            BenchmarkConfig(kind="mesh", model=self.small_model, profile="FAST"),
            BenchmarkConfig(kind="mesh", model=self.small_model, profile="STANDARD"),
        ]
        if include_high:
            configs.append(BenchmarkConfig(kind="mesh", model=self.small_model, profile="HIGH"))
        configs.append(BenchmarkConfig(kind="raw", model=self.large_model))
        return configs

    def parse_config(self, spec: str) -> BenchmarkConfig:
        """Parse config spec like raw/gpt-4o-mini or mesh/gpt-4o-mini/FAST."""
        normalized = spec.strip()
        if normalized.startswith("raw/"):
            model = normalized[len("raw/") :].strip()
            if not model:
                raise ValueError(f"Invalid config '{spec}'")
            return BenchmarkConfig(kind="raw", model=model)
        if normalized.startswith("mesh/"):
            rest = normalized[len("mesh/") :].strip()
            if "/" not in rest:
                raise ValueError(
                    f"Invalid mesh config '{spec}'. Expected mesh/<model>/<PROFILE>."
                )
            model, profile = rest.rsplit("/", 1)
            profile = profile.strip().upper()
            if profile not in {"FAST", "STANDARD", "HIGH", "MAXIMUM"}:
                raise ValueError(f"Invalid mesh profile '{profile}' in '{spec}'")
            return BenchmarkConfig(kind="mesh", model=model, profile=profile)
        raise ValueError(f"Invalid config '{spec}'. Use raw/... or mesh/... .")

    async def run(
        self,
        *,
        tasks: list[BenchmarkTask],
        configs: list[BenchmarkConfig],
        runs: int = 5,
        progress: bool = True,
    ) -> BenchmarkReport:
        """Run a benchmark suite and return full report."""
        if runs < 1:
            raise ValueError("runs must be >= 1")

        all_results: list[BenchmarkRunResult] = []
        total_runs = len(tasks) * len(configs) * runs
        completed = 0

        for task in tasks:
            for config in configs:
                for run_idx in range(1, runs + 1):
                    started = time.perf_counter()
                    gen = await self._generate(task, config)
                    elapsed_ms = (time.perf_counter() - started) * 1000

                    if gen.status != "ok" or not gen.content.strip():
                        quality_raw = 0.0
                        quality_max = float(task.max_score)
                        quality_score = 0.0
                        passed = False
                        details = {"generation_error": gen.error}
                        grading_mode = task.grading_mode.value
                    else:
                        grade = await self._grade(task, gen.content)

                        if isinstance(grade, CodeGrade):
                            quality_raw = float(grade.passed_tests)
                            quality_max = float(grade.total_tests)
                            quality_score = grade.score
                            passed = (
                                grade.passed_tests == grade.total_tests and grade.syntax_valid
                            )
                            details = {
                                "syntax_valid": grade.syntax_valid,
                                "tests": [asdict(item) for item in grade.test_results],
                            }
                            grading_mode = GradingMode.CODE_TESTS.value
                        else:
                            quality_raw = float(grade.total)
                            quality_max = float(grade.max_possible)
                            quality_score = grade.normalized
                            passed = grade.total == grade.max_possible
                            details = {
                                "breakdown": grade.breakdown,
                                "used_model_judge": grade.used_model_judge,
                            }
                            grading_mode = GradingMode.RUBRIC.value

                    all_results.append(
                        BenchmarkRunResult(
                            task_id=task.id,
                            config_spec=config.spec,
                            grading_mode=grading_mode,
                            run_index=run_idx,
                            quality_score=quality_score,
                            quality_raw=quality_raw,
                            quality_max=quality_max,
                            passed=passed,
                            tokens=gen.tokens,
                            cost_usd=gen.cost_usd,
                            wall_time_ms=gen.wall_time_ms or elapsed_ms,
                            status=gen.status,
                            error=gen.error,
                            details=details,
                        )
                    )
                    completed += 1
                    if progress:
                        print(
                            f"[{completed}/{total_runs}] {task.id} | {config.spec} "
                            f"| run={run_idx} | quality={quality_raw:.2f}/{quality_max:.2f} "
                            f"| tokens={gen.tokens} | cost=${gen.cost_usd:.6f}"
                        )

        aggregates = aggregate_results(all_results)
        summaries = summarize_by_config(aggregates)
        claims = evaluate_claims(
            summaries,
            small_model=self.small_model,
            large_model=self.large_model,
        )
        return BenchmarkReport(
            run_results=all_results,
            aggregates=aggregates,
            config_summaries=summaries,
            claims=claims,
        )

    async def _generate(self, task: BenchmarkTask, config: BenchmarkConfig) -> GenerationResult:
        if config.kind == "raw":
            return await self._generate_raw(task, config.model)
        return await self._generate_mesh(task, config.model, config.profile or "FAST")

    async def _generate_raw(self, task: BenchmarkTask, model: str) -> GenerationResult:
        client = self._raw_clients.setdefault(model, ModelClient(model=model))
        started = time.perf_counter()
        try:
            prompt = task.prompt
            if task.grading_mode == GradingMode.CODE_TESTS:
                prompt += "\n\nReturn only executable Python code. No markdown fences."

            result = await client.call(
                prompt=prompt,
                system=BASELINE_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=2200,
            )
            return GenerationResult(
                content=result.content,
                tokens=result.total_tokens,
                cost_usd=result.cost_usd,
                wall_time_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            return GenerationResult(
                content="",
                tokens=0,
                cost_usd=0.0,
                wall_time_ms=(time.perf_counter() - started) * 1000,
                status="error",
                error=str(exc),
            )

    async def _generate_mesh(self, task: BenchmarkTask, model: str, profile: str) -> GenerationResult:
        key = (model, profile.upper())
        mesh = self._mesh_clients.get(key)
        if mesh is None:
            safe_name = model.replace("/", "_").replace(":", "_")
            audit_path = self._audit_dir / f"{safe_name}_{profile.lower()}.jsonl"
            mesh = axon(
                model=model,
                accuracy=profile.lower(),
                audit_log_path=str(audit_path),
            )
            self._mesh_clients[key] = mesh

        started = time.perf_counter()
        try:
            result = await mesh.run(task.prompt)
            return GenerationResult(
                content=result.output,
                tokens=result.total_tokens,
                cost_usd=result.total_cost_usd,
                wall_time_ms=result.wall_time_ms
                or ((time.perf_counter() - started) * 1000),
                status=result.status.value,
                error="; ".join(result.errors) if result.errors else "",
            )
        except Exception as exc:
            return GenerationResult(
                content="",
                tokens=0,
                cost_usd=0.0,
                wall_time_ms=(time.perf_counter() - started) * 1000,
                status="error",
                error=str(exc),
            )

    async def _grade(self, task: BenchmarkTask, output: str) -> CodeGrade | RubricGrade:
        if task.grading_mode == GradingMode.CODE_TESTS:
            return await self.grader.grade_code(task, output)
        return await self.grader.grade_rubric(task, output)


def aggregate_results(results: list[BenchmarkRunResult]) -> list[BenchmarkAggregate]:
    """Aggregate run-level rows into task/config metrics."""
    grouped: dict[tuple[str, str], list[BenchmarkRunResult]] = {}
    for row in results:
        grouped.setdefault((row.task_id, row.config_spec), []).append(row)

    aggregates: list[BenchmarkAggregate] = []
    for (task_id, config_spec), rows in grouped.items():
        quality_raw = [item.quality_raw for item in rows]
        quality_scores = [item.quality_score for item in rows]
        pass_flags = [1.0 if item.passed else 0.0 for item in rows]
        tokens = [float(item.tokens) for item in rows]
        costs = [item.cost_usd for item in rows]
        times = [item.wall_time_ms for item in rows]

        aggregates.append(
            BenchmarkAggregate(
                task_id=task_id,
                config_spec=config_spec,
                grading_mode=rows[0].grading_mode,
                runs=len(rows),
                quality_raw_mean=_mean(quality_raw),
                quality_raw_std=_std(quality_raw),
                quality_max=rows[0].quality_max,
                quality_score_mean=_mean(quality_scores),
                quality_score_std=_std(quality_scores),
                pass_rate=_mean(pass_flags),
                tokens_mean=_mean(tokens),
                cost_mean=_mean(costs),
                wall_time_ms_mean=_mean(times),
            )
        )
    return sorted(aggregates, key=lambda item: (item.task_id, item.config_spec))


def summarize_by_config(aggregates: list[BenchmarkAggregate]) -> list[ConfigSummary]:
    """Build cross-task summaries for each config."""
    grouped: dict[str, list[BenchmarkAggregate]] = {}
    for row in aggregates:
        grouped.setdefault(row.config_spec, []).append(row)

    summaries: list[ConfigSummary] = []
    for config_spec, rows in grouped.items():
        summaries.append(
            ConfigSummary(
                config_spec=config_spec,
                task_count=len(rows),
                quality_mean=_mean([item.quality_score_mean for item in rows]),
                cost_mean=_mean([item.cost_mean for item in rows]),
                tokens_mean=_mean([item.tokens_mean for item in rows]),
                wall_time_ms_mean=_mean([item.wall_time_ms_mean for item in rows]),
            )
        )
    return sorted(summaries, key=lambda item: item.config_spec)


def evaluate_claims(
    summaries: list[ConfigSummary],
    *,
    small_model: str | None = None,
    large_model: str | None = None,
) -> list[ClaimEvaluation]:
    """Evaluate benchmark thesis claims against summary metrics."""
    by_config = {item.config_spec: item for item in summaries}

    raw_small = (
        by_config.get(f"raw/{small_model}")
        if small_model
        else next(
            (item for item in by_config.values() if item.config_spec.startswith("raw/")),
            None,
        )
    )
    raw_large = (
        by_config.get(f"raw/{large_model}")
        if large_model
        else None
    )
    mesh_fast = next(
        (
            item
            for key, item in by_config.items()
            if key.startswith(f"mesh/{small_model}/") and key.endswith("/FAST")
        ),
        next(
            (item for key, item in by_config.items() if key.endswith("/FAST")),
            None,
        ),
    )
    mesh_standard = next(
        (
            item
            for key, item in by_config.items()
            if key.startswith(f"mesh/{small_model}/") and key.endswith("/STANDARD")
        ),
        next((item for key, item in by_config.items() if key.endswith("/STANDARD")), None),
    )
    mesh_high = next(
        (
            item
            for key, item in by_config.items()
            if key.startswith(f"mesh/{small_model}/") and key.endswith("/HIGH")
        ),
        next((item for key, item in by_config.items() if key.endswith("/HIGH")), None),
    )
    if raw_large is None:
        # fallback: choose any raw config that is not raw_small, highest cost
        raw_candidates = [
            item
            for item in by_config.values()
            if item.config_spec.startswith("raw/")
            and (raw_small is None or item.config_spec != raw_small.config_spec)
        ]
        raw_large = max(raw_candidates, key=lambda item: item.cost_mean, default=None)

    claims: list[ClaimEvaluation] = []
    def has_data(item: ConfigSummary | None) -> bool:
        return bool(item and (item.tokens_mean > 0 or item.cost_mean > 0))

    if mesh_standard and raw_large and has_data(mesh_standard) and has_data(raw_large):
        passed = mesh_standard.quality_mean >= raw_large.quality_mean
        claims.append(
            ClaimEvaluation(
                claim="Claim 1: axon(small model) >= raw large model quality",
                passed=passed,
                detail=(
                    f"{mesh_standard.config_spec}={mesh_standard.quality_mean:.3f}, "
                    f"{raw_large.config_spec}={raw_large.quality_mean:.3f}"
                ),
            )
        )
    else:
        claims.append(
            ClaimEvaluation(
                claim="Claim 1: axon(small model) >= raw large model quality",
                passed=None,
                detail="Missing data for STANDARD mesh and/or raw large configuration.",
            )
        )

    if raw_small and mesh_fast and has_data(raw_small) and has_data(mesh_fast):
        passed = mesh_fast.quality_mean > raw_small.quality_mean
        claims.append(
            ClaimEvaluation(
                claim="Claim 2: axon(FAST) > raw small model",
                passed=passed,
                detail=(
                    f"{mesh_fast.config_spec}={mesh_fast.quality_mean:.3f}, "
                    f"{raw_small.config_spec}={raw_small.quality_mean:.3f}"
                ),
            )
        )
    else:
        claims.append(
            ClaimEvaluation(
                claim="Claim 2: axon(FAST) > raw small model",
                passed=None,
                detail="Missing data for raw small and/or mesh FAST configuration.",
            )
        )

    if mesh_high and mesh_fast and has_data(mesh_high) and has_data(mesh_fast):
        passed = mesh_high.quality_mean > mesh_fast.quality_mean
        claims.append(
            ClaimEvaluation(
                claim="Claim 3: axon(HIGH) > axon(FAST)",
                passed=passed,
                detail=(
                    f"{mesh_high.config_spec}={mesh_high.quality_mean:.3f}, "
                    f"{mesh_fast.config_spec}={mesh_fast.quality_mean:.3f}"
                ),
            )
        )
    else:
        claims.append(
            ClaimEvaluation(
                claim="Claim 3: axon(HIGH) > axon(FAST)",
                passed=None,
                detail="Missing data for HIGH and/or FAST mesh configuration.",
            )
        )

    if raw_large and has_data(raw_large):
        candidates = [
            item
            for item in summaries
            if item.config_spec.startswith("mesh/")
            and item.quality_mean >= raw_large.quality_mean
            and has_data(item)
        ]
        if candidates:
            cheapest = min(candidates, key=lambda item: item.cost_mean)
            passed = cheapest.cost_mean < raw_large.cost_mean
            claims.append(
                ClaimEvaluation(
                    claim="Claim 4: Equivalent-quality mesh cost < raw large model cost",
                    passed=passed,
                    detail=(
                        f"Equivalent mesh={cheapest.config_spec} "
                        f"(quality={cheapest.quality_mean:.3f}, cost=${cheapest.cost_mean:.6f}) "
                        f"vs raw large={raw_large.config_spec} "
                        f"(quality={raw_large.quality_mean:.3f}, cost=${raw_large.cost_mean:.6f})"
                    ),
                )
            )
        else:
            claims.append(
                ClaimEvaluation(
                    claim="Claim 4: Equivalent-quality mesh cost < raw large model cost",
                    passed=False,
                    detail="No mesh config reached raw large quality in this run.",
                )
            )
    else:
        claims.append(
            ClaimEvaluation(
                claim="Claim 4: Equivalent-quality mesh cost < raw large model cost",
                passed=None,
                detail="Missing data for raw large configuration.",
            )
        )

    return claims


def render_report(report: BenchmarkReport) -> str:
    """Render a human-readable benchmark report table."""
    lines: list[str] = []
    lines.append("axon BENCHMARK RESULTS")
    lines.append("=" * 100)
    lines.append(
        f"{'Task':<14} {'Config':<44} {'Quality':<14} {'Pass%':<7} "
        f"{'Tokens':<8} {'Cost':<12} {'Time(ms)':<10}"
    )
    lines.append("-" * 100)

    for row in report.aggregates:
        quality = f"{row.quality_raw_mean:.2f}/{row.quality_max:.0f}"
        lines.append(
            f"{row.task_id:<14} {row.config_spec:<44} {quality:<14} "
            f"{row.pass_rate * 100:>5.1f}%  {row.tokens_mean:>7.0f} "
            f"${row.cost_mean:>10.6f} {row.wall_time_ms_mean:>9.0f}"
        )

    lines.append("=" * 100)
    lines.append("SUMMARY BY CONFIG")
    for summary in report.config_summaries:
        lines.append(
            f"- {summary.config_spec}: quality={summary.quality_mean:.3f}, "
            f"tokens={summary.tokens_mean:.0f}, cost=${summary.cost_mean:.6f}, "
            f"time={summary.wall_time_ms_mean:.0f}ms"
        )

    lines.append("CLAIMS")
    for claim in report.claims:
        if claim.passed is True:
            status = "PASS"
        elif claim.passed is False:
            status = "FAIL"
        else:
            status = "N/A"
        lines.append(f"- [{status}] {claim.claim} | {claim.detail}")
    return "\n".join(lines)


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)
