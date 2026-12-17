"""Practical Use Case 3: Workflow Topology Gate and SLA Resilience Policy Planner.

Uses ``validate_workflow_graph`` to gate caller-supplied or default candidate workflow
topologies and replays a seeded corpus of transient gateway bursts, schema/cross-field
extraction faults, and non-retryable permanent errors through a shared
``StructuredExtractionWorkflow`` subclass (scoped so ``PermanentAdapterError`` fast-fails
on call #1 with zero retries and zero recoveries) to select the SLA-optimal resilience
configuration.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
import copy
from dataclasses import dataclass
import json
import math
import random
import re
from typing import Any

from reflection_workflow import (
    Event,
    ExtractionDone,
    ExtractionRequest,
    FieldSpec,
    PermanentAdapterError,
    RetryPolicy,
    SchemaSpec,
    StartEvent,
    StepFailureEvent,
    StopEvent,
    StructuredExtractionWorkflow,
    TransientAdapterError,
    ValidationErrorEvent,
    Workflow,
    WorkflowBudgetExceeded,
    WorkflowContext,
    WorkflowValidationError,
    build_initial_prompt,
    build_reflection_prompt,
    catch_error,
    step,
    validate_workflow_graph,
)
from .incident_triage_pipeline import IncidentTriageWorkflow

SLUG = "workflow_resilience_planner"
TITLE = "Workflow Topology Gate and SLA Resilience Policy Planner"
SUMMARY = (
    "Gates candidate workflow topologies via validate_workflow_graph and replays "
    "seeded transient, schema, and fast-failing permanent extraction faults across "
    "RetryPolicy and reflection budgets to select an SLA-compliant configuration."
)

FRAMEWORKS: tuple[str, ...] = ("SOC2", "ISO27001", "HIPAA", "PCI-DSS")
RISK_LEVELS: tuple[str, ...] = ("low", "moderate", "high", "critical")
VALID_JITTER_MODES: frozenset[str] = frozenset({"additive", "proportional", "full"})
TRANSIENT_RECOVERY_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TransientAdapterError,
    TimeoutError,
    ConnectionError,
)


def _require_strict_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (bool not allowed), got {value!r}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return value


def _require_strict_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (bool not allowed), got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}.")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}.")
    return fval


def _validate_compliance_remediation(obj: dict[str, Any]) -> list[str]:
    needs_remediation = (
        obj["risk_level"] in ("high", "critical")
        or float(obj["control_score"]) < 70.0
    )
    if needs_remediation and not obj["remediation_required"]:
        return [
            "remediation_policy_mismatch: high/critical risk or control_score<70 requires remediation_required=true"
        ]
    return []


def build_compliance_schema() -> SchemaSpec:
    """Build the ComplianceAssessment schema used in resilience workload replay."""
    return SchemaSpec(
        name="ComplianceAssessment",
        description="Structured security and compliance intake assessment record.",
        fields=[
            FieldSpec("record_id", "string", pattern=r"^CMP-\d{4}$"),
            FieldSpec("framework", "string", enum=FRAMEWORKS),
            FieldSpec("risk_level", "string", enum=RISK_LEVELS),
            FieldSpec("control_score", "number", min_value=0.0, max_value=100.0),
            FieldSpec("findings_count", "integer", min_value=0, max_value=500),
            FieldSpec("remediation_required", "boolean"),
        ],
        custom_validators=[_validate_compliance_remediation],
    )


@dataclass(frozen=True)
class PolicyProfile:
    """Candidate retry, backoff, jitter, and reflection budget configuration."""

    name: str
    max_attempts: int
    max_reflection_cycles: int
    max_recoveries: int
    base_delay: float
    multiplier: float
    max_delay: float
    jitter: float
    jitter_mode: str = "additive"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PolicyProfile.name must be a non-empty string.")
        object.__setattr__(self, "name", self.name.strip())
        _require_strict_int(self.max_attempts, "max_attempts", min_value=1, max_value=20)
        _require_strict_int(self.max_reflection_cycles, "max_reflection_cycles", min_value=0, max_value=20)
        _require_strict_int(self.max_recoveries, "max_recoveries", min_value=0, max_value=20)
        _require_strict_float(self.base_delay, "base_delay", min_value=0.0, max_value=60.0)
        _require_strict_float(self.multiplier, "multiplier", min_value=0.1, max_value=10.0)
        _require_strict_float(self.max_delay, "max_delay", min_value=0.0, max_value=300.0)
        _require_strict_float(self.jitter, "jitter", min_value=0.0, max_value=60.0)
        if self.jitter_mode not in VALID_JITTER_MODES:
            raise ValueError(
                f"PolicyProfile.jitter_mode must be one of {sorted(VALID_JITTER_MODES)}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "max_attempts": self.max_attempts,
            "max_reflection_cycles": self.max_reflection_cycles,
            "max_recoveries": self.max_recoveries,
            "base_delay": self.base_delay,
            "multiplier": self.multiplier,
            "max_delay": self.max_delay,
            "jitter": self.jitter,
            "jitter_mode": self.jitter_mode,
        }


def default_policy_profiles() -> list[PolicyProfile]:
    """Return five realistic resilience policy tiers spanning baseline to aggressive."""
    return [
        PolicyProfile(
            name="single_pass_baseline",
            max_attempts=1,
            max_reflection_cycles=0,
            max_recoveries=0,
            base_delay=0.0,
            multiplier=1.0,
            max_delay=0.0,
            jitter=0.0,
            jitter_mode="additive",
        ),
        PolicyProfile(
            name="retry_only",
            max_attempts=3,
            max_reflection_cycles=0,
            max_recoveries=0,
            base_delay=0.2,
            multiplier=2.0,
            max_delay=2.0,
            jitter=0.05,
            jitter_mode="additive",
        ),
        PolicyProfile(
            name="reflection_only",
            max_attempts=1,
            max_reflection_cycles=2,
            max_recoveries=0,
            base_delay=0.0,
            multiplier=1.0,
            max_delay=0.0,
            jitter=0.0,
            jitter_mode="additive",
        ),
        PolicyProfile(
            name="balanced_hybrid",
            max_attempts=3,
            max_reflection_cycles=2,
            max_recoveries=1,
            base_delay=0.15,
            multiplier=2.0,
            max_delay=1.5,
            jitter=0.0,  # full jitter samples uniformly in [0, raw] without extra jitter term
            jitter_mode="full",
        ),
        PolicyProfile(
            name="aggressive_recovery",
            max_attempts=5,
            max_reflection_cycles=3,
            max_recoveries=2,
            base_delay=0.6,
            multiplier=2.5,
            max_delay=10.0,
            jitter=0.25,
            jitter_mode="proportional",
        ),
    ]


def _default_candidate_blueprints() -> dict[str, type[Workflow]]:
    """Build realistic production & misconfigured candidate Workflow blueprints."""
    @dataclass(frozen=True)
    class EscalationTicketEvent(Event):
        detail: str

    @dataclass(frozen=True)
    class SinkRetryEvent(Event):
        hop: int

    class BadRecoveryFilterBlueprint(Workflow, validate=False):
        @step
        async def intake(self, ev: StartEvent) -> StopEvent:
            return StopEvent(result=ev.data)

        @catch_error(steps=("nonexistent_extract_step",))
        async def misconfigured_recovery(self, failure: StepFailureEvent) -> StopEvent:
            return StopEvent(result=str(failure.exception))

    class UnhandledEscalationBlueprint(Workflow, validate=False):
        @step
        async def intake(self, ev: StartEvent) -> StopEvent | EscalationTicketEvent:
            if ev.data:
                return StopEvent(result="ok")
            return EscalationTicketEvent(detail="missing_handler")

    class SinkRetryCycleBlueprint(Workflow, validate=False):
        @step
        async def intake(self, ev: StartEvent) -> StopEvent | SinkRetryEvent:
            if ev.data:
                return StopEvent(result="fast")
            return SinkRetryEvent(hop=1)

        @step
        async def trapped_retry(self, ev: SinkRetryEvent) -> SinkRetryEvent:
            return SinkRetryEvent(hop=ev.hop + 1)

    return {
        "incident_triage_workflow": IncidentTriageWorkflow,
        "structured_reflection_workflow": StructuredExtractionWorkflow,
        "bad_recovery_filter_blueprint": BadRecoveryFilterBlueprint,
        "unhandled_escalation_blueprint": UnhandledEscalationBlueprint,
        "sink_retry_cycle_blueprint": SinkRetryCycleBlueprint,
    }


def evaluate_workflow_blueprints(
    blueprints: Mapping[str, type[Workflow] | Workflow] | None = None,
) -> dict[str, Any]:
    """Run static ``validate_workflow_graph()`` readiness checks on candidate workflows."""
    if blueprints is None:
        candidates: dict[str, type[Workflow] | Workflow] = dict(_default_candidate_blueprints())
    else:
        if not isinstance(blueprints, Mapping) or not blueprints:
            raise ValueError("blueprints must be a non-empty mapping of name -> Workflow class/instance.")
        candidates = {}
        for raw_name, target in blueprints.items():
            if not isinstance(raw_name, str) or not raw_name.strip():
                raise ValueError("Every blueprint name must be a non-empty string.")
            norm_name = raw_name.strip()
            if norm_name in candidates:
                raise ValueError(f"Duplicate blueprint name '{norm_name}'.")
            is_wf_cls = isinstance(target, type) and issubclass(target, Workflow)
            is_wf_inst = isinstance(target, Workflow)
            if not (is_wf_cls or is_wf_inst):
                raise ValueError(
                    f"Blueprint '{norm_name}' must be a Workflow subclass or instance, got {target!r}."
                )
            candidates[norm_name] = target

    reports: list[dict[str, Any]] = []
    valid_count = 0
    rejected_count = 0
    for name, target in candidates.items():
        try:
            rep = validate_workflow_graph(target)
            valid_count += 1
            reports.append(
                {
                    "blueprint": name,
                    "valid": True,
                    "step_count": len(rep.step_names),
                    "error_handler_count": len(rep.error_handler_names),
                    "edge_count": len(rep.edges),
                    "error": None,
                }
            )
        except WorkflowValidationError as exc:
            rejected_count += 1
            reports.append(
                {
                    "blueprint": name,
                    "valid": False,
                    "step_count": 0,
                    "error_handler_count": 0,
                    "edge_count": 0,
                    "error": str(exc),
                }
            )

    return {
        "valid_blueprints": valid_count,
        "rejected_blueprints": rejected_count,
        "reports": reports,
    }


def build_fault_workload(count: int = 20, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate compliance extraction jobs with realistic fault mixes."""
    n = _require_strict_int(count, "count", min_value=1, max_value=200)
    s = _require_strict_int(seed, "seed")
    rng = random.Random(s)

    # Period-20 distribution: 40% clean, 50% recoverable faults (transient, schema/custom-validator,
    # combined, and 3-transient burst exercising @catch_error recovery), 10% permanent HTTP 400s.
    fault_templates: tuple[tuple[int, int, bool], ...] = (
        (0, 0, False),  # clean
        (1, 0, False),  # 1 transient burst
        (0, 0, False),  # clean
        (0, 1, False),  # 1 cross-field reflection
        (2, 0, False),  # 2 transient bursts
        (0, 0, False),  # clean
        (0, 2, False),  # 2 reflection cycles (syntax -> cross-field)
        (1, 1, False),  # transient + cross-field reflection
        (0, 0, False),  # clean
        (0, 0, True),   # permanent HTTP 400 (fast-fails in 1 call, 0 backoff, 0 recoveries)
        (0, 0, False),  # clean
        (2, 1, False),  # 2 transient bursts + reflection
        (0, 0, False),  # clean
        (0, 1, False),  # 1 cross-field reflection
        (3, 0, False),  # 3 transient errors -> exhausts max_attempts=3, triggers @catch_error recovery
        (0, 0, False),  # clean
        (1, 1, False),  # transient + reflection
        (0, 1, False),  # 1 cross-field reflection
        (0, 0, False),  # clean
        (0, 0, True),   # permanent HTTP 400 (fast-fails in 1 call, 0 backoff, 0 recoveries)
    )

    jobs: list[dict[str, Any]] = []
    for idx in range(n):
        transient_errors, reflection_faults, is_permanent = fault_templates[idx % len(fault_templates)]
        rec_id = f"CMP-{3000 + idx * 5 + rng.randint(0, 3):04d}"
        framework = FRAMEWORKS[(idx + rng.randint(0, 3)) % len(FRAMEWORKS)]
        risk_level = RISK_LEVELS[(idx + rng.randint(0, 3)) % len(RISK_LEVELS)]
        control_score = round(
            rng.uniform(48.0, 68.0) if risk_level in ("high", "critical") else rng.uniform(72.0, 98.0),
            1,
        )
        findings_count = rng.randint(4, 24) if risk_level in ("high", "critical") else rng.randint(0, 5)
        remediation_required = risk_level in ("high", "critical") or control_score < 70.0

        raw_text = (
            f"Compliance Intake Record\n"
            f"record_id: {rec_id}\n"
            f"framework: {framework}\n"
            f"risk_level: {risk_level}\n"
            f"control_score: {control_score:.1f}\n"
            f"findings_count: {findings_count}\n"
            f"remediation_required: {'true' if remediation_required else 'false'}\n"
        )
        jobs.append(
            {
                "job_id": f"JOB-{idx + 1:03d}",
                "raw_text": raw_text,
                "transient_errors": transient_errors,
                "reflection_faults": reflection_faults,
                "permanent_error": is_permanent,
            }
        )
    return jobs


def _parse_compliance_text(source_text: str) -> dict[str, Any]:
    def _grab(label: str) -> str:
        m = re.search(rf"^{label}\s*:\s*(.+)$", source_text, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else ""

    score_m = re.search(r"-?[0-9]+(?:\.[0-9]+)?", _grab("control_score"))
    find_m = re.search(r"-?[0-9]+", _grab("findings_count"))
    return {
        "record_id": _grab("record_id"),
        "framework": _grab("framework").upper(),
        "risk_level": _grab("risk_level").lower(),
        "control_score": round(float(score_m.group(0)), 1) if score_m else 75.0,
        "findings_count": int(find_m.group(0)) if find_m else 0,
        "remediation_required": _grab("remediation_required").lower() in ("true", "yes", "1"),
    }


class _SimulatedComplianceExtractor:
    """Per-job deterministic offline extractor honoring exact reflection_faults counts."""

    def __init__(
        self,
        *,
        transient_errors: int,
        reflection_faults: int,
        permanent_error: bool,
    ) -> None:
        self._transient_left = transient_errors
        self._reflection_faults = reflection_faults
        self._permanent_error = permanent_error
        self.calls = 0

    def extract(self, request: ExtractionRequest) -> str:
        self.calls += 1
        if self._permanent_error:
            raise PermanentAdapterError("Permanent HTTP 400: unsupported intake document encoding")

        if self._transient_left > 0:
            self._transient_left -= 1
            raise TransientAdapterError(f"Transient HTTP 429 rate limit on call #{self.calls}")

        truth = _parse_compliance_text(request.source_text)

        if self._reflection_faults > 0 and request.attempt <= self._reflection_faults:
            # Verify prior reflection critique was delivered on attempts > 1
            if request.attempt > 1 and not request.validation_errors:
                return request.previous_output or "{}"

            # Final faulted attempt exercises the custom cross-field remediation validator
            if request.attempt == self._reflection_faults:
                bad = copy.deepcopy(truth)
                bad["risk_level"] = "high"
                bad["control_score"] = 58.0
                bad["remediation_required"] = False
                return json.dumps(bad)

            # First faulted attempt on multi-fault jobs emits truncated JSON syntax error
            if request.attempt == 1:
                return (
                    '{"record_id": "'
                    + truth["record_id"]
                    + '", "framework": "'
                    + truth["framework"]
                    + '",'
                )

            # Intermediate faulted attempts (when reflection_faults >= 3) emit enum/range faults
            bad_mid = copy.deepcopy(truth)
            bad_mid["framework"] = f"SOC2-DRAFT-{request.attempt}"
            bad_mid["control_score"] = 100.0 + float(request.attempt * 10)
            return json.dumps(bad_mid)

        # Final clean repair confirms reflection errors were actually supplied
        if self._reflection_faults > 0 and not request.validation_errors:
            return request.previous_output or "{}"

        return json.dumps(truth)


class _JobScopedExtractionWorkflow(StructuredExtractionWorkflow):
    """Shared StructuredExtractionWorkflow dispatching per-job extractors via WorkflowContext."""

    @step
    async def extract(
        self,
        event: StartEvent | ValidationErrorEvent,
        ctx: WorkflowContext,
    ) -> ExtractionDone:
        if isinstance(event, StartEvent):
            source_text = self._resolve_source_text(event)
            ctx.set("source_text", source_text)
            ctx.set("reflection_cycles_used", 0)
            job_extractor = event.get("job_extractor")
            if job_extractor is not None:
                ctx.set("job_extractor", job_extractor)
            attempt = 1
            prompt = build_initial_prompt(source_text, self.schema)
            request = ExtractionRequest(
                source_text=source_text,
                prompt=prompt,
                schema=self.schema,
                attempt=attempt,
                previous_output=None,
                validation_errors=(),
            )
        else:
            source_text = event.source_text or str(ctx.get("source_text", ""))
            attempt = event.attempt + 1
            prompt = event.critique_prompt or build_reflection_prompt(
                source_text=source_text,
                schema=self.schema,
                previous_output=event.raw_output,
                errors=event.errors,
                attempt=attempt,
            )
            request = ExtractionRequest(
                source_text=source_text,
                prompt=prompt,
                schema=self.schema,
                attempt=attempt,
                previous_output=event.raw_output,
                validation_errors=tuple(event.errors),
            )

        active = ctx.get("job_extractor") or self.extractor
        raw_output = active.extract(request)
        if not isinstance(raw_output, str):
            raise TypeError(f"Extractor must return raw JSON str, got {type(raw_output).__name__}.")
        return ExtractionDone(
            raw_output=raw_output,
            attempt=attempt,
            source_text=source_text,
            prompt_used=prompt,
        )


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def _normalize_workload(workload: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(workload, (str, bytes, bytearray, Mapping)):
        raise ValueError("workload must be an iterable of job mappings, not a string or dict.")
    raw_list = list(workload)
    if not raw_list:
        raise ValueError("workload must not be empty.")

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise ValueError(f"workload[{idx}] must be a mapping, got {type(item).__name__}.")
        job_id = item.get("job_id")
        raw_text = item.get("raw_text")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError(f"workload[{idx}].job_id must be a non-empty string.")
        job_id = job_id.strip()
        if job_id in seen_ids:
            raise ValueError(f"Duplicate job_id '{job_id}'.")
        seen_ids.add(job_id)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError(f"workload[{idx}].raw_text must be a non-empty string.")

        t_err = _require_strict_int(
            item.get("transient_errors", 0),
            f"workload[{idx}].transient_errors",
            min_value=0,
            max_value=10,
        )
        r_flt = _require_strict_int(
            item.get("reflection_faults", 0),
            f"workload[{idx}].reflection_faults",
            min_value=0,
            max_value=5,
        )
        perm = item.get("permanent_error", False)
        if not isinstance(perm, bool):
            raise ValueError(f"workload[{idx}].permanent_error must be a bool.")

        normalized.append(
            {
                "job_id": job_id,
                "raw_text": raw_text,
                "transient_errors": t_err,
                "reflection_faults": r_flt,
                "permanent_error": perm,
            }
        )
    return normalized


def _normalize_profiles(profiles: Iterable[PolicyProfile]) -> list[PolicyProfile]:
    if isinstance(profiles, (str, bytes, bytearray, Mapping)):
        raise ValueError("profiles must be an iterable of PolicyProfile instances.")
    items = list(profiles)
    if not items:
        raise ValueError("profiles must not be empty.")
    seen: set[str] = set()
    out: list[PolicyProfile] = []
    for idx, prof in enumerate(items):
        if not isinstance(prof, PolicyProfile):
            raise ValueError(f"profiles[{idx}] must be a PolicyProfile, got {type(prof).__name__}.")
        norm_name = prof.name.strip()
        if norm_name in seen:
            raise ValueError(f"Duplicate PolicyProfile name '{norm_name}'.")
        seen.add(norm_name)
        out.append(prof)
    return out


async def _evaluate_policy_async(
    jobs: list[dict[str, Any]],
    profile: PolicyProfile,
    *,
    schema: SchemaSpec,
    seed: int,
) -> dict[str, Any]:
    computed_max_steps = max(40, 4 + 2 * (profile.max_reflection_cycles + profile.max_recoveries + 1))
    policy = RetryPolicy(
        exception_types=TRANSIENT_RECOVERY_EXCEPTIONS,
        max_attempts=profile.max_attempts,
        base_delay=profile.base_delay,
        multiplier=profile.multiplier,
        max_delay=profile.max_delay,
        jitter=profile.jitter,
        jitter_mode=profile.jitter_mode,
        jitter_seed=seed,
        sleep_fn=lambda _d: None,
    )
    # Single shared workflow instance per policy, scoped so PermanentAdapterError fast-fails
    wf = _JobScopedExtractionWorkflow(
        schema=schema,
        extractor=_SimulatedComplianceExtractor(
            transient_errors=0, reflection_faults=0, permanent_error=False
        ),
        max_reflection_cycles=profile.max_reflection_cycles,
        retry_policy=policy,
        max_recoveries=profile.max_recoveries,
        max_steps=computed_max_steps,
        sleep_fn=lambda _d: None,
        recovery_exception_types=TRANSIENT_RECOVERY_EXCEPTIONS,
    )

    async def _run_job(job: dict[str, Any]) -> dict[str, Any]:
        extractor = _SimulatedComplianceExtractor(
            transient_errors=job["transient_errors"],
            reflection_faults=job["reflection_faults"],
            permanent_error=job["permanent_error"],
        )
        try:
            outcome = await wf.run(text=job["raw_text"], job_extractor=extractor)
            tr = outcome.trace
            return {
                "status": "succeeded",
                "calls": extractor.calls,
                "backoff_s": tr.total_backoff_seconds,
                "reflections": tr.reflection_cycles,
                "recoveries": tr.recoveries_used,
                "permanent": job["permanent_error"],
            }
        except PermanentAdapterError:
            tr = wf.last_trace
            return {
                "status": "permanent_failed",
                "calls": extractor.calls,
                "backoff_s": 0.0,
                "reflections": 0,
                "recoveries": 0,
                "permanent": True,
            }
        except WorkflowBudgetExceeded as exc:
            tr = exc.trace
            backoff_s = tr.total_backoff_seconds if tr is not None else 0.0
            reflections = tr.reflection_cycles if tr is not None else 0
            recoveries = tr.recoveries_used if tr is not None else 0
            return {
                "status": "budget_exceeded",
                "calls": extractor.calls,
                "backoff_s": backoff_s,
                "reflections": reflections,
                "recoveries": recoveries,
                "permanent": job["permanent_error"],
            }

    results = list(await asyncio.gather(*(_run_job(j) for j in jobs)))
    total = len(jobs)
    succeeded = sum(1 for r in results if r["status"] == "succeeded")
    budget_exceeded = sum(1 for r in results if r["status"] == "budget_exceeded")
    permanent_failed = sum(1 for r in results if r["status"] == "permanent_failed")
    permanent_rows = [r for r in results if r["permanent"]]
    permanent_fast_fail_verified = all(
        r["status"] == "permanent_failed"
        and r["calls"] == 1
        and r["recoveries"] == 0
        and r["backoff_s"] == 0.0
        for r in permanent_rows
    )
    recoverable_total = sum(1 for j in jobs if not j["permanent_error"])
    backoffs = sorted(float(r["backoff_s"]) for r in results)

    return {
        "policy": profile.name,
        "config": profile.to_dict(),
        "corpus_size": total,
        "succeeded_count": succeeded,
        "budget_exceeded_count": budget_exceeded,
        "permanent_failures_count": permanent_failed,
        "permanent_fast_fail_verified": permanent_fast_fail_verified,
        "permanent_zero_backoff_verified": permanent_fast_fail_verified,
        "success_rate": round(succeeded / total, 4),
        "recoverable_success_rate": (
            round(succeeded / recoverable_total, 4) if recoverable_total > 0 else 0.0
        ),
        "mean_extractor_calls": round(sum(r["calls"] for r in results) / total, 3),
        "p50_backoff_s": round(_percentile(backoffs, 0.50), 6),
        "p95_backoff_s": round(_percentile(backoffs, 0.95), 6),
        "total_reflection_cycles": sum(r["reflections"] for r in results),
        "total_recoveries_used": sum(r["recoveries"] for r in results),
    }


async def evaluate_single_policy_async(
    workload: Iterable[Mapping[str, Any]],
    profile: PolicyProfile,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Async single-policy evaluator reusable on an existing event loop."""
    jobs = _normalize_workload(workload)
    if not isinstance(profile, PolicyProfile):
        raise ValueError("profile must be a PolicyProfile instance.")
    seed_val = _require_strict_int(seed, "seed")
    schema = build_compliance_schema()
    return await _evaluate_policy_async(jobs, profile, schema=schema, seed=seed_val)


def evaluate_single_policy(
    workload: Iterable[Mapping[str, Any]],
    profile: PolicyProfile,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Synchronously evaluate one PolicyProfile over a workload."""
    return asyncio.run(evaluate_single_policy_async(workload, profile, seed=seed))


async def plan_resilience_policy_async(
    workload: Iterable[Mapping[str, Any]] | None = None,
    *,
    profiles: Iterable[PolicyProfile] | None = None,
    blueprints: Mapping[str, type[Workflow] | Workflow] | None = None,
    include_topology_gate: bool = True,
    min_success_rate: float = 0.80,
    max_p95_backoff_s: float = 2.0,
    max_avg_calls_per_doc: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Async resilience policy planner reusable on an existing event loop."""
    min_sr = _require_strict_float(min_success_rate, "min_success_rate", min_value=0.0, max_value=1.0)
    max_p95 = _require_strict_float(max_p95_backoff_s, "max_p95_backoff_s", min_value=0.0, max_value=600.0)
    max_calls = _require_strict_float(max_avg_calls_per_doc, "max_avg_calls_per_doc", min_value=1.0, max_value=100.0)
    seed_val = _require_strict_int(seed, "seed")
    if not isinstance(include_topology_gate, bool):
        raise ValueError("include_topology_gate must be a bool.")

    jobs = build_fault_workload(count=20, seed=seed_val) if workload is None else _normalize_workload(workload)
    cand_profiles = default_policy_profiles() if profiles is None else _normalize_profiles(profiles)
    schema = build_compliance_schema()

    topology_gate = (
        evaluate_workflow_blueprints(blueprints)
        if include_topology_gate
        else {"valid_blueprints": 0, "rejected_blueprints": 0, "reports": []}
    )

    evaluations: list[dict[str, Any]] = []
    for prof in cand_profiles:
        res = await _evaluate_policy_async(jobs, prof, schema=schema, seed=seed_val)
        res["meets_sla"] = (
            res["success_rate"] >= min_sr
            and res["p95_backoff_s"] <= max_p95
            and res["mean_extractor_calls"] <= max_calls
        )
        evaluations.append(res)

    compliant = [ev for ev in evaluations if ev["meets_sla"]]

    def _rank_key(ev: dict[str, Any]) -> tuple[float, float, float, str]:
        return (
            -ev["success_rate"],
            ev["mean_extractor_calls"],
            ev["p95_backoff_s"],
            ev["policy"],
        )

    compliant_sorted = sorted(compliant, key=_rank_key)
    all_sorted = sorted(evaluations, key=_rank_key)

    recommended = compliant_sorted[0] if compliant_sorted else None
    best_available = all_sorted[0]
    baseline_eval = next(
        (ev for ev in evaluations if ev["policy"] == "single_pass_baseline"),
        evaluations[0],
    )
    selected = recommended if recommended is not None else best_available

    metrics = {
        "corpus_size": len(jobs),
        "candidate_policies_evaluated": len(evaluations),
        "valid_blueprints": topology_gate["valid_blueprints"],
        "rejected_blueprints": topology_gate["rejected_blueprints"],
        "sla_satisfied": recommended is not None,
        "recommended_policy": recommended["policy"] if recommended is not None else None,
        "best_available_policy": best_available["policy"],
        "baseline_success_rate": baseline_eval["success_rate"],
        "recommended_success_rate": selected["success_rate"],
        "success_rate_gain_pct": round(
            (selected["success_rate"] - baseline_eval["success_rate"]) * 100.0, 2
        ),
        "recommended_p95_backoff_s": selected["p95_backoff_s"],
        "recommended_mean_calls": selected["mean_extractor_calls"],
        "recommended_recoveries_used": selected["total_recoveries_used"],
        "budget_exceeded_events": selected["budget_exceeded_count"],
        "permanent_errors_fast_failed": selected["permanent_failures_count"],
        "permanent_fast_fail_verified": all(
            ev["permanent_fast_fail_verified"] for ev in evaluations
        ),
        "permanent_zero_backoff_verified": all(
            ev["permanent_zero_backoff_verified"] for ev in evaluations
        ),
    }

    return {
        "metrics": metrics,
        "sla_targets": {
            "min_success_rate": min_sr,
            "max_p95_backoff_s": max_p95,
            "max_avg_calls_per_doc": max_calls,
        },
        "topology_gate": topology_gate,
        "policy_evaluations": evaluations,
    }


def plan_resilience_policy(
    workload: Iterable[Mapping[str, Any]] | None = None,
    *,
    profiles: Iterable[PolicyProfile] | None = None,
    blueprints: Mapping[str, type[Workflow] | Workflow] | None = None,
    include_topology_gate: bool = True,
    min_success_rate: float = 0.80,
    max_p95_backoff_s: float = 2.0,
    max_avg_calls_per_doc: float = 3.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Gate workflow topologies and pick the SLA-optimal resilience policy on a fault workload."""
    return asyncio.run(
        plan_resilience_policy_async(
            workload,
            profiles=profiles,
            blueprints=blueprints,
            include_topology_gate=include_topology_gate,
            min_success_rate=min_success_rate,
            max_p95_backoff_s=max_p95_backoff_s,
            max_avg_calls_per_doc=max_avg_calls_per_doc,
            seed=seed,
        )
    )


def run_use_case(seed: int = 42) -> dict[str, Any]:
    """Standard entrypoint for `python -m use_cases`."""
    seed_val = _require_strict_int(seed, "seed")
    workload = build_fault_workload(count=20, seed=seed_val)
    outcome = plan_resilience_policy(workload, seed=seed_val)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": outcome["metrics"],
        "result": {
            "sla_targets": outcome["sla_targets"],
            "topology_gate": outcome["topology_gate"],
            "policy_evaluations": outcome["policy_evaluations"],
        },
    }
