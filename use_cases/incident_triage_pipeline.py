"""Practical Use Case 2: Multi-Stage Event-Driven Incident Triage & Escalation Workflow.

Directly subclasses ``Workflow`` with custom typed ``Event`` dataclasses, static graph
validation, two distinct reflection cycles (schema validation including sev1 custom
consistency checks + SRE escalation policy audit), per-step ``RetryPolicy`` backoff on
service-catalog lookups, a scoped ``@catch_error`` degraded-catalog fallback, pluggable
extractor/catalog hooks, and genuine interleaved ``asyncio.gather`` concurrency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
import copy
from dataclasses import dataclass
import inspect
import json
import math
import random
import re
from typing import Any

from reflection_workflow import (
    Event,
    FieldSpec,
    RetryPolicy,
    SchemaSpec,
    SchemaValidator,
    StartEvent,
    StepFailureEvent,
    StopEvent,
    TransientAdapterError,
    Workflow,
    WorkflowBudgetExceeded,
    WorkflowContext,
    catch_error,
    step,
)

SLUG = "incident_triage_pipeline"
TITLE = "Multi-Stage Event-Driven Incident Triage and Escalation Workflow"
SUMMARY = (
    "Subclasses Workflow with typed Event contracts, static graph validation, "
    "dual schema/policy reflection loops, per-step catalog retries, and "
    "@catch_error degraded fallback."
)

SEVERITIES: tuple[str, ...] = ("sev1", "sev2", "sev3", "sev4")
REGIONS: tuple[str, ...] = ("us-east-1", "us-west-2", "eu-central-1", "ap-south-1")
SLA_LIMITS_MINUTES: dict[str, int] = {
    "sev1": 15,
    "sev2": 30,
    "sev3": 120,
    "sev4": 480,
}
SERVICE_CATALOG: dict[str, dict[str, str]] = {
    "payments-api": {"owner_team": "payments-core", "default_channel": "#payments-ops"},
    "auth-gateway": {"owner_team": "identity-sec", "default_channel": "#identity-ops"},
    "checkout-edge": {"owner_team": "commerce-edge", "default_channel": "#commerce-ops"},
    "search-indexer": {"owner_team": "discovery-platform", "default_channel": "#search-ops"},
    "billing-ledger": {"owner_team": "finops-eng", "default_channel": "#billing-ops"},
}
VALID_ALERT_FAULTS: frozenset[str] = frozenset(
    {
        "clean",
        "schema_fault",
        "sev1_justification_fault",
        "transient_catalog_retry",
        "catalog_outage_fallback",
        "stale_policy_routing",
        "combined_schema_and_policy",
        "unrecoverable_schema",
    }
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


def _validate_incident_severity_consistency(obj: dict[str, Any]) -> list[str]:
    if obj["severity"] == "sev1" and not obj["customer_impact"] and float(obj["error_rate_pct"]) < 5.0:
        return [
            "sev1_justification_required: sev1 incidents must have customer_impact=true or error_rate_pct>=5.0"
        ]
    return []


def build_incident_schema() -> SchemaSpec:
    """Build the IncidentReport schema enforced at the extraction boundary."""
    return SchemaSpec(
        name="IncidentReport",
        description="Structured production incident ticket extracted from alert digests.",
        fields=[
            FieldSpec("incident_id", "string", pattern=r"^INC-\d{4}$"),
            FieldSpec("service", "string", enum=tuple(sorted(SERVICE_CATALOG))),
            FieldSpec("severity", "string", enum=SEVERITIES),
            FieldSpec("error_rate_pct", "number", min_value=0.0, max_value=100.0),
            FieldSpec("customer_impact", "boolean"),
            FieldSpec("runbook_id", "string", pattern=r"^RB-\d{3}$"),
            FieldSpec(
                "affected_regions",
                "array",
                min_items=1,
                max_items=4,
                unique_items=True,
                items=FieldSpec("region", "string", enum=REGIONS),
            ),
        ],
        custom_validators=[_validate_incident_severity_consistency],
    )


@dataclass(frozen=True)
class IncidentExtractedEvent(Event):
    """Raw structured incident candidate emitted by extract_incident."""

    alert_id: str
    raw_output: str
    attempt: int
    source_text: str


@dataclass(frozen=True)
class IncidentSchemaErrorEvent(Event):
    """Schema critique event routed back to extract_incident."""

    alert_id: str
    errors: tuple[str, ...]
    raw_output: str
    attempt: int
    source_text: str
    is_reflection_error: bool = True


@dataclass(frozen=True)
class IncidentValidatedEvent(Event):
    """Schema-verified incident payload ready for service catalog enrichment."""

    alert_id: str
    incident: dict[str, Any]


@dataclass(frozen=True)
class IncidentEnrichedEvent(Event):
    """Enriched incident with ownership and escalation proposal awaiting policy audit."""

    alert_id: str
    incident: dict[str, Any]
    owner_team: str
    escalation_channel: str
    page_oncall: bool
    sla_minutes: int
    degraded_lookup: bool
    policy_attempt: int


@dataclass(frozen=True)
class PolicyCorrectionEvent(Event):
    """Policy audit critique routed back to enrich_and_route for escalation repair."""

    alert_id: str
    incident: dict[str, Any]
    owner_team: str
    escalation_channel: str
    page_oncall: bool
    sla_minutes: int
    degraded_lookup: bool
    errors: tuple[str, ...]
    policy_attempt: int
    is_reflection_error: bool = True


def _parse_alert_text(raw_text: str) -> dict[str, Any]:
    def _grab(label: str) -> str:
        m = re.search(rf"^{label}\s*:\s*(.+)$", raw_text, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else ""

    inc_id = _grab("incident_id")
    service = _grab("service").lower()
    severity = _grab("severity").lower()
    err_m = re.search(r"-?[0-9]+(?:\.[0-9]+)?", _grab("error_rate_pct"))
    error_rate_pct = round(float(err_m.group(0)), 2) if err_m else 0.0
    impact_str = _grab("customer_impact").lower()
    customer_impact = impact_str in ("true", "yes", "1")
    runbook_id = _grab("runbook_id").upper()
    regions_raw = _grab("affected_regions")
    regions = [tok.strip() for tok in regions_raw.split(",") if tok.strip()]

    return {
        "incident_id": inc_id,
        "service": service,
        "severity": severity,
        "error_rate_pct": error_rate_pct,
        "customer_impact": customer_impact,
        "runbook_id": runbook_id,
        "affected_regions": regions,
    }


def _evaluate_escalation_policy(
    incident: dict[str, Any],
    *,
    escalation_channel: str,
    page_oncall: bool,
    sla_minutes: int,
) -> list[str]:
    """Check deterministic SRE escalation invariants for an enriched incident."""
    errors: list[str] = []
    sev = incident["severity"]
    impact = bool(incident["customer_impact"])
    max_sla = SLA_LIMITS_MINUTES[sev]

    if sla_minutes > max_sla:
        errors.append(f"sla_violation: {sev} requires sla_minutes<={max_sla}, got {sla_minutes}")
    if sev == "sev1":
        if not page_oncall:
            errors.append("paging_violation: sev1 requires page_oncall=true")
        if escalation_channel != "#sev1-war-room":
            errors.append(
                f"channel_violation: sev1 requires #sev1-war-room, got {escalation_channel}"
            )
    elif sev == "sev2" and impact:
        if not page_oncall:
            errors.append("paging_violation: customer-impacting sev2 requires page_oncall=true")
        if escalation_channel not in ("#sev1-war-room", "#oncall-escalations"):
            errors.append(
                f"channel_violation: customer-impacting sev2 requires #oncall-escalations, got {escalation_channel}"
            )
    return errors


async def _async_virtual_sleep(_delay: float) -> None:
    """Zero-wait cooperative yield modeling async retry backoff on an event loop."""
    await asyncio.sleep(0)


class IncidentTriageWorkflow(Workflow):
    """Custom multi-stage cyclical Workflow for SRE incident extraction, enrichment, and routing."""

    def __init__(
        self,
        *,
        max_schema_reflections: int = 2,
        max_policy_reflections: int = 2,
        catalog_retry_policy: RetryPolicy | None = None,
        max_recoveries: int = 1,
        max_steps: int | None = None,
        sleep_fn: Any = None,
        extractor_fn: Callable[[str, int, str | None, tuple[str, ...], str], Any] | None = None,
        catalog_lookup_fn: Callable[[str, dict[str, Any], WorkflowContext], Any] | None = None,
        yield_on_io: bool = True,
    ) -> None:
        self.max_schema_reflections = _require_strict_int(
            max_schema_reflections, "max_schema_reflections", min_value=0, max_value=20
        )
        self.max_policy_reflections = _require_strict_int(
            max_policy_reflections, "max_policy_reflections", min_value=0, max_value=20
        )
        rec_limit = _require_strict_int(max_recoveries, "max_recoveries", min_value=0, max_value=20)
        if not isinstance(yield_on_io, bool):
            raise ValueError("yield_on_io must be a bool.")
        if extractor_fn is not None and not callable(extractor_fn):
            raise ValueError("extractor_fn must be callable or None.")
        if catalog_lookup_fn is not None and not callable(catalog_lookup_fn):
            raise ValueError("catalog_lookup_fn must be callable or None.")

        self.schema = build_incident_schema()
        self.validator = SchemaValidator(self.schema)
        self._extractor_fn = extractor_fn
        self._catalog_lookup_fn = catalog_lookup_fn
        self.yield_on_io = yield_on_io

        computed_steps = (
            _require_strict_int(max_steps, "max_steps", min_value=1, max_value=500)
            if max_steps is not None
            else max(40, 6 + 2 * (self.max_schema_reflections + self.max_policy_reflections + rec_limit + 1))
        )
        retry_pol = catalog_retry_policy or RetryPolicy(
            exception_types=(TransientAdapterError, TimeoutError),
            max_attempts=3,
            base_delay=0.15,
            multiplier=2.0,
            max_delay=3.0,
            jitter=0.05,
            jitter_mode="additive",
            jitter_seed=42,
        )
        default_sleep = _async_virtual_sleep if yield_on_io else (lambda _d: None)
        super().__init__(
            max_steps=computed_steps,
            max_recoveries=rec_limit,
            sleep_fn=sleep_fn or default_sleep,
            step_retry_policies={"enrich_and_route": retry_pol},
        )

    @step
    async def extract_incident(
        self,
        event: StartEvent | IncidentSchemaErrorEvent,
        ctx: WorkflowContext,
    ) -> IncidentExtractedEvent:
        """Extract structured JSON incident report and repair schema errors via reflection."""
        if isinstance(event, StartEvent):
            alert_id = str(event.get("alert_id", ""))
            source_text = str(event.get("raw_text", ""))
            fault_mode = str(event.get("fault_mode", "clean"))
            ctx.set("alert_id", alert_id)
            ctx.set("source_text", source_text)
            ctx.set("fault_mode", fault_mode)
            ctx.set("schema_reflections", 0)
            ctx.set("policy_reflections", 0)
            ctx.set("catalog_transient_left", 2 if fault_mode == "transient_catalog_retry" else 0)
            attempt = 1
            prior_output: str | None = None
            prior_errors: tuple[str, ...] = ()
        else:
            alert_id = event.alert_id
            source_text = event.source_text
            fault_mode = str(ctx.get("fault_mode", "clean"))
            attempt = event.attempt + 1
            prior_output = event.raw_output
            prior_errors = event.errors

        if self.yield_on_io:
            # Cooperative yield modeling async extraction RPC so concurrent runs interleave
            await asyncio.sleep(0)

        if self._extractor_fn is not None:
            outcome = self._extractor_fn(source_text, attempt, prior_output, prior_errors, fault_mode)
            raw_output = await outcome if inspect.isawaitable(outcome) else outcome
        else:
            truth = _parse_alert_text(source_text)
            if attempt == 1:
                raw_output = self._initial_extraction(truth, fault_mode)
            else:
                raw_output = self._repair_extraction(
                    truth, prior_output or "", prior_errors, fault_mode
                )

        # Read alert_id back from per-run context to ensure context isolation integrity
        ctx_alert_id = str(ctx.get("alert_id", alert_id))
        return IncidentExtractedEvent(
            alert_id=ctx_alert_id,
            raw_output=raw_output,
            attempt=attempt,
            source_text=source_text,
        )

    @staticmethod
    def _initial_extraction(truth: dict[str, Any], fault_mode: str) -> str:
        if fault_mode == "unrecoverable_schema":
            return json.dumps(
                {
                    "incident_id": "BAD-ID",
                    "service": "unknown-svc",
                    "severity": "p0",
                    "error_rate_pct": 145.0,
                    "customer_impact": "yes",
                    "runbook_id": "NONE",
                    "affected_regions": [],
                }
            )
        if fault_mode == "sev1_justification_fault":
            # Schema types/enums/bounds are valid, but custom cross-field validator catches unjustified sev1
            bad = copy.deepcopy(truth)
            bad["severity"] = "sev1"
            bad["customer_impact"] = False
            bad["error_rate_pct"] = 1.2
            return json.dumps(bad)
        if fault_mode in ("schema_fault", "combined_schema_and_policy"):
            bad = copy.deepcopy(truth)
            bad["severity"] = "critical"  # invalid enum, should be sev1..sev4
            bad["error_rate_pct"] = 125.0  # exceeds max_value 100.0
            bad["customer_impact"] = "true" if truth["customer_impact"] else "false"
            if bad["affected_regions"]:
                bad["affected_regions"] = [bad["affected_regions"][0], bad["affected_regions"][0]]
            return json.dumps(bad)
        return json.dumps(truth)

    @staticmethod
    def _repair_extraction(
        truth: dict[str, Any],
        previous_output: str,
        errors: tuple[str, ...],
        fault_mode: str,
    ) -> str:
        if fault_mode == "unrecoverable_schema":
            return previous_output
        joined = "\n".join(errors)
        try:
            parsed = json.loads(previous_output)
            draft = parsed if isinstance(parsed, dict) else copy.deepcopy(truth)
        except Exception:
            return json.dumps(truth)

        if "$.severity" in joined:
            draft["severity"] = truth["severity"]
        if "$.error_rate_pct" in joined:
            draft["error_rate_pct"] = truth["error_rate_pct"]
        if "$.customer_impact" in joined:
            draft["customer_impact"] = truth["customer_impact"]
        if "$.affected_regions" in joined:
            draft["affected_regions"] = list(truth["affected_regions"])
        if "sev1_justification_required" in joined:
            draft["customer_impact"] = truth["customer_impact"]
            draft["error_rate_pct"] = truth["error_rate_pct"]
        return json.dumps(draft)

    @step
    async def validate_incident(
        self,
        event: IncidentExtractedEvent,
        ctx: WorkflowContext,
    ) -> IncidentValidatedEvent | IncidentSchemaErrorEvent:
        """Validate candidate JSON against IncidentReport schema or trigger schema reflection."""
        outcome = self.validator.validate_json(event.raw_output)
        if outcome.is_valid and outcome.data is not None:
            return IncidentValidatedEvent(
                alert_id=event.alert_id,
                incident=copy.deepcopy(outcome.data),
            )

        used = int(ctx.get("schema_reflections", 0)) + 1
        if used > self.max_schema_reflections:
            raise WorkflowBudgetExceeded(
                f"Exceeded max_schema_reflections ({self.max_schema_reflections}) for {event.alert_id}: "
                + "; ".join(outcome.errors),
                budget_type="max_reflection_cycles",
                limit=self.max_schema_reflections,
                actual=used,
                step_name="validate_incident",
                last_event=event,
                trace=ctx.trace,
            )

        ctx.set("schema_reflections", used)
        return IncidentSchemaErrorEvent(
            alert_id=event.alert_id,
            errors=tuple(outcome.errors),
            raw_output=event.raw_output,
            attempt=event.attempt,
            source_text=event.source_text,
        )

    @step
    async def enrich_and_route(
        self,
        event: IncidentValidatedEvent | PolicyCorrectionEvent,
        ctx: WorkflowContext,
    ) -> IncidentEnrichedEvent:
        """Enrich incident from service catalog (with RetryPolicy) and apply policy feedback."""
        if self.yield_on_io:
            # Cooperative yield modeling async service-catalog RPC
            await asyncio.sleep(0)

        fault_mode = str(ctx.get("fault_mode", "clean"))

        if isinstance(event, IncidentValidatedEvent):
            incident = copy.deepcopy(event.incident)
            if self._catalog_lookup_fn is not None:
                looked = self._catalog_lookup_fn(incident["service"], incident, ctx)
                svc_meta = await looked if inspect.isawaitable(looked) else looked
            else:
                if fault_mode == "catalog_outage_fallback":
                    raise TransientAdapterError("Service catalog HTTP 503 outage")
                transient_left = int(ctx.get("catalog_transient_left", 0))
                if transient_left > 0:
                    ctx.set("catalog_transient_left", transient_left - 1)
                    raise TransientAdapterError("Service catalog read timeout")
                svc_meta = SERVICE_CATALOG[incident["service"]]

            sev = incident["severity"]
            if fault_mode in ("stale_policy_routing", "combined_schema_and_policy"):
                channel = "#ops-digest"
                page_oncall = False
                sla_minutes = 240
            else:
                channel, page_oncall, sla_minutes = self._compliant_route(
                    sev,
                    bool(incident["customer_impact"]),
                    svc_meta["default_channel"],
                )
            return IncidentEnrichedEvent(
                alert_id=event.alert_id,
                incident=incident,
                owner_team=svc_meta["owner_team"],
                escalation_channel=channel,
                page_oncall=page_oncall,
                sla_minutes=sla_minutes,
                degraded_lookup=False,
                policy_attempt=1,
            )

        # PolicyCorrectionEvent: inspect policy audit diagnostics and repair routing
        incident = copy.deepcopy(event.incident)
        sev = incident["severity"]
        joined = "\n".join(event.errors)
        channel = event.escalation_channel
        page_oncall = event.page_oncall
        sla_minutes = event.sla_minutes

        if "sla_violation" in joined:
            sla_minutes = SLA_LIMITS_MINUTES[sev]
        if "paging_violation" in joined:
            page_oncall = True
        if "channel_violation" in joined:
            channel = "#sev1-war-room" if sev == "sev1" else "#oncall-escalations"

        return IncidentEnrichedEvent(
            alert_id=event.alert_id,
            incident=incident,
            owner_team=event.owner_team,
            escalation_channel=channel,
            page_oncall=page_oncall,
            sla_minutes=sla_minutes,
            degraded_lookup=event.degraded_lookup,
            policy_attempt=event.policy_attempt + 1,
        )

    @catch_error(steps=("enrich_and_route",), exception_types=(TransientAdapterError, TimeoutError))
    async def fallback_static_catalog(
        self,
        failure: StepFailureEvent,
        ctx: WorkflowContext,
    ) -> IncidentEnrichedEvent:
        """Degraded fallback when service-catalog retries exhaust within max_recoveries."""
        src = failure.source_event
        assert isinstance(src, (IncidentValidatedEvent, PolicyCorrectionEvent))
        incident = copy.deepcopy(src.incident)
        sev = incident["severity"]
        channel, page_oncall, sla_minutes = self._compliant_route(
            sev,
            bool(incident["customer_impact"]),
            "#sre-fallback-triage",
        )
        return IncidentEnrichedEvent(
            alert_id=src.alert_id,
            incident=incident,
            owner_team="sre-oncall-fallback",
            escalation_channel=channel,
            page_oncall=page_oncall,
            sla_minutes=sla_minutes,
            degraded_lookup=True,
            policy_attempt=1,
        )

    @step
    async def audit_escalation_policy(
        self,
        event: IncidentEnrichedEvent,
        ctx: WorkflowContext,
    ) -> StopEvent | PolicyCorrectionEvent:
        """Audit SRE escalation invariants and emit StopEvent or PolicyCorrectionEvent."""
        policy_errors = _evaluate_escalation_policy(
            event.incident,
            escalation_channel=event.escalation_channel,
            page_oncall=event.page_oncall,
            sla_minutes=event.sla_minutes,
        )
        if not policy_errors:
            ticket = {
                "alert_id": event.alert_id,
                "incident_id": event.incident["incident_id"],
                "service": event.incident["service"],
                "severity": event.incident["severity"],
                "customer_impact": event.incident["customer_impact"],
                "error_rate_pct": event.incident["error_rate_pct"],
                "affected_regions": list(event.incident["affected_regions"]),
                "runbook_id": event.incident["runbook_id"],
                "owner_team": event.owner_team,
                "escalation_channel": event.escalation_channel,
                "page_oncall": event.page_oncall,
                "sla_minutes": event.sla_minutes,
                "degraded_lookup": event.degraded_lookup,
                "sla_compliant": True,
            }
            return StopEvent(result=ticket, policy_attempt=event.policy_attempt)

        used = int(ctx.get("policy_reflections", 0)) + 1
        if used > self.max_policy_reflections:
            raise WorkflowBudgetExceeded(
                f"Exceeded max_policy_reflections ({self.max_policy_reflections}) for {event.alert_id}: "
                + "; ".join(policy_errors),
                budget_type="max_reflection_cycles",
                limit=self.max_policy_reflections,
                actual=used,
                step_name="audit_escalation_policy",
                last_event=event,
                trace=ctx.trace,
            )

        ctx.set("policy_reflections", used)
        return PolicyCorrectionEvent(
            alert_id=event.alert_id,
            incident=copy.deepcopy(event.incident),
            owner_team=event.owner_team,
            escalation_channel=event.escalation_channel,
            page_oncall=event.page_oncall,
            sla_minutes=event.sla_minutes,
            degraded_lookup=event.degraded_lookup,
            errors=tuple(policy_errors),
            policy_attempt=event.policy_attempt,
        )

    @staticmethod
    def _compliant_route(
        severity: str,
        customer_impact: bool,
        default_channel: str,
    ) -> tuple[str, bool, int]:
        sla_minutes = SLA_LIMITS_MINUTES[severity]
        if severity == "sev1":
            return "#sev1-war-room", True, sla_minutes
        if severity == "sev2" and customer_impact:
            return "#oncall-escalations", True, sla_minutes
        return default_channel, False, sla_minutes


_ALERT_FAULT_CYCLE: tuple[str, ...] = (
    "clean",
    "schema_fault",
    "clean",
    "transient_catalog_retry",
    "catalog_outage_fallback",
    "clean",
    "stale_policy_routing",
    "combined_schema_and_policy",
    "clean",
    "sev1_justification_fault",
    "clean",
    "unrecoverable_schema",
)


def build_sample_incidents(count: int = 12, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate a realistic batch of SRE alert digests."""
    n = _require_strict_int(count, "count", min_value=1, max_value=200)
    s = _require_strict_int(seed, "seed")
    rng = random.Random(s)
    services = sorted(SERVICE_CATALOG)

    alerts: list[dict[str, Any]] = []
    for idx in range(n):
        fault_mode = _ALERT_FAULT_CYCLE[idx % len(_ALERT_FAULT_CYCLE)]
        inc_num = 5000 + idx * 11 + rng.randint(0, 7)
        service = services[(idx + rng.randint(0, len(services) - 1)) % len(services)]
        if fault_mode == "sev1_justification_fault":
            severity = "sev1"
            customer_impact = True
            error_rate = round(rng.uniform(14.0, 48.0), 2)
        elif fault_mode in ("stale_policy_routing", "combined_schema_and_policy"):
            severity = "sev1" if idx % 2 == 0 else "sev2"
            customer_impact = True
            error_rate = round(rng.uniform(8.5, 42.0), 2)
        else:
            severity = SEVERITIES[idx % len(SEVERITIES)]
            customer_impact = severity in ("sev1", "sev2") or rng.random() < 0.35
            error_rate = round(
                rng.uniform(12.0, 55.0) if severity == "sev1" else rng.uniform(0.4, 18.0),
                2,
            )
        reg_count = 1 + (idx % 3)
        chosen_regions = rng.sample(list(REGIONS), reg_count)
        runbook = f"RB-{100 + (idx * 13) % 850:03d}"

        raw_text = (
            f"SRE Alert Digest\n"
            f"incident_id: INC-{inc_num:04d}\n"
            f"service: {service}\n"
            f"severity: {severity}\n"
            f"error_rate_pct: {error_rate:.2f}%\n"
            f"customer_impact: {'true' if customer_impact else 'false'}\n"
            f"runbook_id: {runbook}\n"
            f"affected_regions: {', '.join(chosen_regions)}\n"
        )
        alerts.append(
            {
                "alert_id": f"ALRT-{idx + 1:03d}",
                "raw_text": raw_text,
                "fault_mode": fault_mode,
            }
        )
    return alerts


def _normalize_alerts(alerts: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    if isinstance(alerts, (str, bytes, bytearray, Mapping)):
        raise ValueError("alerts must be an iterable of alert mappings, not a string or dict.")
    raw_list = list(alerts)
    if not raw_list:
        raise ValueError("alerts collection must not be empty.")

    normalized: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise ValueError(f"alerts[{idx}] must be a mapping, got {type(item).__name__}.")
        alert_id = item.get("alert_id")
        raw_text = item.get("raw_text")
        fault_mode = item.get("fault_mode", "clean")
        if not isinstance(alert_id, str) or not alert_id.strip():
            raise ValueError(f"alerts[{idx}].alert_id must be a non-empty string.")
        alert_id = alert_id.strip()
        if alert_id in seen_ids:
            raise ValueError(f"Duplicate alert_id '{alert_id}'.")
        seen_ids.add(alert_id)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError(f"alerts[{idx}].raw_text must be a non-empty string.")
        if not isinstance(fault_mode, str) or fault_mode not in VALID_ALERT_FAULTS:
            raise ValueError(
                f"alerts[{idx}].fault_mode '{fault_mode}' must be one of {sorted(VALID_ALERT_FAULTS)}."
            )
        normalized.append(
            {
                "alert_id": alert_id,
                "raw_text": raw_text,
                "fault_mode": fault_mode,
            }
        )
    return normalized


def run_baseline_dag_triage(alerts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Fair single-pass linear DAG baseline: no reflection loops, no retry backoff, no fallback."""
    records = _normalize_alerts(alerts)
    validator = SchemaValidator(build_incident_schema())
    dispatched: list[dict[str, Any]] = []
    manual_queue: list[dict[str, Any]] = []

    for rec in records:
        truth = _parse_alert_text(rec["raw_text"])
        fault_mode = rec["fault_mode"]
        raw_out = IncidentTriageWorkflow._initial_extraction(truth, fault_mode)
        v_res = validator.validate_json(raw_out)
        if not v_res.is_valid or v_res.data is None:
            manual_queue.append({"alert_id": rec["alert_id"], "reason": "schema_validation_failed"})
            continue

        if fault_mode in ("transient_catalog_retry", "catalog_outage_fallback"):
            manual_queue.append({"alert_id": rec["alert_id"], "reason": "catalog_lookup_failed"})
            continue

        incident = v_res.data
        svc_meta = SERVICE_CATALOG[incident["service"]]
        if fault_mode in ("stale_policy_routing", "combined_schema_and_policy"):
            channel, page_oncall, sla_minutes = "#ops-digest", False, 240
        else:
            channel, page_oncall, sla_minutes = IncidentTriageWorkflow._compliant_route(
                incident["severity"],
                bool(incident["customer_impact"]),
                svc_meta["default_channel"],
            )

        policy_errs = _evaluate_escalation_policy(
            incident,
            escalation_channel=channel,
            page_oncall=page_oncall,
            sla_minutes=sla_minutes,
        )
        if policy_errs:
            manual_queue.append({"alert_id": rec["alert_id"], "reason": "policy_audit_failed"})
            continue

        dispatched.append(
            {
                "alert_id": rec["alert_id"],
                "incident_id": incident["incident_id"],
                "severity": incident["severity"],
                "owner_team": svc_meta["owner_team"],
                "escalation_channel": channel,
                "page_oncall": page_oncall,
                "sla_minutes": sla_minutes,
                "degraded_lookup": False,
                "sla_compliant": True,
            }
        )

    total = len(records)
    return {
        "dispatched": dispatched,
        "manual_queue": manual_queue,
        "metrics": {
            "incidents_processed": total,
            "dispatched_count": len(dispatched),
            "escalated_to_manual_count": len(manual_queue),
            "dispatch_rate": round(len(dispatched) / total, 4),
            "sla_compliance_rate": 1.0 if dispatched else 0.0,
        },
    }


async def _run_triage_batch_async(
    records: list[dict[str, str]],
    *,
    max_schema_reflections: int,
    max_policy_reflections: int,
    catalog_retry_attempts: int,
    max_recoveries: int,
    base_delay: float,
    jitter_seed: int,
    concurrent: bool,
    extractor_fn: Callable[[str, int, str | None, tuple[str, ...], str], Any] | None = None,
    catalog_lookup_fn: Callable[[str, dict[str, Any], WorkflowContext], Any] | None = None,
) -> dict[str, Any]:
    policy = RetryPolicy(
        exception_types=(TransientAdapterError, TimeoutError),
        max_attempts=catalog_retry_attempts,
        base_delay=base_delay,
        multiplier=2.0,
        max_delay=3.0,
        jitter=0.04 if base_delay > 0.0 else 0.0,
        jitter_mode="additive",
        jitter_seed=jitter_seed,
    )
    workflow = IncidentTriageWorkflow(
        max_schema_reflections=max_schema_reflections,
        max_policy_reflections=max_policy_reflections,
        catalog_retry_policy=policy,
        max_recoveries=max_recoveries,
        extractor_fn=extractor_fn,
        catalog_lookup_fn=catalog_lookup_fn,
        yield_on_io=concurrent,
    )
    # Reuse graph_report already statically validated inside Workflow.__init__
    graph_report = workflow.graph_report

    async def _triage_one(rec: dict[str, str]) -> dict[str, Any]:
        try:
            outcome = await workflow.run(
                alert_id=rec["alert_id"],
                raw_text=rec["raw_text"],
                fault_mode=rec["fault_mode"],
            )
            trace = outcome.trace
            schema_refls = sum(
                1
                for entry in trace.entries
                if entry.output_event_type == "IncidentSchemaErrorEvent"
            )
            policy_refls = sum(
                1
                for entry in trace.entries
                if entry.output_event_type == "PolicyCorrectionEvent"
            )
            return {
                "ok": True,
                "ticket": copy.deepcopy(outcome.result),
                "schema_reflections": schema_refls,
                "policy_reflections": policy_refls,
                "retries": len(trace.retry_records),
                "recoveries": trace.recoveries_used,
                "total_steps": trace.total_steps,
                "backoff_seconds": trace.total_backoff_seconds,
            }
        except WorkflowBudgetExceeded as exc:
            trace = exc.trace
            schema_refls = 0
            policy_refls = 0
            retries = 0
            recoveries = 0
            total_steps = 0
            backoff_seconds = 0.0
            if trace is not None:
                schema_refls = sum(
                    1
                    for entry in trace.entries
                    if entry.output_event_type == "IncidentSchemaErrorEvent"
                )
                policy_refls = sum(
                    1
                    for entry in trace.entries
                    if entry.output_event_type == "PolicyCorrectionEvent"
                )
                retries = len(trace.retry_records)
                recoveries = trace.recoveries_used
                total_steps = trace.total_steps
                backoff_seconds = trace.total_backoff_seconds
            return {
                "ok": False,
                "manual": {
                    "alert_id": rec["alert_id"],
                    "fault_mode": rec["fault_mode"],
                    "budget_type": exc.budget_type,
                    "limit": exc.limit,
                    "actual": exc.actual,
                    "reason": str(exc),
                },
                "schema_reflections": schema_refls,
                "policy_reflections": policy_refls,
                "retries": retries,
                "recoveries": recoveries,
                "total_steps": total_steps,
                "backoff_seconds": backoff_seconds,
            }

    if concurrent:
        raw_results = list(await asyncio.gather(*(_triage_one(rec) for rec in records)))
    else:
        raw_results = []
        for rec in records:
            raw_results.append(await _triage_one(rec))

    dispatched: list[dict[str, Any]] = []
    manual_queue: list[dict[str, Any]] = []
    schema_reflections_used = 0
    policy_corrections_used = 0
    transient_lookup_retries = 0
    degraded_catalog_recoveries = 0
    total_trace_steps = 0
    simulated_backoff_seconds = 0.0

    for item in raw_results:
        schema_reflections_used += item["schema_reflections"]
        policy_corrections_used += item["policy_reflections"]
        transient_lookup_retries += item["retries"]
        degraded_catalog_recoveries += item["recoveries"]
        total_trace_steps += item["total_steps"]
        simulated_backoff_seconds += item["backoff_seconds"]
        if item["ok"]:
            dispatched.append(item["ticket"])
        else:
            manual_queue.append(item["manual"])

    total = len(records)
    compliant_count = sum(1 for t in dispatched if t.get("sla_compliant"))
    return {
        "dispatched": dispatched,
        "manual_queue": manual_queue,
        "graph": {
            "steps": list(graph_report.step_names),
            "error_handlers": list(graph_report.error_handler_names),
            "start_consumers": list(graph_report.start_consumers),
            "stop_producers": list(graph_report.stop_producers),
            "edge_count": len(graph_report.edges),
        },
        "metrics": {
            "incidents_processed": total,
            "dispatched_count": len(dispatched),
            "escalated_to_manual_count": len(manual_queue),
            "workflow_dispatch_rate": round(len(dispatched) / total, 4),
            "sla_compliance_rate": round(compliant_count / len(dispatched), 4) if dispatched else 0.0,
            "schema_reflections_used": schema_reflections_used,
            "policy_corrections_used": policy_corrections_used,
            "transient_lookup_retries": transient_lookup_retries,
            "degraded_catalog_recoveries": degraded_catalog_recoveries,
            "graph_step_count": len(graph_report.step_names),
            "graph_edge_count": len(graph_report.edges),
            "total_trace_steps": total_trace_steps,
            "simulated_backoff_seconds": round(simulated_backoff_seconds, 6),
        },
    }


async def triage_incident_batch_async(
    alerts: Iterable[Mapping[str, Any]] | None = None,
    *,
    max_schema_reflections: int = 2,
    max_policy_reflections: int = 2,
    catalog_retry_attempts: int = 3,
    max_recoveries: int = 1,
    base_delay: float = 0.15,
    jitter_seed: int = 42,
    concurrent: bool = True,
    include_baseline: bool = True,
    extractor_fn: Callable[[str, int, str | None, tuple[str, ...], str], Any] | None = None,
    catalog_lookup_fn: Callable[[str, dict[str, Any], WorkflowContext], Any] | None = None,
) -> dict[str, Any]:
    """Async entrypoint for multi-stage incident triage (reusable on an existing event loop)."""
    schema_refl = _require_strict_int(max_schema_reflections, "max_schema_reflections", min_value=0, max_value=20)
    policy_refl = _require_strict_int(max_policy_reflections, "max_policy_reflections", min_value=0, max_value=20)
    cat_retries = _require_strict_int(catalog_retry_attempts, "catalog_retry_attempts", min_value=1, max_value=20)
    rec_limit = _require_strict_int(max_recoveries, "max_recoveries", min_value=0, max_value=20)
    delay_val = _require_strict_float(base_delay, "base_delay", min_value=0.0, max_value=60.0)
    seed_val = _require_strict_int(jitter_seed, "jitter_seed")
    if not isinstance(concurrent, bool):
        raise ValueError("concurrent must be a bool.")
    if not isinstance(include_baseline, bool):
        raise ValueError("include_baseline must be a bool.")

    records = (
        build_sample_incidents(count=12, seed=seed_val)
        if alerts is None
        else _normalize_alerts(alerts)
    )
    solution = await _run_triage_batch_async(
        records,
        max_schema_reflections=schema_refl,
        max_policy_reflections=policy_refl,
        catalog_retry_attempts=cat_retries,
        max_recoveries=rec_limit,
        base_delay=delay_val,
        jitter_seed=seed_val,
        concurrent=concurrent,
        extractor_fn=extractor_fn,
        catalog_lookup_fn=catalog_lookup_fn,
    )

    metrics = dict(solution["metrics"])
    baseline_metrics: dict[str, Any] | None = None
    if include_baseline:
        baseline = run_baseline_dag_triage(records)
        base_rate = baseline["metrics"]["dispatch_rate"]
        metrics["baseline_dispatch_rate"] = base_rate
        metrics["dispatch_gain_pct"] = round(
            (metrics["workflow_dispatch_rate"] - base_rate) * 100.0, 2
        )
        baseline_metrics = dict(baseline["metrics"])

    return {
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "graph": solution["graph"],
        "dispatched": solution["dispatched"],
        "manual_queue": solution["manual_queue"],
    }


def triage_incident_batch(
    alerts: Iterable[Mapping[str, Any]] | None = None,
    *,
    max_schema_reflections: int = 2,
    max_policy_reflections: int = 2,
    catalog_retry_attempts: int = 3,
    max_recoveries: int = 1,
    base_delay: float = 0.15,
    jitter_seed: int = 42,
    concurrent: bool = True,
    include_baseline: bool = True,
    extractor_fn: Callable[[str, int, str | None, tuple[str, ...], str], Any] | None = None,
    catalog_lookup_fn: Callable[[str, dict[str, Any], WorkflowContext], Any] | None = None,
) -> dict[str, Any]:
    """Execute the multi-stage cyclical IncidentTriageWorkflow over a batch of alerts."""
    return asyncio.run(
        triage_incident_batch_async(
            alerts,
            max_schema_reflections=max_schema_reflections,
            max_policy_reflections=max_policy_reflections,
            catalog_retry_attempts=catalog_retry_attempts,
            max_recoveries=max_recoveries,
            base_delay=base_delay,
            jitter_seed=jitter_seed,
            concurrent=concurrent,
            include_baseline=include_baseline,
            extractor_fn=extractor_fn,
            catalog_lookup_fn=catalog_lookup_fn,
        )
    )


def run_use_case(seed: int = 42) -> dict[str, Any]:
    """Standard entrypoint for `python -m use_cases`."""
    seed_val = _require_strict_int(seed, "seed")
    alerts = build_sample_incidents(count=12, seed=seed_val)
    outcome = triage_incident_batch(alerts, jitter_seed=seed_val, include_baseline=True)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": outcome["metrics"],
        "result": {
            "graph": outcome["graph"],
            "dispatched_incident_ids": [t["incident_id"] for t in outcome["dispatched"]],
            "manual_alert_ids": [m["alert_id"] for m in outcome["manual_queue"]],
            "baseline_metrics": outcome["baseline_metrics"],
            "sample_dispatched": outcome["dispatched"][:2],
        },
    }
