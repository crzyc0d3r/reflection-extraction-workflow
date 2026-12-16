"""Command-line demonstration and runner for reflection-extraction-workflow."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
import sys
from typing import Any

from .engine import (
    RetryPolicy,
    Workflow,
    WorkflowBudgetExceeded,
)
from .events import (
    Event,
    StartEvent,
    StopEvent,
    WorkflowValidationError,
    step,
    validate_workflow_graph,
)
from .extractor import (
    ExtractionRequest,
    FieldSpec,
    SchemaSpec,
    StructuredExtractionWorkflow,
)
from .llm_adapter import (
    RuleBasedReflectiveExtractor,
    ScriptedFaultExtractor,
    TransientAdapterError,
    create_default_extractor,
)


def build_purchase_order_schema() -> SchemaSpec:
    """Construct a representative nested schema with types, bounds, enums, and arrays."""
    vendor_schema = SchemaSpec(
        name="VendorInfo",
        fields=[
            FieldSpec("name", "string", min_length=2),
            FieldSpec(
                "tier",
                "string",
                enum=("standard", "preferred", "strategic"),
            ),
            FieldSpec("verified", "boolean"),
        ],
    )
    line_item_schema = SchemaSpec(
        name="LineItem",
        fields=[
            FieldSpec("sku", "string", min_length=3),
            FieldSpec("quantity", "integer", min_value=1, max_value=1000),
            FieldSpec("unit_price", "number", exclusive_min=0.0),
        ],
    )
    return SchemaSpec(
        name="PurchaseOrderExtraction",
        description="Structured procurement order extracted from unstructured memo text.",
        fields=[
            FieldSpec("order_id", "string", pattern=r"^PO-\d{4}$"),
            FieldSpec(
                "priority",
                "string",
                enum=("low", "medium", "high", "critical"),
            ),
            FieldSpec("discount_rate", "number", min_value=0.0, max_value=0.5),
            FieldSpec("vendor", "object", nested_schema=vendor_schema),
            FieldSpec(
                "line_items",
                "array",
                min_items=1,
                items=FieldSpec("item", "object", nested_schema=line_item_schema),
            ),
        ],
    )


SAMPLE_DOCUMENT = """\
Procurement Memo
order_id: PO-4821
priority: high
discount_rate: 15%
Vendor details:
  name: Northwind Precision Labs
  tier: preferred
  verified: true
Line items:
  - sku: GPU-H200-MOD, quantity: 4, unit_price: 18500.00
  - sku: RACK-COOL-09, quantity: 2, unit_price: 3200.50
"""


async def run_reflection_repair_demo() -> dict[str, Any]:
    """Demo 1: Malformed JSON -> constraint violations -> valid reflection repair."""
    schema = build_purchase_order_schema()
    helper = RuleBasedReflectiveExtractor()

    def attempt_2_constraint_violator(req: ExtractionRequest) -> str:
        # Attempt 2 repairs JSON syntax from attempt 1 feedback, yet violates schema rules
        assert any("JSON syntax error" in e for e in req.validation_errors)
        return json.dumps(
            {
                "order_id": "PO-4821",
                "priority": "urgent",  # invalid enum
                "discount_rate": 1.35,  # exceeds max_value 0.5
                "vendor": {
                    "name": "Northwind Precision Labs",
                    # missing required 'tier'
                    "verified": True,
                },
                "line_items": [
                    {"sku": "GPU-H200-MOD", "quantity": 4, "unit_price": 18500.0},
                    {"sku": "RACK-COOL-09", "quantity": 2, "unit_price": 3200.5},
                ],
            },
            indent=2,
        )

    def attempt_3_reflective_repair(req: ExtractionRequest) -> str:
        # Attempt 3 inspects ValidationErrorEvent diagnostics and repairs every violation
        return json.dumps(helper._repair_from_feedback(req), indent=2)

    extractor = ScriptedFaultExtractor(
        [
            '{\n  "order_id": "PO-4821",\n  "priority": "high",',  # malformed truncated JSON
            attempt_2_constraint_violator,
            attempt_3_reflective_repair,
        ]
    )

    workflow = StructuredExtractionWorkflow(
        schema=schema,
        extractor=extractor,
        max_reflection_cycles=3,
        sleep_fn=lambda _delay: None,
    )
    outcome = await workflow.run(text=SAMPLE_DOCUMENT)
    return {
        "result": outcome.result,
        "trace": outcome.trace,
    }


async def run_retry_and_budget_demo() -> dict[str, Any]:
    """Demo 2: Exponential backoff retry recovery and max_recoveries circuit breaker."""
    schema = build_purchase_order_schema()
    clean_extractor = RuleBasedReflectiveExtractor()
    recorded_sleeps: list[float] = []

    flaky_extractor = ScriptedFaultExtractor(
        [
            TimeoutError("Upstream inference socket timed out after 10s"),
            TransientAdapterError("Transient HTTP 503 from upstream gateway"),
            lambda req: clean_extractor.extract(req),
        ]
    )
    policy = RetryPolicy(
        exception_types=(TimeoutError, TransientAdapterError),
        max_attempts=3,
        base_delay=0.25,
        multiplier=2.0,
        max_delay=5.0,
        jitter=0.0,
        sleep_fn=lambda d: recorded_sleeps.append(d),
    )
    workflow = StructuredExtractionWorkflow(
        schema=schema,
        extractor=flaky_extractor,
        retry_policy=policy,
        max_recoveries=1,
    )
    recovered_run = await workflow.run(text=SAMPLE_DOCUMENT)

    # Now demonstrate max_recoveries circuit breaker under persistent outage
    persistent_outage = ScriptedFaultExtractor(
        [TransientAdapterError("Gateway HTTP 502 Bad Gateway")],
        repeat_last=True,
    )
    breaker_workflow = StructuredExtractionWorkflow(
        schema=schema,
        extractor=persistent_outage,
        retry_policy=RetryPolicy(
            exception_types=(TransientAdapterError,),
            max_attempts=2,
            base_delay=0.1,
            multiplier=2.0,
            sleep_fn=lambda _d: None,
        ),
        max_recoveries=1,
    )
    breaker_error: str = ""
    try:
        await breaker_workflow.run(text=SAMPLE_DOCUMENT)
    except WorkflowBudgetExceeded as exc:
        breaker_error = (
            f"{type(exc).__name__}[budget_type={exc.budget_type}, "
            f"limit={exc.limit}, actual={exc.actual}]: {exc}"
        )

    return {
        "recorded_sleeps": recorded_sleeps,
        "trace": recovered_run.trace,
        "breaker_error": breaker_error,
        "breaker_trace": breaker_workflow.last_trace,
    }


def run_static_validation_demo() -> list[tuple[str, str]]:
    """Demo 3: Static graph validation diagnostics for invalid workflow definitions."""
    diagnostics: list[tuple[str, str]] = []

    @dataclass(frozen=True)
    class OrphanTriggerEvent(Event):
        code: int

    @dataclass(frozen=True)
    class UnhandledAlertEvent(Event):
        reason: str

    @dataclass(frozen=True)
    class LoopPingEvent(Event):
        turn: int

    # 1. Unreachable step
    try:

        class _UnreachableWorkflow(Workflow):
            @step
            async def entry(self, ev: StartEvent) -> StopEvent:
                return StopEvent(result=ev.data)

            @step
            async def orphan_audit(self, ev: OrphanTriggerEvent) -> StopEvent:
                return StopEvent(result=ev.code)

    except WorkflowValidationError as exc:
        diagnostics.append(("Unreachable @step detection", str(exc)))

    # 2. Unhandled emitted event
    try:

        class _UnhandledEventWorkflow(Workflow):
            @step
            async def entry(self, ev: StartEvent) -> StopEvent | UnhandledAlertEvent:
                if ev.data:
                    return StopEvent(result="ok")
                return UnhandledAlertEvent(reason="missing payload")

    except WorkflowValidationError as exc:
        diagnostics.append(("Dead-end unhandled Event detection", str(exc)))

    # 3. No path to StopEvent (infinite cycle)
    try:

        class _InfiniteCycleWorkflow(Workflow, validate=False):
            @step
            async def start_loop(self, ev: StartEvent | LoopPingEvent) -> LoopPingEvent:
                return LoopPingEvent(turn=1)

        validate_workflow_graph(_InfiniteCycleWorkflow)
    except WorkflowValidationError as exc:
        diagnostics.append(("Missing StopEvent / cycle trap detection", str(exc)))

    return diagnostics


async def _run_single_text_extraction(text: str) -> dict[str, Any]:
    schema = build_purchase_order_schema()
    extractor = create_default_extractor()
    workflow = StructuredExtractionWorkflow(
        schema=schema,
        extractor=extractor,
        max_reflection_cycles=3,
    )
    outcome = await workflow.run(text=text)
    return {
        "extractor": type(extractor).__name__,
        "result": outcome.result,
        "trace": outcome.trace.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m reflection_workflow`."""
    parser = argparse.ArgumentParser(
        prog="reflection_workflow",
        description="Typed async event-driven structured extraction workflow with reflection retries.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Optional unstructured text to extract against PurchaseOrderExtraction schema.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary instead of formatted report.",
    )
    args = parser.parse_args(argv)

    if args.text is not None:
        payload = asyncio.run(_run_single_text_extraction(args.text))
        print(json.dumps(payload, indent=2))
        return 0

    demo1 = asyncio.run(run_reflection_repair_demo())
    demo2 = asyncio.run(run_retry_and_budget_demo())
    demo3 = run_static_validation_demo()

    if args.json:
        summary = {
            "demo_1_reflection_repair": {
                "result": demo1["result"],
                "trace": demo1["trace"].to_dict(),
            },
            "demo_2_retry_and_budget": {
                "recorded_backoff_delays": demo2["recorded_sleeps"],
                "recovered_trace": demo2["trace"].to_dict(),
                "circuit_breaker": demo2["breaker_error"],
            },
            "demo_3_static_graph_diagnostics": [
                {"check": label, "error": msg} for label, msg in demo3
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    print("=" * 78)
    print("1. CYCLICAL REFLECTION REPAIR LOOP (Malformed JSON -> Schema Critique -> Valid)")
    print("=" * 78)
    print(demo1["trace"].format_report())
    print("\nValidated Output:")
    print(json.dumps(demo1["result"], indent=2))

    print("\n" + "=" * 78)
    print("2. TRANSIENT RETRY BACKOFF & @catch_error RECOVERY BUDGET")
    print("=" * 78)
    print(f"Recorded Exponential Backoff Sleeps: {demo2['recorded_sleeps']}")
    print(demo2["trace"].format_report())
    print(f"\nCircuit Breaker Verification:\n  {demo2['breaker_error']}")

    print("\n" + "=" * 78)
    print("3. STATIC WORKFLOW GRAPH VALIDATION DIAGNOSTICS")
    print("=" * 78)
    for label, err_msg in demo3:
        print(f"  [REJECTED] {label}:\n    -> WorkflowValidationError: {err_msg}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
