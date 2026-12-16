"""Comprehensive stdlib unittest suite for reflection_workflow."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import io
import json
import os
from typing import Any, Union
import unittest
from unittest.mock import patch
import urllib.error

from reflection_workflow import (
    AnthropicUrllibExtractor,
    Event,
    ExtractionDone,
    ExtractionRequest,
    FieldSpec,
    OpenAIUrllibExtractor,
    PermanentAdapterError,
    RetryPolicy,
    RuleBasedReflectiveExtractor,
    SchemaSpec,
    SchemaValidator,
    ScriptedFaultExtractor,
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
    catch_error,
    create_default_extractor,
    step,
    validate_workflow_graph,
)
from reflection_workflow.cli import build_purchase_order_schema, main as cli_main


def _make_contract_schema() -> SchemaSpec:
    """Create a rich nested schema for reflection and validation testing."""
    customer_schema = SchemaSpec(
        name="Customer",
        fields=[
            FieldSpec("company", "string", min_length=2, max_length=60),
            FieldSpec("tier", "string", enum=("starter", "growth", "enterprise")),
            FieldSpec("tax_exempt", "boolean"),
        ],
    )
    seat_item_schema = SchemaSpec(
        name="SeatItem",
        fields=[
            FieldSpec("plan_code", "string", pattern=r"^PLAN-[A-Z]{2,6}$"),
            FieldSpec("seats", "integer", min_value=1, max_value=5000),
            FieldSpec("monthly_rate", "number", exclusive_min=0.0, max_value=10000.0),
        ],
    )
    return SchemaSpec(
        name="SubscriptionContract",
        fields=[
            FieldSpec("contract_id", "string", pattern=r"^CTR-\d{4}$"),
            FieldSpec("status", "string", enum=("draft", "active", "suspended")),
            FieldSpec("confidence", "number", min_value=0.0, max_value=1.0),
            FieldSpec("customer", "object", nested_schema=customer_schema),
            FieldSpec(
                "items",
                "array",
                min_items=1,
                max_items=10,
                items=FieldSpec("seat_item", "object", nested_schema=seat_item_schema),
            ),
        ],
    )


class TestReflectionRepairLoop(unittest.IsolatedAsyncioTestCase):
    """Test cyclical validation-reflection extraction loops and schema constraints."""

    async def test_three_attempt_reflection_repair_loop(self) -> None:
        """Attempt 1 malformed JSON -> Attempt 2 constraint errors -> Attempt 3 valid StopEvent."""
        schema = _make_contract_schema()

        def second_attempt_violating_schema(req: ExtractionRequest) -> str:
            # Verify ValidationErrorEvent feedback from attempt 1 reached attempt 2
            self.assertEqual(req.attempt, 2)
            self.assertIsNotNone(req.previous_output)
            self.assertTrue(
                any("JSON syntax error" in err for err in req.validation_errors),
                f"Expected JSON syntax error in {req.validation_errors}",
            )
            return json.dumps(
                {
                    "contract_id": "CTR-9042",
                    "status": "approved",  # invalid enum
                    "confidence": 1.42,  # exceeds max_value 1.0
                    "customer": {
                        "company": "Helios Systems",
                        # missing required field 'tier'
                        "tax_exempt": False,
                    },
                    "items": [
                        {
                            "plan_code": "PLAN-CORE",
                            "seats": 0,  # below min_value 1
                            "monthly_rate": 49.5,
                        }
                    ],
                }
            )

        def third_attempt_repaired_from_critique(req: ExtractionRequest) -> str:
            # Verify structured constraint violations from attempt 2 reached attempt 3
            self.assertEqual(req.attempt, 3)
            joined_errors = "\n".join(req.validation_errors)
            self.assertIn("$.status", joined_errors)
            self.assertIn("$.confidence", joined_errors)
            self.assertIn("$.customer.tier", joined_errors)
            self.assertIn("$.items[0].seats", joined_errors)

            prev = json.loads(req.previous_output or "{}")
            if "$.status" in joined_errors:
                prev["status"] = "active"
            if "$.confidence" in joined_errors:
                prev["confidence"] = 0.96
            if "$.customer.tier" in joined_errors:
                prev["customer"]["tier"] = "enterprise"
            if "$.items[0].seats" in joined_errors:
                prev["items"][0]["seats"] = 25
            return json.dumps(prev)

        scripted = ScriptedFaultExtractor(
            [
                '{"contract_id": "CTR-9042", "status": "active",',  # Attempt 1: truncated JSON
                second_attempt_violating_schema,
                third_attempt_repaired_from_critique,
            ]
        )

        wf = StructuredExtractionWorkflow(
            schema=schema,
            extractor=scripted,
            max_reflection_cycles=2,
            sleep_fn=lambda _d: None,
        )
        run_res = await wf.run(text="Contract CTR-9042 for Helios Systems, 25 enterprise seats.")

        self.assertEqual(scripted.call_count, 3)
        self.assertEqual(run_res.result["contract_id"], "CTR-9042")
        self.assertEqual(run_res.result["status"], "active")
        self.assertEqual(run_res.result["confidence"], 0.96)
        self.assertEqual(run_res.result["customer"]["tier"], "enterprise")
        self.assertEqual(run_res.result["items"][0]["seats"], 25)
        self.assertEqual(run_res.stop_event.kwargs["attempt"], 3)

        trace = run_res.trace
        self.assertTrue(trace.completed)
        self.assertEqual(trace.reflection_cycles, 2)
        self.assertEqual(trace.recoveries_used, 0)
        self.assertEqual(
            trace.step_sequence(),
            ["extract", "validate", "extract", "validate", "extract", "validate"],
        )
        self.assertEqual(
            trace.event_flow(),
            [
                ("StartEvent", "extract", "ExtractionDone"),
                ("ExtractionDone", "validate", "ValidationErrorEvent"),
                ("ValidationErrorEvent", "extract", "ExtractionDone"),
                ("ExtractionDone", "validate", "ValidationErrorEvent"),
                ("ValidationErrorEvent", "extract", "ExtractionDone"),
                ("ExtractionDone", "validate", "StopEvent"),
            ],
        )
        self.assertEqual(len(trace.all_reflection_errors()), 2)

    async def test_markdown_fenced_json_and_async_callable_extractor(self) -> None:
        """Async extractor returning ```json ... ``` fenced block validates cleanly."""
        schema = SchemaSpec(
            name="MetricRecord",
            fields=[
                FieldSpec("metric", str, min_length=2),
                FieldSpec("score", float, min_value=0.0, max_value=100.0),
            ],
        )

        async def async_extractor(req: ExtractionRequest) -> str:
            await asyncio.sleep(0)
            return '```json\n{"metric": "latency_p99", "score": 42.5}\n```'

        wf = StructuredExtractionWorkflow(schema=schema, extractor=async_extractor)
        outcome = await wf.run(StartEvent(data="latency_p99 is 42.5"))
        self.assertEqual(outcome.result, {"metric": "latency_p99", "score": 42.5})
        self.assertEqual(outcome.trace.reflection_cycles, 0)

    async def test_rule_based_reflective_extractor_repairs_injected_faults(self) -> None:
        """Offline RuleBasedReflectiveExtractor repairs malformed JSON and constraint faults."""
        schema = build_purchase_order_schema()
        extractor = RuleBasedReflectiveExtractor(
            inject_fault_modes=("malformed_json", "constraint_violation")
        )
        doc = (
            "order_id: PO-7712\n"
            "priority: critical\n"
            "discount_rate: 20%\n"
            "name: Apex Silicon\n"
            "tier: strategic\n"
            "verified: true\n"
            "- sku: NIC-400G, quantity: 8, unit_price: 2150.0\n"
        )
        wf = StructuredExtractionWorkflow(
            schema=schema,
            extractor=extractor,
            max_reflection_cycles=3,
            sleep_fn=lambda _d: None,
        )
        res = await wf.run(text=doc)
        self.assertEqual(res.trace.reflection_cycles, 2)
        self.assertEqual(res.result["order_id"], "PO-7712")
        self.assertEqual(res.result["priority"], "critical")
        self.assertAlmostEqual(res.result["discount_rate"], 0.20)
        self.assertEqual(res.result["vendor"]["tier"], "strategic")

    async def test_concurrent_runs_on_same_workflow_instance_are_isolated(self) -> None:
        """Multiple concurrent asyncio.gather runs on one workflow instance do not leak state."""
        schema = SchemaSpec(
            name="SimpleTag",
            fields=[
                FieldSpec("tag", "string", pattern=r"^TAG-\d+$"),
                FieldSpec("count", "integer", min_value=1, max_value=10),
            ],
        )

        async def extractor(req: ExtractionRequest) -> str:
            await asyncio.sleep(0)
            if req.attempt == 1:
                return '{"tag": "INVALID", "count": 99}'
            # Extract expected tag directly from per-run source_text
            token = req.source_text.strip()
            return json.dumps({"tag": token, "count": 3})

        wf = StructuredExtractionWorkflow(schema=schema, extractor=extractor)
        r1, r2, r3 = await asyncio.gather(
            wf.run(text="TAG-101"),
            wf.run(text="TAG-202"),
            wf.run(text="TAG-303"),
        )
        self.assertEqual(r1.result["tag"], "TAG-101")
        self.assertEqual(r2.result["tag"], "TAG-202")
        self.assertEqual(r3.result["tag"], "TAG-303")
        self.assertEqual(r1.trace.reflection_cycles, 1)
        self.assertEqual(r2.trace.reflection_cycles, 1)
        self.assertEqual(r3.trace.reflection_cycles, 1)

    def test_schema_validator_strict_types_bounds_enums_and_json_schema_roundtrip(self) -> None:
        """SchemaValidator rejects bool-as-int, NaN, extra keys, bad enums, and roundtrips JSON Schema."""
        base_schema = SchemaSpec(
            name="StrictItem",
            fields=[
                FieldSpec("count", "integer", min_value=1, max_value=10),
                FieldSpec("ratio", "number", exclusive_min=0.0, exclusive_max=1.0),
                FieldSpec("flag", "boolean"),
                FieldSpec("code", "integer", enum=(1, 2, 3)),
                FieldSpec(
                    "tags",
                    "array",
                    min_items=1,
                    max_items=3,
                    unique_items=True,
                    items=FieldSpec("tag", "string", min_length=2),
                ),
            ],
            custom_validators=[
                lambda d: ["count must exceed 1 when flag is true"]
                if d["flag"] and d["count"] <= 1
                else []
            ],
        )

        # Roundtrip through JSON Schema dict
        exported = base_schema.to_json_schema()
        reimported = SchemaSpec.from_json_schema(exported)
        self.assertEqual(reimported.name, "StrictItem")

        validator = SchemaValidator(base_schema)

        # Boolean True must NOT satisfy integer or enum=(1, 2, 3)
        bad_bool = validator.validate_json(
            json.dumps(
                {
                    "count": True,
                    "ratio": 1.0,
                    "flag": 1,
                    "code": True,
                    "tags": ["ab", "ab"],
                    "unexpected": "nope",
                }
            )
        )
        self.assertFalse(bad_bool.is_valid)
        joined = "\n".join(bad_bool.errors)
        self.assertIn("$.count: expected integer, got bool", joined)
        self.assertIn("$.ratio: value 1.0 must be strictly less than 1.0", joined)
        self.assertIn("$.flag: expected boolean, got int", joined)
        self.assertIn("$.code: expected integer, got bool", joined)
        self.assertIn("$.tags: array elements must be unique", joined)
        self.assertIn("$.unexpected: unexpected field", joined)

        # Reject non-standard JSON NaN
        nan_res = validator.validate_json(
            '{"count": 2, "ratio": NaN, "flag": false, "code": 1, "tags": ["ok"]}'
        )
        self.assertFalse(nan_res.is_valid)
        self.assertIn("Non-standard JSON numeric constant", nan_res.errors[0])

        # Custom cross-field validator triggers once field types pass
        cross_res = validator.validate_json(
            json.dumps(
                {"count": 1, "ratio": 0.5, "flag": True, "code": 2, "tags": ["ok"]}
            )
        )
        self.assertFalse(cross_res.is_valid)
        self.assertIn("count must exceed 1 when flag is true", cross_res.errors[0])

        # Valid object succeeds
        good_res = validator.validate_json(
            json.dumps(
                {"count": 4, "ratio": 0.5, "flag": True, "code": 2, "tags": ["ok"]}
            )
        )
        self.assertTrue(good_res.is_valid)
        self.assertEqual(good_res.data["count"], 4)


class TestRetryAndRecoveryBudgets(unittest.IsolatedAsyncioTestCase):
    """Test exponential backoff retries, seeded jitter, @catch_error, and budget breakers."""

    async def test_exponential_backoff_records_exact_delays_and_recovers(self) -> None:
        """Transient TimeoutError and RuntimeError trigger exact exponential backoff delays."""
        recorded_sleeps: list[float] = []

        async def async_sleep_recorder(delay: float) -> None:
            recorded_sleeps.append(delay)

        schema = SchemaSpec(
            name="PingResult",
            fields=[FieldSpec("status", "string", enum=("ok",))],
        )
        extractor = ScriptedFaultExtractor(
            [
                TimeoutError("read timeout 1"),
                RuntimeError("upstream overloaded 2"),
                TimeoutError("read timeout 3"),
                '{"status": "ok"}',
            ]
        )
        policy = RetryPolicy(
            exception_types=(TimeoutError, RuntimeError),
            max_attempts=4,
            base_delay=0.15,
            multiplier=2.0,
            max_delay=0.5,
            jitter=0.0,
            sleep_fn=async_sleep_recorder,
        )
        wf = StructuredExtractionWorkflow(
            schema=schema,
            extractor=extractor,
            retry_policy=policy,
        )
        outcome = await wf.run(text="ping")

        self.assertEqual(outcome.result, {"status": "ok"})
        # Expected delays: 0.15, 0.30, min(0.5, 0.60) = 0.50
        self.assertEqual(recorded_sleeps, [0.15, 0.3, 0.5])
        self.assertEqual(outcome.trace.recorded_delays(), [0.15, 0.3, 0.5])
        self.assertAlmostEqual(outcome.trace.total_backoff_seconds, 0.95)
        self.assertEqual(outcome.trace.entries[0].attempts, 4)
        self.assertEqual(outcome.trace.recoveries_used, 0)

    async def test_seeded_jitter_is_deterministic_across_runs(self) -> None:
        """Seeded jitter produces bit-for-bit identical backoff timings across workflow runs."""
        schema = SchemaSpec(
            name="JitterCheck",
            fields=[FieldSpec("ok", "boolean")],
        )
        policy = RetryPolicy(
            exception_types=(TimeoutError,),
            max_attempts=4,
            base_delay=0.2,
            multiplier=2.0,
            max_delay=5.0,
            jitter=0.05,
            jitter_mode="additive",
            jitter_seed=12345,
        )

        delays_run_1: list[float] = []
        wf1 = StructuredExtractionWorkflow(
            schema=schema,
            extractor=ScriptedFaultExtractor(
                [TimeoutError("t1"), TimeoutError("t2"), TimeoutError("t3"), '{"ok": true}']
            ),
            retry_policy=policy,
            sleep_fn=delays_run_1.append,
        )
        await wf1.run(text="check")

        delays_run_2: list[float] = []
        wf2 = StructuredExtractionWorkflow(
            schema=schema,
            extractor=ScriptedFaultExtractor(
                [TimeoutError("t1"), TimeoutError("t2"), TimeoutError("t3"), '{"ok": true}']
            ),
            retry_policy=policy,
            sleep_fn=delays_run_2.append,
        )
        await wf2.run(text="check")

        self.assertEqual(len(delays_run_1), 3)
        self.assertEqual(delays_run_1, delays_run_2)
        self.assertTrue(0.2 <= delays_run_1[0] <= 0.25)
        self.assertTrue(0.4 <= delays_run_1[1] <= 0.45)
        self.assertTrue(0.8 <= delays_run_1[2] <= 0.85)

    async def test_non_matching_exception_skips_retry_backoff(self) -> None:
        """Exceptions not matching RetryPolicy.exception_types fail without retry sleeps."""
        sleeps: list[float] = []
        schema = SchemaSpec(name="AuthTest", fields=[FieldSpec("ok", "boolean")])
        wf = StructuredExtractionWorkflow(
            schema=schema,
            extractor=ScriptedFaultExtractor([PermanentAdapterError("invalid API key")]),
            retry_policy=RetryPolicy(
                exception_types=(TimeoutError,),
                max_attempts=4,
                base_delay=0.1,
                sleep_fn=sleeps.append,
            ),
            max_recoveries=0,
        )
        with self.assertRaises(WorkflowBudgetExceeded) as ctx_err:
            await wf.run(text="test")
        self.assertEqual(sleeps, [])
        self.assertEqual(ctx_err.exception.budget_type, "max_recoveries")

    async def test_catch_error_recovers_within_max_recoveries_and_trips_when_exceeded(self) -> None:
        """@catch_error recovers once within max_recoveries=1, and raises WorkflowBudgetExceeded when exceeded."""
        schema = SchemaSpec(
            name="RecoverableDoc",
            fields=[FieldSpec("code", "integer", min_value=1)],
        )
        policy = RetryPolicy(
            exception_types=(RuntimeError,),
            max_attempts=2,
            base_delay=0.1,
            multiplier=2.0,
            sleep_fn=lambda _d: None,
        )

        # Case A: Exhausts 2 retry attempts -> 1 @catch_error recovery -> next extract succeeds
        extractor_ok = ScriptedFaultExtractor(
            [
                RuntimeError("crash 1"),
                RuntimeError("crash 2"),
                '{"code": 7}',
            ]
        )
        wf_ok = StructuredExtractionWorkflow(
            schema=schema,
            extractor=extractor_ok,
            retry_policy=policy,
            max_recoveries=1,
        )
        res = await wf_ok.run(text="code: 7")
        self.assertEqual(res.result, {"code": 7})
        self.assertEqual(res.trace.recoveries_used, 1)
        self.assertEqual(res.trace.reflection_cycles, 0)
        self.assertEqual(res.trace.recorded_delays(), [0.1])

        # Case B: Keeps failing across recovery -> exceeds max_recoveries=1 -> WorkflowBudgetExceeded
        extractor_fail = ScriptedFaultExtractor(
            [RuntimeError("persistent outage")],
            repeat_last=True,
        )
        wf_fail = StructuredExtractionWorkflow(
            schema=schema,
            extractor=extractor_fail,
            retry_policy=policy,
            max_recoveries=1,
        )
        with self.assertRaises(WorkflowBudgetExceeded) as err_cm:
            await wf_fail.run(text="code: 7")

        exc = err_cm.exception
        self.assertEqual(exc.budget_type, "max_recoveries")
        self.assertEqual(exc.limit, 1)
        self.assertEqual(exc.actual, 2)
        self.assertEqual(exc.step_name, "extract")
        self.assertIsNotNone(exc.trace)
        assert exc.trace is not None
        # 2 retry sleeps of 0.1s (one before recovery #1, one before recovery #2 tripped)
        self.assertEqual(exc.trace.recorded_delays(), [0.1, 0.1])

    async def test_exceeding_max_reflection_cycles_raises_workflow_budget_exceeded(self) -> None:
        """Persistent invalid JSON/schema output exceeds max_reflection_cycles deterministically."""
        schema = SchemaSpec(
            name="BoundedExtract",
            fields=[FieldSpec("age", "integer", min_value=0, max_value=120)],
        )
        always_invalid = ScriptedFaultExtractor(
            ['{"age": -5}'],
            repeat_last=True,
        )
        wf = StructuredExtractionWorkflow(
            schema=schema,
            extractor=always_invalid,
            max_reflection_cycles=2,
            sleep_fn=lambda _d: None,
        )
        with self.assertRaises(WorkflowBudgetExceeded) as err_cm:
            await wf.run(text="age: 30")

        exc = err_cm.exception
        self.assertEqual(exc.budget_type, "max_reflection_cycles")
        self.assertEqual(exc.limit, 2)
        self.assertEqual(exc.actual, 3)
        self.assertEqual(always_invalid.call_count, 3)
        assert exc.trace is not None
        self.assertEqual(exc.trace.reflection_cycles, 2)

    async def test_exceeding_max_steps_cycle_limit_raises_workflow_budget_exceeded(self) -> None:
        """A cyclical workflow exceeding max_steps raises WorkflowBudgetExceeded(budget_type='max_steps')."""

        @dataclass(frozen=True)
        class BounceEvent(Event):
            count: int

        class BouncingWorkflow(Workflow):
            @step
            async def bounce(self, ev: Union[StartEvent, BounceEvent]) -> Union[BounceEvent, StopEvent]:
                current = 0 if isinstance(ev, StartEvent) else ev.count
                if current >= 100:
                    return StopEvent(result=current)
                return BounceEvent(count=current + 1)

        wf = BouncingWorkflow(max_steps=5)
        with self.assertRaises(WorkflowBudgetExceeded) as err_cm:
            await wf.run()

        self.assertEqual(err_cm.exception.budget_type, "max_steps")
        self.assertEqual(err_cm.exception.limit, 5)
        self.assertEqual(err_cm.exception.actual, 6)


class TestStaticGraphValidation(unittest.TestCase):
    """Test static workflow signature and reachability graph validation."""

    def test_rejects_empty_workflow_and_missing_start_consumer(self) -> None:
        @dataclass(frozen=True)
        class InternalEvent(Event):
            val: int

        with self.assertRaises(WorkflowValidationError):

            class _EmptyWorkflow(Workflow):
                pass

        with self.assertRaises(WorkflowValidationError) as cm:

            class _NoStartConsumer(Workflow):
                @step
                async def middle(self, ev: InternalEvent) -> StopEvent:
                    return StopEvent(result=ev.val)

        self.assertIn("StartEvent", str(cm.exception))

    def test_rejects_unreachable_orphan_step_and_disconnected_island(self) -> None:
        @dataclass(frozen=True)
        class IslandA(Event):
            pass

        @dataclass(frozen=True)
        class IslandB(Event):
            pass

        with self.assertRaises(WorkflowValidationError) as cm:

            class _IslandWorkflow(Workflow):
                @step
                async def main_path(self, ev: StartEvent) -> StopEvent:
                    return StopEvent(result="done")

                @step
                async def island_one(self, ev: IslandA) -> IslandB:
                    return IslandB()

                @step
                async def island_two(self, ev: IslandB) -> IslandA:
                    return IslandA()

        msg = str(cm.exception)
        self.assertIn("Unreachable", msg)
        self.assertIn("island_one", msg)
        self.assertIn("island_two", msg)

    def test_rejects_unhandled_emitted_non_stop_event(self) -> None:
        @dataclass(frozen=True)
        class DeadEndEvent(Event):
            payload: str

        with self.assertRaises(WorkflowValidationError) as cm:

            class _DeadEndWorkflow(Workflow):
                @step
                async def produce_unhandled(
                    self, ev: StartEvent
                ) -> StopEvent | DeadEndEvent:
                    if ev.data:
                        return StopEvent(result="ok")
                    return DeadEndEvent(payload="nobody listens")

        self.assertIn("Unhandled non-StopEvent", str(cm.exception))
        self.assertIn("DeadEndEvent", str(cm.exception))

    def test_rejects_workflow_with_no_stop_producer_or_inescapable_sink_cycle(self) -> None:
        @dataclass(frozen=True)
        class CycleEventA(Event):
            pass

        @dataclass(frozen=True)
        class CycleEventB(Event):
            pass

        # 1. No StopEvent producer anywhere
        with self.assertRaises(WorkflowValidationError) as cm_no_stop:

            class _NoStopWorkflow(Workflow):
                @step
                async def a(self, ev: StartEvent | CycleEventB) -> CycleEventA:
                    return CycleEventA()

                @step
                async def b(self, ev: CycleEventA) -> CycleEventB:
                    return CycleEventB()

        self.assertIn("StopEvent", str(cm_no_stop.exception))

        # 2. Entry step CAN produce StopEvent, yet another reachable branch traps execution forever
        with self.assertRaises(WorkflowValidationError) as cm_trap:

            class _SinkTrapWorkflow(Workflow):
                @step
                async def entry(self, ev: StartEvent) -> StopEvent | CycleEventA:
                    if ev.data:
                        return StopEvent(result="fast exit")
                    return CycleEventA()

                @step
                async def trap_1(self, ev: CycleEventA) -> CycleEventB:
                    return CycleEventB()

                @step
                async def trap_2(self, ev: CycleEventB) -> CycleEventA:
                    return CycleEventA()

        self.assertIn("no path to StopEvent", str(cm_trap.exception))
        self.assertIn("trap_1", str(cm_trap.exception))

    def test_rejects_invalid_step_signatures_at_decoration_time(self) -> None:
        # Non-async function
        with self.assertRaises(WorkflowValidationError):

            @step
            def sync_step(ev: StartEvent) -> StopEvent:
                return StopEvent(result="nope")

        # Missing input annotation
        with self.assertRaises(WorkflowValidationError):

            @step
            async def untyped_in(ev) -> StopEvent:  # type: ignore[no-untyped-def]
                return StopEvent(result="nope")

        # Missing return annotation
        with self.assertRaises(WorkflowValidationError):

            @step
            async def untyped_out(ev: StartEvent):  # type: ignore[no-untyped-def]
                return StopEvent(result="nope")

        # Consuming terminal StopEvent
        with self.assertRaises(WorkflowValidationError):

            @step
            async def bad_stop_consumer(ev: StopEvent) -> StopEvent:
                return ev

        # Returning non-Event primitive
        with self.assertRaises(WorkflowValidationError):

            @step
            async def primitive_return(ev: StartEvent) -> dict[str, Any]:  # type: ignore[misc]
                return {}

    def test_valid_custom_workflow_with_catch_error_fallback_step(self) -> None:
        @dataclass(frozen=True)
        class FallbackEvent(Event):
            reason: str

        class ResilientWorkflow(Workflow):
            @step
            async def primary(self, ev: StartEvent) -> StopEvent:
                if ev.get("fail"):
                    raise RuntimeError("boom")
                return StopEvent(result="primary_ok")

            @catch_error(steps=("primary",))
            async def on_primary_error(self, failure: StepFailureEvent) -> FallbackEvent:
                return FallbackEvent(reason=str(failure.exception))

            @step
            async def fallback(self, ev: FallbackEvent, ctx: WorkflowContext) -> StopEvent:
                ctx.set("used_fallback", True)
                return StopEvent(result=f"recovered:{ev.reason}")

        report = validate_workflow_graph(ResilientWorkflow)
        self.assertIn("primary", report.step_names)
        self.assertIn("fallback", report.step_names)

        wf = ResilientWorkflow(max_recoveries=1)
        res = wf.run_sync(fail=True)
        self.assertEqual(res.result, "recovered:boom")
        self.assertEqual(res.trace.recoveries_used, 1)


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._bytes

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class TestAdaptersAndCLI(unittest.TestCase):
    """Test stdlib urllib adapters with mocked transport and CLI execution."""

    def test_openai_urllib_adapter_success_and_http_error_classification(self) -> None:
        captured_requests: list[Any] = []

        def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
            captured_requests.append((req, timeout))
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": '{"extracted": true}'}}]}
            )

        adapter = OpenAIUrllibExtractor(
            api_key="sk-test-key",
            model="gpt-4o-mini",
            urlopen_fn=fake_urlopen,
        )
        schema = SchemaSpec("Demo", [FieldSpec("extracted", "boolean")])
        req = ExtractionRequest(
            source_text="yes",
            prompt="Extract boolean",
            schema=schema,
            attempt=1,
        )
        out = adapter.extract(req)
        self.assertEqual(out, '{"extracted": true}')
        self.assertEqual(len(captured_requests), 1)
        sent_req, _ = captured_requests[0]
        self.assertEqual(sent_req.full_url, "https://api.openai.com/v1/chat/completions")

        # HTTP 503 maps to retryable TransientAdapterError
        def fail_503(req: Any, timeout: float = 30.0) -> Any:
            raise urllib.error.HTTPError(
                req.full_url, 503, "Service Unavailable", hdrs=None, fp=io.BytesIO(b"overloaded")  # type: ignore[arg-type]
            )

        transient_adapter = OpenAIUrllibExtractor(
            api_key="sk-test-key",
            urlopen_fn=fail_503,
        )
        with self.assertRaises(TransientAdapterError):
            transient_adapter.extract(req)

    def test_anthropic_urllib_adapter_requires_model_env_and_parses_blocks(self) -> None:
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "ak-test", "ANTHROPIC_MODEL": ""}, clear=False):
            with self.assertRaises(PermanentAdapterError):
                AnthropicUrllibExtractor()

        def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["model"], "custom-enterprise-v1")
            return _FakeHTTPResponse(
                {"content": [{"type": "text", "text": '{"ok": 1}'}]}
            )

        with patch.dict(
            os.environ,
            {
                "ANTHROPIC_API_KEY": "ak-test",
                "ANTHROPIC_MODEL": "custom-enterprise-v1",
                "OPENAI_API_KEY": "",
            },
            clear=False,
        ):
            adapter = create_default_extractor()
            self.assertIsInstance(adapter, AnthropicUrllibExtractor)

        direct = AnthropicUrllibExtractor(
            api_key="ak-test",
            model="custom-enterprise-v1",
            urlopen_fn=fake_urlopen,
        )
        schema = SchemaSpec("Demo", [FieldSpec("ok", "integer")])
        out = direct.extract(
            ExtractionRequest(source_text="1", prompt="extract", schema=schema, attempt=1)
        )
        self.assertEqual(out, '{"ok": 1}')

    def test_cli_demo_and_json_mode_exit_cleanly(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["--json"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(
            parsed["demo_1_reflection_repair"]["result"]["order_id"],
            "PO-4821",
        )
        self.assertEqual(
            parsed["demo_2_retry_and_budget"]["recorded_backoff_delays"],
            [0.25, 0.5],
        )
        self.assertEqual(len(parsed["demo_3_static_graph_diagnostics"]), 3)


if __name__ == "__main__":
    unittest.main()
