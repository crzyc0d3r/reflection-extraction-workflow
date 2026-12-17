"""Async event-driven workflow dispatcher with retry backoff, recovery budgets, and tracing."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import inspect
import math
import random
import time
from typing import Any, Callable, Iterable

from .events import (
    ERROR_HANDLER_ATTR,
    STEP_ATTR,
    ErrorHandlerSpec,
    Event,
    StartEvent,
    StepFailureEvent,
    StepSpec,
    StopEvent,
    WorkflowError,
    WorkflowGraphReport,
    WorkflowValidationError,
    extract_handler_specs,
    validate_workflow_graph,
)


class WorkflowBudgetExceeded(WorkflowError):
    """Raised when execution exceeds max_recoveries, max_reflection_cycles, or max_steps."""

    def __init__(
        self,
        message: str,
        *,
        budget_type: str,
        limit: int,
        actual: int,
        step_name: str | None = None,
        last_event: Event | None = None,
        trace: ExecutionTrace | None = None,
    ) -> None:
        super().__init__(message)
        self.budget_type = budget_type
        self.limit = limit
        self.actual = actual
        self.step_name = step_name
        self.last_event = last_event
        self.trace = trace


@dataclass(frozen=True)
class RetryPolicy:
    """Configurable per-step exponential backoff retry policy."""

    exception_types: tuple[type[BaseException], ...] = (Exception,)
    max_attempts: int = 3
    base_delay: float = 0.25
    multiplier: float = 2.0
    max_delay: float = 30.0
    jitter: float = 0.0
    jitter_mode: str = "additive"
    jitter_seed: int | None = None
    sleep_fn: Callable[[float], Any] | None = None

    def __post_init__(self) -> None:
        if not self.exception_types or not all(
            isinstance(tp, type) and issubclass(tp, BaseException)
            for tp in self.exception_types
        ):
            raise ValueError(
                "RetryPolicy.exception_types must be a non-empty tuple of BaseException types."
            )
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("RetryPolicy.max_attempts must be an integer >= 1.")
        for fname, allow_zero in (
            ("base_delay", True),
            ("multiplier", False),
            ("max_delay", True),
            ("jitter", True),
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"RetryPolicy.{fname} must be a finite number.")
            if allow_zero and val < 0.0:
                raise ValueError(f"RetryPolicy.{fname} must be >= 0.0.")
            if not allow_zero and val <= 0.0:
                raise ValueError(f"RetryPolicy.{fname} must be > 0.0.")
        if self.jitter_seed is not None and (
            isinstance(self.jitter_seed, bool) or not isinstance(self.jitter_seed, int)
        ):
            raise ValueError("RetryPolicy.jitter_seed must be an integer or None.")
        if self.jitter_mode not in ("additive", "proportional", "full"):
            raise ValueError(
                "RetryPolicy.jitter_mode must be 'additive', 'proportional', or 'full'."
            )

    def matches(self, exc: BaseException) -> bool:
        """Return True if exc is eligible for retry under this policy."""
        if isinstance(
            exc,
            (WorkflowError, asyncio.CancelledError, KeyboardInterrupt, SystemExit),
        ):
            return False
        return isinstance(exc, self.exception_types)

    def compute_delay(
        self,
        retry_number: int,
        rng: random.Random | None = None,
    ) -> float:
        """Compute backoff delay in seconds before 1-based retry_number."""
        if isinstance(retry_number, bool) or not isinstance(retry_number, int) or retry_number < 1:
            raise ValueError("retry_number must be an integer >= 1.")
        try:
            scaled = self.base_delay * (self.multiplier ** (retry_number - 1))
        except OverflowError:
            scaled = self.max_delay
        if not math.isfinite(scaled):
            scaled = self.max_delay
        raw = min(self.max_delay, scaled)
        if self.jitter_mode == "full":
            active_rng = rng if rng is not None else random.Random(self.jitter_seed)
            return round(min(self.max_delay, active_rng.uniform(0.0, raw)), 12)
        if self.jitter <= 0.0:
            return round(raw, 12)
        active_rng = rng if rng is not None else random.Random(self.jitter_seed)
        if self.jitter_mode == "proportional":
            extra = active_rng.uniform(0.0, raw * self.jitter)
        else:
            extra = active_rng.uniform(0.0, self.jitter)
        return round(min(self.max_delay, raw + extra), 12)


@dataclass(frozen=True)
class RetryRecord:
    """Audit record of a single retry backoff pause within a workflow step."""

    step_name: str
    attempt: int
    max_attempts: int
    exception_type: str
    exception_message: str
    backoff_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_name": self.step_name,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "exception_type": self.exception_type,
            "exception_message": self.exception_message,
            "backoff_seconds": self.backoff_seconds,
        }


@dataclass(frozen=True)
class TraceEntry:
    """Structured record of one step or error-recovery transition on the event bus."""

    sequence: int
    step_name: str
    handler_kind: str
    input_event_type: str
    input_summary: str
    output_event_type: str | None
    output_summary: str | None
    attempts: int
    retries: tuple[RetryRecord, ...] = ()
    reflection_errors: tuple[str, ...] = ()
    duration_ms: float = 0.0
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "step_name": self.step_name,
            "handler_kind": self.handler_kind,
            "input_event_type": self.input_event_type,
            "input_summary": self.input_summary,
            "output_event_type": self.output_event_type,
            "output_summary": self.output_summary,
            "attempts": self.attempts,
            "retries": [r.to_dict() for r in self.retries],
            "reflection_errors": list(self.reflection_errors),
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
        }


@dataclass
class ExecutionTrace:
    """Complete deterministic audit log of a single workflow run."""

    entries: list[TraceEntry] = field(default_factory=list)
    retry_records: list[RetryRecord] = field(default_factory=list)
    reflection_cycles: int = 0
    recoveries_used: int = 0
    total_steps: int = 0
    total_backoff_seconds: float = 0.0
    completed: bool = False
    final_result: Any = None
    failure_reason: str | None = None

    def recorded_delays(self) -> list[float]:
        """Return all retry backoff sleep durations in chronological order."""
        return [rec.backoff_seconds for rec in self.retry_records]

    def step_sequence(self) -> list[str]:
        """Return executed handler names in chronological order."""
        return [entry.step_name for entry in self.entries]

    def event_flow(self) -> list[tuple[str, str, str | None]]:
        """Return (input_event_type, step_name, output_event_type) transitions."""
        return [
            (entry.input_event_type, entry.step_name, entry.output_event_type)
            for entry in self.entries
        ]

    def all_reflection_errors(self) -> list[tuple[int, tuple[str, ...]]]:
        """Return (sequence, errors) pairs for every transition emitting reflection errors."""
        return [
            (entry.sequence, entry.reflection_errors)
            for entry in self.entries
            if entry.reflection_errors
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed": self.completed,
            "total_steps": self.total_steps,
            "reflection_cycles": self.reflection_cycles,
            "recoveries_used": self.recoveries_used,
            "total_backoff_seconds": round(self.total_backoff_seconds, 6),
            "failure_reason": self.failure_reason,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    def format_report(self) -> str:
        """Render a concise multi-line audit trace suitable for CLI output."""
        status_label = "COMPLETED" if self.completed else f"FAILED ({self.failure_reason})"
        lines = [
            f"ExecutionTrace [{status_label}] | steps={self.total_steps} "
            f"| reflections={self.reflection_cycles} | recoveries={self.recoveries_used} "
            f"| backoff={self.total_backoff_seconds:.3f}s"
        ]
        for entry in self.entries:
            out_ev = entry.output_event_type or "<none>"
            lines.append(
                f"  #{entry.sequence:02d} [{entry.status.upper()}] "
                f"{entry.input_event_type} -> {entry.step_name} (attempts={entry.attempts}) -> {out_ev}"
            )
            for retry in entry.retries:
                lines.append(
                    f"       retry {retry.attempt}/{retry.max_attempts}: "
                    f"{retry.exception_type}('{retry.exception_message}') "
                    f"backoff={retry.backoff_seconds:.3f}s"
                )
            for err in entry.reflection_errors:
                lines.append(f"       reflection: {err}")
        return "\n".join(lines)


@dataclass(frozen=True)
class WorkflowRunResult:
    """Return envelope containing the unwrapped result, StopEvent, and audit trace."""

    result: Any
    stop_event: StopEvent
    trace: ExecutionTrace


class WorkflowContext:
    """Per-run isolated state container accessible to steps declaring (event, ctx)."""

    def __init__(self, trace: ExecutionTrace) -> None:
        self.state: dict[str, Any] = {}
        self.trace = trace

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.state[key] = value


def _extract_reflection_errors(output_event: Event | None) -> tuple[str, ...]:
    """Extract structured validation error messages when a reflection event is emitted."""
    if output_event is None:
        return ()
    if getattr(output_event, "is_reflection_error", False):
        errors = getattr(output_event, "errors", ())
        if isinstance(errors, (list, tuple)):
            return tuple(str(e) for e in errors)
    return ()


async def _invoke_sleep(sleep_fn: Callable[[float], Any], delay: float) -> None:
    """Invoke a sync or async sleep callback."""
    outcome = sleep_fn(delay)
    if inspect.isawaitable(outcome):
        await outcome


class Workflow:
    """Typed async event-driven workflow engine with static validation and budgets."""

    def __init_subclass__(
        cls,
        *,
        abstract: bool = False,
        validate: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls._is_abstract_workflow = abstract
        if not abstract and validate:
            validate_workflow_graph(cls)

    def __init__(
        self,
        *,
        steps: Iterable[Callable[..., Any]] | None = None,
        max_steps: int = 50,
        max_recoveries: int = 3,
        sleep_fn: Callable[[float], Any] | None = None,
        step_retry_policies: dict[str, RetryPolicy | None] | None = None,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1.")
        if isinstance(max_recoveries, bool) or not isinstance(max_recoveries, int) or max_recoveries < 0:
            raise ValueError("max_recoveries must be an integer >= 0.")

        self._extra_steps: dict[str, StepSpec] = {}
        self._extra_error_handlers: dict[str, ErrorHandlerSpec] = {}

        if steps is not None:
            for item in steps:
                self._attach_dynamic_handler(item)

        self.max_steps = max_steps
        self.max_recoveries = max_recoveries
        self.sleep_fn: Callable[[float], Any] = sleep_fn or asyncio.sleep
        self._step_retry_overrides: dict[str, RetryPolicy | None] = dict(
            step_retry_policies or {}
        )
        self.last_trace: ExecutionTrace | None = None

        self._steps, self._error_handlers = extract_handler_specs(self)
        if self._step_retry_overrides:
            unknown = sorted(set(self._step_retry_overrides) - set(self._steps))
            if unknown:
                raise WorkflowValidationError(
                    f"step_retry_policies references unknown step(s): {', '.join(unknown)}."
                )
        self.graph_report: WorkflowGraphReport = validate_workflow_graph(self)

    def _attach_dynamic_handler(self, fn: Callable[..., Any]) -> None:
        step_spec = getattr(fn, STEP_ATTR, None)
        err_spec = getattr(fn, ERROR_HANDLER_ATTR, None)
        if isinstance(step_spec, StepSpec):
            if step_spec.name in self._extra_steps:
                raise WorkflowValidationError(f"Duplicate @step '{step_spec.name}'.")
            self._extra_steps[step_spec.name] = step_spec
        elif isinstance(err_spec, ErrorHandlerSpec):
            if err_spec.name in self._extra_error_handlers:
                raise WorkflowValidationError(f"Duplicate @catch_error '{err_spec.name}'.")
            self._extra_error_handlers[err_spec.name] = err_spec
        else:
            raise WorkflowValidationError(
                f"Handler {fn!r} must be decorated with @step or @catch_error."
            )

    def _policy_for_step(self, spec: StepSpec) -> RetryPolicy | None:
        if spec.name in self._step_retry_overrides:
            return self._step_retry_overrides[spec.name]
        if spec.retry_policy is not None and not isinstance(spec.retry_policy, RetryPolicy):
            raise WorkflowValidationError(
                f"@step '{spec.name}' retry_policy must be a RetryPolicy instance."
            )
        return spec.retry_policy

    def _bind_callable(
        self,
        fn: Callable[..., Any],
        is_method: bool,
        accepts_context: bool,
        ctx: WorkflowContext,
    ) -> Callable[[Event], Any]:
        def invoker(ev: Event) -> Any:
            args: list[Any] = []
            if is_method:
                args.append(self)
            args.append(ev)
            if accepts_context:
                args.append(ctx)
            return fn(*args)

        return invoker

    def _find_error_handler(
        self,
        step_name: str,
        exc: BaseException,
    ) -> ErrorHandlerSpec | None:
        if isinstance(
            exc,
            (WorkflowError, asyncio.CancelledError, KeyboardInterrupt, SystemExit),
        ):
            return None
        for err_spec in self._error_handlers.values():
            if err_spec.steps is not None and step_name not in err_spec.steps:
                continue
            if isinstance(exc, err_spec.exception_types):
                return err_spec
        return None

    async def run(
        self,
        start_event: StartEvent | None = None,
        **start_kwargs: Any,
    ) -> WorkflowRunResult:
        """Execute the event-driven workflow asynchronously until StopEvent is emitted."""
        if start_event is None:
            entry_event: StartEvent = StartEvent(**start_kwargs)
        else:
            if not isinstance(start_event, StartEvent):
                raise WorkflowValidationError(
                    f"Workflow.run expected a StartEvent instance, got {type(start_event).__name__}."
                )
            if start_kwargs:
                raise ValueError("Cannot pass both start_event and keyword arguments to run().")
            entry_event = start_event

        trace = ExecutionTrace()
        self.last_trace = trace
        ctx = WorkflowContext(trace=trace)
        inbox: deque[Event] = deque([entry_event])
        sequence = 0

        # Per-run RNG table keyed by step name so seeded jitter is deterministic per run
        rng_by_step: dict[str, random.Random] = {}
        for s_name, s_spec in self._steps.items():
            pol = self._policy_for_step(s_spec)
            if pol is not None:
                rng_by_step[s_name] = random.Random(pol.jitter_seed)

        while inbox:
            current_event = inbox.popleft()

            if isinstance(current_event, StopEvent):
                trace.completed = True
                trace.final_result = current_event.result
                return WorkflowRunResult(
                    result=current_event.result,
                    stop_event=current_event,
                    trace=trace,
                )

            matching_steps = [
                spec
                for spec in self._steps.values()
                if isinstance(current_event, spec.input_types)
            ]
            if not matching_steps:
                trace.failure_reason = f"No @step consumes runtime event {current_event.event_type}"
                raise WorkflowValidationError(
                    f"No @step registered to consume runtime event '{current_event.event_type}'."
                )

            for step_spec in matching_steps:
                if trace.total_steps + 1 > self.max_steps:
                    trace.failure_reason = (
                        f"Exceeded max_steps ({self.max_steps}) before '{step_spec.name}'"
                    )
                    raise WorkflowBudgetExceeded(
                        f"Workflow exceeded max_steps budget ({self.max_steps}) at step '{step_spec.name}'.",
                        budget_type="max_steps",
                        limit=self.max_steps,
                        actual=trace.total_steps + 1,
                        step_name=step_spec.name,
                        last_event=current_event,
                        trace=trace,
                    )

                trace.total_steps += 1
                sequence += 1
                emitted_events = await self._execute_step_with_policy(
                    step_spec=step_spec,
                    event=current_event,
                    ctx=ctx,
                    trace=trace,
                    sequence=sequence,
                    rng=rng_by_step.get(step_spec.name),
                )
                if trace.entries:
                    sequence = trace.entries[-1].sequence
                for emitted in emitted_events:
                    inbox.append(emitted)

        trace.failure_reason = "Event bus drained without emitting StopEvent"
        raise WorkflowValidationError("Workflow halted without producing a StopEvent.")

    async def _execute_step_with_policy(
        self,
        *,
        step_spec: StepSpec,
        event: Event,
        ctx: WorkflowContext,
        trace: ExecutionTrace,
        sequence: int,
        rng: random.Random | None,
    ) -> list[Event]:
        policy = self._policy_for_step(step_spec)
        max_attempts = policy.max_attempts if policy is not None else 1
        active_sleep = (
            policy.sleep_fn
            if (policy is not None and policy.sleep_fn is not None)
            else self.sleep_fn
        )
        call_step = self._bind_callable(
            step_spec.fn, step_spec.is_method, step_spec.accepts_context, ctx
        )

        step_retries: list[RetryRecord] = []
        started = time.perf_counter()

        for attempt in range(1, max_attempts + 1):
            try:
                emitted = await call_step(event)
                if not isinstance(emitted, Event):
                    raise WorkflowValidationError(
                        f"@step '{step_spec.name}' must return an Event instance, got {emitted!r}."
                    )
                if not isinstance(emitted, step_spec.output_types):
                    allowed = ", ".join(tp.__name__ for tp in step_spec.output_types)
                    raise WorkflowValidationError(
                        f"@step '{step_spec.name}' emitted '{emitted.event_type}', "
                        f"which is not in declared return annotation ({allowed})."
                    )

                elapsed_ms = (time.perf_counter() - started) * 1000.0
                refl_errors = _extract_reflection_errors(emitted)
                if refl_errors:
                    trace.reflection_cycles += 1

                trace.entries.append(
                    TraceEntry(
                        sequence=sequence,
                        step_name=step_spec.name,
                        handler_kind="step",
                        input_event_type=event.event_type,
                        input_summary=event.summary(),
                        output_event_type=emitted.event_type,
                        output_summary=emitted.summary(),
                        attempts=attempt,
                        retries=tuple(step_retries),
                        reflection_errors=refl_errors,
                        duration_ms=elapsed_ms,
                        status="ok",
                    )
                )
                return [emitted]

            except BaseException as exc:
                if isinstance(exc, WorkflowBudgetExceeded):
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    trace.entries.append(
                        TraceEntry(
                            sequence=sequence,
                            step_name=step_spec.name,
                            handler_kind="step",
                            input_event_type=event.event_type,
                            input_summary=event.summary(),
                            output_event_type=None,
                            output_summary=None,
                            attempts=attempt,
                            retries=tuple(step_retries),
                            duration_ms=elapsed_ms,
                            status="budget_exceeded",
                        )
                    )
                    trace.failure_reason = str(exc)
                    if exc.trace is None:
                        exc.trace = trace
                    raise

                if isinstance(
                    exc,
                    (WorkflowError, asyncio.CancelledError, KeyboardInterrupt, SystemExit),
                ):
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    trace.entries.append(
                        TraceEntry(
                            sequence=sequence,
                            step_name=step_spec.name,
                            handler_kind="step",
                            input_event_type=event.event_type,
                            input_summary=event.summary(),
                            output_event_type=None,
                            output_summary=None,
                            attempts=attempt,
                            retries=tuple(step_retries),
                            duration_ms=elapsed_ms,
                            status="failed",
                        )
                    )
                    trace.failure_reason = f"{type(exc).__name__}: {exc}"
                    raise

                if policy is not None and policy.matches(exc) and attempt < max_attempts:
                    delay = policy.compute_delay(retry_number=attempt, rng=rng)
                    record = RetryRecord(
                        step_name=step_spec.name,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        exception_type=type(exc).__name__,
                        exception_message=str(exc),
                        backoff_seconds=delay,
                    )
                    step_retries.append(record)
                    trace.retry_records.append(record)
                    trace.total_backoff_seconds = round(
                        trace.total_backoff_seconds + delay, 12
                    )
                    await _invoke_sleep(active_sleep, delay)
                    continue

                # Retries exhausted or non-retryable exception: record failed step entry
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                trace.entries.append(
                    TraceEntry(
                        sequence=sequence,
                        step_name=step_spec.name,
                        handler_kind="step",
                        input_event_type=event.event_type,
                        input_summary=event.summary(),
                        output_event_type=None,
                        output_summary=None,
                        attempts=attempt,
                        retries=tuple(step_retries),
                        duration_ms=elapsed_ms,
                        status="failed",
                    )
                )

                err_handler = self._find_error_handler(step_spec.name, exc)
                if err_handler is None:
                    trace.failure_reason = f"{type(exc).__name__}: {exc}"
                    raise

                if trace.recoveries_used >= self.max_recoveries:
                    reason = (
                        f"Exceeded max_recoveries budget ({self.max_recoveries}) after "
                        f"{type(exc).__name__} in step '{step_spec.name}'."
                    )
                    trace.failure_reason = reason
                    raise WorkflowBudgetExceeded(
                        reason,
                        budget_type="max_recoveries",
                        limit=self.max_recoveries,
                        actual=trace.recoveries_used + 1,
                        step_name=step_spec.name,
                        last_event=event,
                        trace=trace,
                    ) from exc

                trace.recoveries_used += 1
                failure_event = StepFailureEvent(
                    step_name=step_spec.name,
                    source_event=event,
                    exception=exc,
                    attempts_made=attempt,
                    recovery_number=trace.recoveries_used,
                )
                rec_started = time.perf_counter()
                call_recovery = self._bind_callable(
                    err_handler.fn,
                    err_handler.is_method,
                    err_handler.accepts_context,
                    ctx,
                )
                recovery_event = await call_recovery(failure_event)
                if not isinstance(recovery_event, Event) or not isinstance(
                    recovery_event, err_handler.output_types
                ):
                    allowed = ", ".join(tp.__name__ for tp in err_handler.output_types)
                    raise WorkflowValidationError(
                        f"@catch_error '{err_handler.name}' must return an Event in ({allowed}), "
                        f"got {recovery_event!r}."
                    )

                rec_elapsed = (time.perf_counter() - rec_started) * 1000.0
                refl_errors = _extract_reflection_errors(recovery_event)
                if refl_errors:
                    trace.reflection_cycles += 1

                trace.entries.append(
                    TraceEntry(
                        sequence=sequence + 1,
                        step_name=f"@catch_error:{err_handler.name}",
                        handler_kind="catch_error",
                        input_event_type=failure_event.event_type,
                        input_summary=failure_event.summary(),
                        output_event_type=recovery_event.event_type,
                        output_summary=recovery_event.summary(),
                        attempts=1,
                        retries=(),
                        reflection_errors=refl_errors,
                        duration_ms=rec_elapsed,
                        status="recovered",
                    )
                )
                return [recovery_event]

        raise AssertionError("Unreachable retry loop exit")

    def run_sync(
        self,
        start_event: StartEvent | None = None,
        **start_kwargs: Any,
    ) -> WorkflowRunResult:
        """Convenience synchronous entrypoint executing run() inside asyncio.run()."""
        return asyncio.run(self.run(start_event, **start_kwargs))
