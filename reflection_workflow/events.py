"""Typed event primitives, step decorators, and static workflow graph validation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields, is_dataclass
import inspect
import sys
import types
from typing import Any, Callable, Iterable, Union, get_args, get_origin, get_type_hints


class WorkflowError(Exception):
    """Base exception for all workflow definition and runtime errors."""


class WorkflowValidationError(WorkflowError):
    """Raised when a workflow or step violates typed event graph invariants."""


class Event:
    """Base class for all typed workflow events."""

    is_reflection_error: bool = False

    @property
    def event_type(self) -> str:
        """Return the concrete class name of this event."""
        return type(self).__name__

    def to_dict(self) -> dict[str, Any]:
        """Convert event attributes into a serializable dictionary representation."""
        if is_dataclass(self):
            result: dict[str, Any] = {}
            for f in fields(self):
                val = getattr(self, f.name)
                result[f.name] = _summarize_value(val)
            return result
        return {k: _summarize_value(v) for k, v in vars(self).items()}

    def summary(self, max_length: int = 120) -> str:
        """Return a concise single-line summary of the event payload for tracing."""
        payload = self.to_dict()
        if not payload:
            return f"{self.event_type}()"
        parts = [f"{k}={v!r}" for k, v in payload.items()]
        rendered = f"{self.event_type}({', '.join(parts)})"
        if len(rendered) <= max_length:
            return rendered
        return rendered[: max_length - 3] + "...)"


def _summarize_value(value: Any, max_str: int = 48) -> Any:
    """Summarize nested values safely for deterministic trace logs."""
    if isinstance(value, str):
        compact = " ".join(value.split())
        if len(compact) > max_str:
            return compact[: max_str - 3] + "..."
        return compact
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    if isinstance(value, Event):
        return value.summary(max_length=60)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        preview = [_summarize_value(item, max_str=32) for item in value[:3]]
        if len(value) > 3:
            preview.append(f"...(+{len(value) - 3} more)")
        return preview
    if isinstance(value, dict):
        items = list(value.items())[:4]
        out = {str(k): _summarize_value(v, max_str=32) for k, v in items}
        if len(value) > 4:
            out["..."] = f"+{len(value) - 4} keys"
        return out
    return repr(value)


class StartEvent(Event):
    """Initial event injected into the workflow bus to begin execution."""

    def __init__(self, data: Any = None, **kwargs: Any) -> None:
        self.data = data
        self.kwargs: dict[str, Any] = dict(kwargs)
        for key, val in kwargs.items():
            setattr(self, key, val)

    def get(self, key: str, default: Any = None) -> Any:
        """Fetch an attribute from keyword arguments or dict data."""
        if key in self.kwargs:
            return self.kwargs[key]
        if isinstance(self.data, dict) and key in self.data:
            return self.data[key]
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        if is_dataclass(self):
            return super().to_dict()
        out: dict[str, Any] = {}
        if self.data is not None:
            out["data"] = _summarize_value(self.data)
        for key, val in self.kwargs.items():
            out[key] = _summarize_value(val)
        return out

    def __repr__(self) -> str:
        if is_dataclass(self):
            return super().__repr__()
        args: list[str] = []
        if self.data is not None:
            args.append(f"data={self.data!r}")
        args.extend(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"{self.event_type}({', '.join(args)})"

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        assert isinstance(other, StartEvent)
        return self.data == other.data and self.kwargs == other.kwargs


class StopEvent(Event):
    """Terminal event halting workflow execution and carrying the final output."""

    def __init__(self, result: Any = None, **kwargs: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = dict(kwargs)
        for key, val in kwargs.items():
            setattr(self, key, val)

    def to_dict(self) -> dict[str, Any]:
        if is_dataclass(self):
            return super().to_dict()
        out: dict[str, Any] = {"result": _summarize_value(self.result)}
        for key, val in self.kwargs.items():
            out[key] = _summarize_value(val)
        return out

    def __repr__(self) -> str:
        if is_dataclass(self):
            return super().__repr__()
        args = [f"result={self.result!r}"]
        args.extend(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"{self.event_type}({', '.join(args)})"

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        assert isinstance(other, StopEvent)
        return self.result == other.result and self.kwargs == other.kwargs


@dataclass(frozen=True)
class StepFailureEvent(Event):
    """Failure envelope passed to @catch_error interceptors after retries exhaust."""

    step_name: str
    source_event: Event
    exception: BaseException
    attempts_made: int
    recovery_number: int


@dataclass(frozen=True)
class StepSpec:
    """Static metadata extracted from an @step-decorated coroutine function."""

    name: str
    fn: Callable[..., Any]
    input_types: tuple[type[Event], ...]
    output_types: tuple[type[Event], ...]
    accepts_context: bool
    is_method: bool
    retry_policy: Any = None


@dataclass(frozen=True)
class ErrorHandlerSpec:
    """Static metadata extracted from a @catch_error-decorated coroutine function."""

    name: str
    fn: Callable[..., Any]
    exception_types: tuple[type[BaseException], ...]
    output_types: tuple[type[Event], ...]
    steps: frozenset[str] | None
    accepts_context: bool
    is_method: bool


STEP_ATTR = "__workflow_step_spec__"
ERROR_HANDLER_ATTR = "__workflow_error_handler_spec__"


def _capture_caller_locals(depth: int = 2) -> dict[str, Any]:
    """Collect enclosing stack frame locals so function-scoped Event classes resolve."""
    frames: list[types.FrameType] = []
    frame = sys._getframe(depth) if hasattr(sys, "_getframe") else inspect.currentframe()
    while frame is not None:
        frames.append(frame)
        frame = frame.f_back
    merged: dict[str, Any] = {}
    for f in reversed(frames):
        merged.update(f.f_locals)
    return merged


def _collect_event_subclasses() -> dict[str, type[Event]]:
    """Build a name-to-type lookup across all currently loaded Event subclasses."""
    known: dict[str, type[Event]] = {"Event": Event}
    pending: deque[type[Event]] = deque([Event])
    while pending:
        cls = pending.popleft()
        known[cls.__name__] = cls
        for sub in cls.__subclasses__():
            pending.append(sub)
    return known


def _unpack_event_union(annotation: Any, context_desc: str) -> tuple[type[Event], ...]:
    """Unpack an Event class or Union of Event classes and validate every branch."""
    origin = get_origin(annotation)
    if origin is not None and getattr(origin, "__name__", "") == "Annotated":
        args = get_args(annotation)
        if not args:
            raise WorkflowValidationError(f"{context_desc}: empty Annotated type.")
        return _unpack_event_union(args[0], context_desc)

    if origin in (Union, types.UnionType):
        branches: list[type[Event]] = []
        for branch in get_args(annotation):
            for unpacked in _unpack_event_union(branch, context_desc):
                if unpacked not in branches:
                    branches.append(unpacked)
        if not branches:
            raise WorkflowValidationError(f"{context_desc}: empty Union annotation.")
        return tuple(branches)

    if annotation is type(None) or annotation is None:
        raise WorkflowValidationError(
            f"{context_desc}: None is not a valid Event type; steps must consume and emit Event subclasses."
        )

    if not isinstance(annotation, type) or not issubclass(annotation, Event):
        raise WorkflowValidationError(
            f"{context_desc}: expected an Event subclass or Union of Event subclasses, got {annotation!r}."
        )

    if annotation is Event:
        raise WorkflowValidationError(
            f"{context_desc}: concrete Event subclass required rather than base Event."
        )

    return (annotation,)


def _resolve_hints(fn: Callable[..., Any], extra_locals: dict[str, Any]) -> dict[str, Any]:
    """Resolve type annotations on fn using globals, known Event types, and caller locals."""
    localns = _collect_event_subclasses()
    localns.update(extra_locals)
    try:
        return get_type_hints(fn, globalns=getattr(fn, "__globals__", None), localns=localns)
    except Exception as exc:
        raise WorkflowValidationError(
            f"Failed to resolve type annotations on '{fn.__name__}': {exc}"
        ) from exc


def _inspect_handler_parameters(
    fn: Callable[..., Any],
    decorator_name: str,
) -> tuple[bool, str, bool]:
    """Validate handler parameter structure and return (is_method, event_param_name, accepts_context)."""
    if not inspect.iscoroutinefunction(fn):
        raise WorkflowValidationError(
            f"@{decorator_name} handler '{fn.__name__}' must be declared with 'async def'."
        )

    sig = inspect.signature(fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not params:
        raise WorkflowValidationError(
            f"@{decorator_name} handler '{fn.__name__}' must accept an event parameter."
        )

    is_method = params[0].name in ("self", "cls")
    remaining = params[1:] if is_method else params

    if len(remaining) not in (1, 2):
        raise WorkflowValidationError(
            f"@{decorator_name} handler '{fn.__name__}' must accept (event) or (event, ctx), "
            f"got {len(remaining)} non-self positional parameter(s)."
        )

    event_param_name = remaining[0].name
    accepts_context = len(remaining) == 2
    return is_method, event_param_name, accepts_context


def step(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    retry_policy: Any = None,
) -> Any:
    """Decorate an async workflow step and validate its input/output Event annotations."""
    caller_locals = _capture_caller_locals(depth=2)

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        step_name = name or target.__name__
        is_method, event_param, accepts_context = _inspect_handler_parameters(target, "step")
        hints = _resolve_hints(target, caller_locals)

        if event_param not in hints:
            raise WorkflowValidationError(
                f"@step '{step_name}' is missing a type annotation for event parameter '{event_param}'."
            )
        if "return" not in hints:
            raise WorkflowValidationError(
                f"@step '{step_name}' is missing a return Event type annotation."
            )

        input_types = _unpack_event_union(
            hints[event_param], f"@step '{step_name}' input parameter '{event_param}'"
        )
        for in_type in input_types:
            if issubclass(in_type, StopEvent):
                raise WorkflowValidationError(
                    f"@step '{step_name}' cannot consume terminal event '{in_type.__name__}'."
                )
            if issubclass(in_type, StepFailureEvent):
                raise WorkflowValidationError(
                    f"@step '{step_name}' cannot consume StepFailureEvent directly; use @catch_error."
                )

        output_types = _unpack_event_union(
            hints["return"], f"@step '{step_name}' return annotation"
        )
        for out_type in output_types:
            if issubclass(out_type, StepFailureEvent):
                raise WorkflowValidationError(
                    f"@step '{step_name}' cannot emit reserved StepFailureEvent."
                )

        spec = StepSpec(
            name=step_name,
            fn=target,
            input_types=input_types,
            output_types=output_types,
            accepts_context=accepts_context,
            is_method=is_method,
            retry_policy=retry_policy,
        )
        setattr(target, STEP_ATTR, spec)
        return target

    if fn is not None:
        return decorator(fn)
    return decorator


def catch_error(
    fn: Callable[..., Any] | None = None,
    *,
    exception_types: tuple[type[BaseException], ...] = (Exception,),
    steps: Iterable[str] | None = None,
    name: str | None = None,
) -> Any:
    """Decorate an async recovery interceptor handling exhausted step exceptions."""
    caller_locals = _capture_caller_locals(depth=2)

    if not exception_types or not all(
        isinstance(exc_tp, type) and issubclass(exc_tp, BaseException)
        for exc_tp in exception_types
    ):
        raise WorkflowValidationError(
            "@catch_error 'exception_types' must be a non-empty tuple of BaseException subclasses."
        )

    step_filter = frozenset(steps) if steps is not None else None

    def decorator(target: Callable[..., Any]) -> Callable[..., Any]:
        handler_name = name or target.__name__
        is_method, event_param, accepts_context = _inspect_handler_parameters(
            target, "catch_error"
        )
        hints = _resolve_hints(target, caller_locals)

        if event_param not in hints:
            raise WorkflowValidationError(
                f"@catch_error '{handler_name}' is missing a type annotation for '{event_param}'."
            )
        if "return" not in hints:
            raise WorkflowValidationError(
                f"@catch_error '{handler_name}' is missing a return Event type annotation."
            )

        in_types = _unpack_event_union(
            hints[event_param], f"@catch_error '{handler_name}' parameter '{event_param}'"
        )
        if in_types != (StepFailureEvent,):
            raise WorkflowValidationError(
                f"@catch_error '{handler_name}' parameter '{event_param}' must be annotated as StepFailureEvent."
            )

        output_types = _unpack_event_union(
            hints["return"], f"@catch_error '{handler_name}' return annotation"
        )

        spec = ErrorHandlerSpec(
            name=handler_name,
            fn=target,
            exception_types=tuple(exception_types),
            output_types=output_types,
            steps=step_filter,
            accepts_context=accepts_context,
            is_method=is_method,
        )
        setattr(target, ERROR_HANDLER_ATTR, spec)
        return target

    if fn is not None:
        return decorator(fn)
    return decorator


@dataclass(frozen=True)
class WorkflowGraphReport:
    """Static reachability and contract summary produced by validate_workflow_graph."""

    step_names: tuple[str, ...]
    error_handler_names: tuple[str, ...]
    start_consumers: tuple[str, ...]
    stop_producers: tuple[str, ...]
    edges: tuple[tuple[str, str, str], ...]


def extract_handler_specs(
    target: Any,
) -> tuple[dict[str, StepSpec], dict[str, ErrorHandlerSpec]]:
    """Extract StepSpec and ErrorHandlerSpec mappings from a class, instance, or iterable."""
    steps: dict[str, StepSpec] = {}
    error_handlers: dict[str, ErrorHandlerSpec] = {}

    if isinstance(target, (list, tuple, set)):
        for item in target:
            step_spec = item if isinstance(item, StepSpec) else getattr(item, STEP_ATTR, None)
            err_spec = (
                item
                if isinstance(item, ErrorHandlerSpec)
                else getattr(item, ERROR_HANDLER_ATTR, None)
            )
            if step_spec is not None:
                if step_spec.name in steps:
                    raise WorkflowValidationError(f"Duplicate @step name '{step_spec.name}'.")
                steps[step_spec.name] = step_spec
            elif err_spec is not None:
                if err_spec.name in error_handlers:
                    raise WorkflowValidationError(
                        f"Duplicate @catch_error name '{err_spec.name}'."
                    )
                error_handlers[err_spec.name] = err_spec
            else:
                raise WorkflowValidationError(
                    f"Callable {item!r} is neither decorated with @step nor @catch_error."
                )
        return steps, error_handlers

    cls = target if isinstance(target, type) else type(target)
    seen_attrs: set[str] = set()
    for base in cls.__mro__:
        for attr_name, raw_attr in base.__dict__.items():
            if attr_name in seen_attrs:
                continue
            seen_attrs.add(attr_name)
            fn = raw_attr.__func__ if isinstance(raw_attr, (staticmethod, classmethod)) else raw_attr
            step_spec = getattr(fn, STEP_ATTR, None)
            if isinstance(step_spec, StepSpec):
                if step_spec.name in steps and step_spec.name != attr_name:
                    raise WorkflowValidationError(f"Duplicate @step name '{step_spec.name}'.")
                steps[step_spec.name] = step_spec
            err_spec = getattr(fn, ERROR_HANDLER_ATTR, None)
            if isinstance(err_spec, ErrorHandlerSpec):
                if err_spec.name in error_handlers and err_spec.name != attr_name:
                    raise WorkflowValidationError(
                        f"Duplicate @catch_error name '{err_spec.name}'."
                    )
                error_handlers[err_spec.name] = err_spec

    # Include any dynamically registered handlers on an instance
    if not isinstance(target, type):
        extra_steps = getattr(target, "_extra_steps", None) or {}
        for s_name, s_spec in extra_steps.items():
            steps[s_name] = s_spec
        extra_err = getattr(target, "_extra_error_handlers", None) or {}
        for e_name, e_spec in extra_err.items():
            error_handlers[e_name] = e_spec

    return steps, error_handlers


def _event_matches(emitted_type: type[Event], consumed_type: type[Event]) -> bool:
    """Return True when an emitted Event type can satisfy a consumer's input type."""
    return issubclass(emitted_type, consumed_type)


def validate_workflow_graph(target: Any) -> WorkflowGraphReport:
    """Statically validate workflow event contracts, reachability, and termination paths.

    Checks enforced:
    1. At least one @step exists and at least one @step consumes StartEvent.
    2. At least one @step or @catch_error produces StopEvent.
    3. Any @catch_error step filter references valid @step names.
    4. Every @step is forward-reachable from StartEvent (including via @catch_error edges).
    5. Every non-StopEvent emitted by any step or @catch_error has at least one @step consumer.
    6. Every reachable step has a directed path capable of reaching StopEvent (no trap cycles).
    """
    steps, error_handlers = extract_handler_specs(target)

    if not steps:
        raise WorkflowValidationError("Workflow defines no @step handlers.")

    # Validate @catch_error step filters refer to known steps
    for err_name, err_spec in error_handlers.items():
        if err_spec.steps is not None:
            unknown = sorted(err_spec.steps - set(steps.keys()))
            if unknown:
                raise WorkflowValidationError(
                    f"@catch_error '{err_name}' references unknown step(s): {', '.join(unknown)}."
                )

    # 1. StartEvent consumers
    start_consumers = [
        s_name
        for s_name, s_spec in steps.items()
        if any(_event_matches(StartEvent, in_tp) or issubclass(in_tp, StartEvent) for in_tp in s_spec.input_types)
    ]
    if not start_consumers:
        raise WorkflowValidationError(
            "Workflow has no @step consuming StartEvent (missing entry point)."
        )

    # 2. StopEvent producers (steps or error handlers)
    stop_step_producers = [
        s_name
        for s_name, s_spec in steps.items()
        if any(issubclass(out_tp, StopEvent) for out_tp in s_spec.output_types)
    ]
    stop_err_producers = [
        f"@catch_error:{e_name}"
        for e_name, e_spec in error_handlers.items()
        if any(issubclass(out_tp, StopEvent) for out_tp in e_spec.output_types)
    ]
    all_stop_producers = stop_step_producers + stop_err_producers
    if not all_stop_producers:
        raise WorkflowValidationError(
            "Workflow has no handler producing StopEvent (no termination point)."
        )

    # Build event -> consuming steps lookup
    def consumers_for(event_tp: type[Event]) -> list[str]:
        return [
            s_name
            for s_name, s_spec in steps.items()
            if any(_event_matches(event_tp, in_tp) for in_tp in s_spec.input_types)
        ]

    # 3. Check for dead-end unhandled non-Stop events across all handlers
    unhandled_details: list[str] = []
    for s_name, s_spec in steps.items():
        for out_tp in s_spec.output_types:
            if issubclass(out_tp, StopEvent):
                continue
            if not consumers_for(out_tp):
                unhandled_details.append(f"{s_name} -> {out_tp.__name__}")
    for e_name, e_spec in error_handlers.items():
        for out_tp in e_spec.output_types:
            if issubclass(out_tp, StopEvent):
                continue
            if not consumers_for(out_tp):
                unhandled_details.append(f"@catch_error:{e_name} -> {out_tp.__name__}")
    if unhandled_details:
        raise WorkflowValidationError(
            "Unhandled non-StopEvent emission(s) with no consuming @step: "
            + ", ".join(unhandled_details)
        )

    # Build directed graph over nodes: step names and "@catch_error:<name>"
    # Edge: producer_node -> (event_name, target_node) where target_node can be "<step>" or "__STOP__"
    STOP_NODE = "__STOP__"
    adjacency: dict[str, set[str]] = {s_name: set() for s_name in steps}
    reverse_adj: dict[str, set[str]] = {s_name: set() for s_name in steps}
    reverse_adj[STOP_NODE] = set()
    recorded_edges: list[tuple[str, str, str]] = []

    for e_name in error_handlers:
        node = f"@catch_error:{e_name}"
        adjacency[node] = set()
        reverse_adj[node] = set()

    for s_name, s_spec in steps.items():
        for out_tp in s_spec.output_types:
            if issubclass(out_tp, StopEvent):
                adjacency[s_name].add(STOP_NODE)
                reverse_adj[STOP_NODE].add(s_name)
                recorded_edges.append((s_name, out_tp.__name__, STOP_NODE))
            else:
                for target_step in consumers_for(out_tp):
                    adjacency[s_name].add(target_step)
                    reverse_adj[target_step].add(s_name)
                    recorded_edges.append((s_name, out_tp.__name__, target_step))

        # Connect step to any @catch_error handler covering it
        for e_name, e_spec in error_handlers.items():
            if e_spec.steps is None or s_name in e_spec.steps:
                err_node = f"@catch_error:{e_name}"
                adjacency[s_name].add(err_node)
                reverse_adj[err_node].add(s_name)
                recorded_edges.append((s_name, StepFailureEvent.__name__, err_node))

    for e_name, e_spec in error_handlers.items():
        err_node = f"@catch_error:{e_name}"
        for out_tp in e_spec.output_types:
            if issubclass(out_tp, StopEvent):
                adjacency[err_node].add(STOP_NODE)
                reverse_adj[STOP_NODE].add(err_node)
                recorded_edges.append((err_node, out_tp.__name__, STOP_NODE))
            else:
                for target_step in consumers_for(out_tp):
                    adjacency[err_node].add(target_step)
                    reverse_adj[target_step].add(err_node)
                    recorded_edges.append((err_node, out_tp.__name__, target_step))

    # 4. Forward BFS from StartEvent consumers
    reachable_nodes: set[str] = set(start_consumers)
    frontier: deque[str] = deque(start_consumers)
    while frontier:
        current = frontier.popleft()
        if current == STOP_NODE:
            continue
        for nxt in adjacency.get(current, ()):
            if nxt not in reachable_nodes:
                reachable_nodes.add(nxt)
                frontier.append(nxt)

    unreachable_steps = sorted(set(steps.keys()) - reachable_nodes)
    if unreachable_steps:
        raise WorkflowValidationError(
            "Unreachable @step handler(s) from StartEvent: " + ", ".join(unreachable_steps)
        )

    if STOP_NODE not in reachable_nodes:
        raise WorkflowValidationError(
            "No path from StartEvent reaches StopEvent."
        )

    # 5. Backward BFS from STOP_NODE to ensure no reachable step is trapped in an infinite sink cycle
    can_reach_stop: set[str] = {STOP_NODE}
    back_frontier: deque[str] = deque([STOP_NODE])
    while back_frontier:
        current = back_frontier.popleft()
        for prev in reverse_adj.get(current, ()):
            if prev not in can_reach_stop:
                can_reach_stop.add(prev)
                back_frontier.append(prev)

    trapped_steps = sorted(
        s_name for s_name in steps if s_name in reachable_nodes and s_name not in can_reach_stop
    )
    if trapped_steps:
        raise WorkflowValidationError(
            "Step(s) have no path to StopEvent (inescapable cycle): "
            + ", ".join(trapped_steps)
        )

    return WorkflowGraphReport(
        step_names=tuple(steps.keys()),
        error_handler_names=tuple(error_handlers.keys()),
        start_consumers=tuple(start_consumers),
        stop_producers=tuple(all_stop_producers),
        edges=tuple(recorded_edges),
    )
