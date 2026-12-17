"""Declarative JSON schema validation and cyclical reflection extraction workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import math
import re
from typing import Any, Callable, Protocol

from .engine import (
    RetryPolicy,
    Workflow,
    WorkflowBudgetExceeded,
    WorkflowContext,
)
from .events import (
    ErrorHandlerSpec,
    Event,
    StartEvent,
    StepFailureEvent,
    StopEvent,
    catch_error,
    step,
)

_TYPE_ALIASES: dict[Any, str] = {
    "str": "string",
    "string": "string",
    str: "string",
    "int": "integer",
    "integer": "integer",
    int: "integer",
    "float": "number",
    "number": "number",
    float: "number",
    "bool": "boolean",
    "boolean": "boolean",
    bool: "boolean",
    "list": "array",
    "array": "array",
    list: "array",
    "dict": "object",
    "object": "object",
    dict: "object",
}

_FENCED_BLOCK_RE = re.compile(
    r"^\s*```(?:json|JSON)?\s*\n(.*?)\n\s*```\s*$",
    re.DOTALL,
)


@dataclass(frozen=True)
class ExtractionDone(Event):
    """Emitted by the extract step carrying candidate raw JSON text."""

    raw_output: str
    attempt: int = 1
    source_text: str = ""
    prompt_used: str = ""


@dataclass(frozen=True)
class ValidationErrorEvent(Event):
    """Emitted when JSON parsing or schema constraints fail, routing back to extract."""

    errors: list[str]
    raw_output: str
    attempt: int
    source_text: str = ""
    critique_prompt: str = ""
    from_error_recovery: bool = False

    @property
    def is_reflection_error(self) -> bool:  # type: ignore[override]
        return not self.from_error_recovery


@dataclass
class FieldSpec:
    """Declarative type and value constraint specification for a single field."""

    name: str
    field_type: str | type
    required: bool = True
    nullable: bool = False
    description: str = ""
    min_value: int | float | None = None
    max_value: int | float | None = None
    exclusive_min: int | float | None = None
    exclusive_max: int | float | None = None
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    enum: tuple[Any, ...] | list[Any] | set[Any] | None = None
    nested_schema: SchemaSpec | None = None
    items: FieldSpec | None = None
    min_items: int | None = None
    max_items: int | None = None
    unique_items: bool = False

    def __post_init__(self) -> None:
        normalized = _TYPE_ALIASES.get(self.field_type)
        if normalized is None:
            raise ValueError(
                f"Unsupported field_type {self.field_type!r} on field '{self.name}'."
            )
        self.field_type = normalized
        if self.enum is not None:
            enum_tuple = tuple(self.enum)
            if not enum_tuple:
                raise ValueError(f"Field '{self.name}' enum cannot be empty.")
            self.enum = enum_tuple
        if self.pattern is not None:
            re.compile(self.pattern)
        if self.field_type == "object" and self.nested_schema is not None:
            if not isinstance(self.nested_schema, SchemaSpec):
                raise ValueError(
                    f"Field '{self.name}' nested_schema must be a SchemaSpec instance."
                )
        if self.field_type == "array" and self.items is not None:
            if not isinstance(self.items, FieldSpec):
                raise ValueError(
                    f"Field '{self.name}' items must be a FieldSpec instance."
                )

    def to_json_schema(self) -> dict[str, Any]:
        """Export this field specification as a JSON Schema property dictionary."""
        out: dict[str, Any] = {"type": self.field_type}
        if self.nullable:
            out["type"] = [self.field_type, "null"]
        if self.description:
            out["description"] = self.description
        if self.min_value is not None:
            out["minimum"] = self.min_value
        if self.max_value is not None:
            out["maximum"] = self.max_value
        if self.exclusive_min is not None:
            out["exclusiveMinimum"] = self.exclusive_min
        if self.exclusive_max is not None:
            out["exclusiveMaximum"] = self.exclusive_max
        if self.min_length is not None:
            out["minLength"] = self.min_length
        if self.max_length is not None:
            out["maxLength"] = self.max_length
        if self.pattern is not None:
            out["pattern"] = self.pattern
        if self.enum is not None:
            out["enum"] = list(self.enum)
        if self.field_type == "object" and self.nested_schema is not None:
            nested = self.nested_schema.to_json_schema()
            nested.pop("title", None)
            out.update(nested)
            if self.nullable:
                out["type"] = ["object", "null"]
        if self.field_type == "array":
            if self.items is not None:
                out["items"] = self.items.to_json_schema()
            if self.min_items is not None:
                out["minItems"] = self.min_items
            if self.max_items is not None:
                out["maxItems"] = self.max_items
            if self.unique_items:
                out["uniqueItems"] = True
        return out


@dataclass
class SchemaSpec:
    """Declarative object schema with recursive field constraints and custom checks."""

    name: str
    fields: tuple[FieldSpec, ...] | list[FieldSpec]
    description: str = ""
    allow_additional_properties: bool = False
    custom_validators: tuple[Callable[[dict[str, Any]], list[str]], ...] | list[
        Callable[[dict[str, Any]], list[str]]
    ] = ()

    def __post_init__(self) -> None:
        self.fields = tuple(self.fields)
        self.custom_validators = tuple(self.custom_validators)
        seen: set[str] = set()
        for f in self.fields:
            if not isinstance(f, FieldSpec):
                raise ValueError(f"Expected FieldSpec in SchemaSpec '{self.name}', got {f!r}.")
            if f.name in seen:
                raise ValueError(f"Duplicate field '{f.name}' in SchemaSpec '{self.name}'.")
            seen.add(f.name)

    def to_json_schema(self) -> dict[str, Any]:
        """Export this schema as a standard JSON Schema dictionary."""
        properties = {f.name: f.to_json_schema() for f in self.fields}
        required = [f.name for f in self.fields if f.required]
        schema: dict[str, Any] = {
            "title": self.name,
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": self.allow_additional_properties,
        }
        if self.description:
            schema["description"] = self.description
        return schema

    @classmethod
    def from_json_schema(
        cls,
        raw: dict[str, Any],
        name: str | None = None,
    ) -> SchemaSpec:
        """Construct a SchemaSpec recursively from a JSON Schema dictionary."""
        if not isinstance(raw, dict):
            raise ValueError("JSON schema must be a dict.")
        schema_name = name or str(raw.get("title") or "ExtractedObject")
        props = raw.get("properties", {})
        if not isinstance(props, dict):
            raise ValueError("JSON schema 'properties' must be a dict.")
        required_set = set(raw.get("required", []))
        allow_extra = bool(raw.get("additionalProperties", False))

        parsed_fields: list[FieldSpec] = []
        for prop_name, prop_def in props.items():
            parsed_fields.append(
                cls._field_from_json_schema(
                    prop_name,
                    prop_def,
                    required=(prop_name in required_set),
                )
            )
        return cls(
            name=schema_name,
            fields=parsed_fields,
            description=str(raw.get("description", "")),
            allow_additional_properties=allow_extra,
        )

    @classmethod
    def _field_from_json_schema(
        cls,
        prop_name: str,
        prop_def: dict[str, Any],
        *,
        required: bool,
    ) -> FieldSpec:
        raw_type = prop_def.get("type", "string")
        nullable = False
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            nullable = "null" in raw_type
            raw_type = non_null[0] if non_null else "string"

        nested_schema: SchemaSpec | None = None
        if raw_type == "object" and "properties" in prop_def:
            nested_schema = cls.from_json_schema(prop_def, name=prop_name)

        item_spec: FieldSpec | None = None
        if raw_type == "array" and isinstance(prop_def.get("items"), dict):
            item_spec = cls._field_from_json_schema(
                f"{prop_name}_item",
                prop_def["items"],
                required=True,
            )

        return FieldSpec(
            name=prop_name,
            field_type=raw_type,
            required=required,
            nullable=nullable,
            description=str(prop_def.get("description", "")),
            min_value=prop_def.get("minimum"),
            max_value=prop_def.get("maximum"),
            exclusive_min=prop_def.get("exclusiveMinimum"),
            exclusive_max=prop_def.get("exclusiveMaximum"),
            min_length=prop_def.get("minLength"),
            max_length=prop_def.get("maxLength"),
            pattern=prop_def.get("pattern"),
            enum=prop_def.get("enum"),
            nested_schema=nested_schema,
            items=item_spec,
            min_items=prop_def.get("minItems"),
            max_items=prop_def.get("maxItems"),
            unique_items=bool(prop_def.get("uniqueItems", False)),
        )


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of parsing and validating candidate structured JSON text."""

    is_valid: bool
    data: dict[str, Any] | None
    errors: list[str]


def _reject_nonstandard_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant '{token}' is not permitted")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _enum_contains(allowed: tuple[Any, ...], candidate: Any) -> bool:
    for item in allowed:
        if isinstance(item, bool) or isinstance(candidate, bool):
            if type(item) is type(candidate) and item == candidate:
                return True
        elif _is_strict_number(item) and _is_strict_number(candidate):
            if item == candidate:
                return True
        elif type(item) is type(candidate) and item == candidate:
            return True
    return False


class SchemaValidator:
    """Recursive JSON parser and declarative field-constraint validator."""

    def __init__(
        self,
        schema: SchemaSpec | dict[str, Any],
        *,
        allow_markdown_fences: bool = True,
    ) -> None:
        if isinstance(schema, dict):
            self.schema = SchemaSpec.from_json_schema(schema)
        elif isinstance(schema, SchemaSpec):
            self.schema = schema
        else:
            raise TypeError(f"Expected SchemaSpec or dict, got {type(schema).__name__}.")
        self.allow_markdown_fences = allow_markdown_fences

    def strip_fences(self, raw_text: str) -> str:
        """Unwrap optional ```json ... ``` markdown code fences around JSON output."""
        if not self.allow_markdown_fences:
            return raw_text.strip()
        match = _FENCED_BLOCK_RE.match(raw_text)
        if match:
            return match.group(1).strip()
        return raw_text.strip()

    def validate_json(self, raw_output: str) -> ValidationResult:
        """Parse raw JSON text and validate against all recursive field constraints."""
        if not isinstance(raw_output, str) or not raw_output.strip():
            return ValidationResult(
                is_valid=False,
                data=None,
                errors=["JSON syntax error: output is empty."],
            )

        candidate_text = self.strip_fences(raw_output)
        try:
            parsed = json.loads(
                candidate_text,
                parse_constant=_reject_nonstandard_constant,
            )
        except json.JSONDecodeError as exc:
            return ValidationResult(
                is_valid=False,
                data=None,
                errors=[
                    f"JSON syntax error at line {exc.lineno}, column {exc.colno}: {exc.msg}"
                ],
            )
        except ValueError as exc:
            return ValidationResult(
                is_valid=False,
                data=None,
                errors=[f"JSON syntax error: {exc}"],
            )

        if not isinstance(parsed, dict):
            return ValidationResult(
                is_valid=False,
                data=None,
                errors=[
                    f"$: expected top-level JSON object (dict), got {type(parsed).__name__}."
                ],
            )

        errors = self.validate_object(parsed, self.schema, path="$")
        if errors:
            return ValidationResult(is_valid=False, data=None, errors=errors)
        return ValidationResult(is_valid=True, data=parsed, errors=[])

    def validate_object(
        self,
        obj: dict[str, Any],
        schema: SchemaSpec,
        *,
        path: str = "$",
    ) -> list[str]:
        """Validate a parsed dictionary against a SchemaSpec at JSONPath `path`."""
        errors: list[str] = []
        known_names = {f.name for f in schema.fields}

        for spec in schema.fields:
            field_path = f"{path}.{spec.name}"
            if spec.name not in obj:
                if spec.required:
                    errors.append(
                        f"{field_path}: missing required field (expected {spec.field_type})."
                    )
                continue
            errors.extend(self._validate_value(obj[spec.name], spec, path=field_path))

        if not schema.allow_additional_properties:
            for extra_key in obj:
                if extra_key not in known_names:
                    errors.append(
                        f"{path}.{extra_key}: unexpected field not permitted by schema '{schema.name}'."
                    )

        if not errors and schema.custom_validators:
            for validator_fn in schema.custom_validators:
                for msg in validator_fn(obj):
                    errors.append(f"{path}: {msg}")

        return errors

    def _validate_value(
        self,
        value: Any,
        spec: FieldSpec,
        *,
        path: str,
    ) -> list[str]:
        if value is None:
            if spec.nullable:
                return []
            return [f"{path}: null value is not allowed (expected {spec.field_type})."]

        errors: list[str] = []
        ftype = spec.field_type

        if ftype == "string":
            if not isinstance(value, str):
                return [
                    f"{path}: expected string, got {type(value).__name__} ({value!r})."
                ]
            if spec.min_length is not None and len(value) < spec.min_length:
                errors.append(
                    f"{path}: string length {len(value)} is below min_length {spec.min_length}."
                )
            if spec.max_length is not None and len(value) > spec.max_length:
                errors.append(
                    f"{path}: string length {len(value)} exceeds max_length {spec.max_length}."
                )
            if spec.pattern is not None and re.fullmatch(spec.pattern, value) is None:
                errors.append(
                    f"{path}: value {value!r} does not match required pattern {spec.pattern!r}."
                )

        elif ftype == "integer":
            if not _is_strict_int(value):
                return [
                    f"{path}: expected integer, got {type(value).__name__} ({value!r})."
                ]
            errors.extend(self._check_numeric_bounds(value, spec, path))

        elif ftype == "number":
            if not _is_strict_number(value):
                return [
                    f"{path}: expected finite number, got {type(value).__name__} ({value!r})."
                ]
            errors.extend(self._check_numeric_bounds(float(value), spec, path))

        elif ftype == "boolean":
            if not isinstance(value, bool):
                return [
                    f"{path}: expected boolean, got {type(value).__name__} ({value!r})."
                ]

        elif ftype == "object":
            if not isinstance(value, dict):
                return [
                    f"{path}: expected object, got {type(value).__name__} ({value!r})."
                ]
            if spec.nested_schema is not None:
                errors.extend(
                    self.validate_object(value, spec.nested_schema, path=path)
                )

        elif ftype == "array":
            if not isinstance(value, list):
                return [
                    f"{path}: expected array, got {type(value).__name__} ({value!r})."
                ]
            if spec.min_items is not None and len(value) < spec.min_items:
                errors.append(
                    f"{path}: array length {len(value)} is below min_items {spec.min_items}."
                )
            if spec.max_items is not None and len(value) > spec.max_items:
                errors.append(
                    f"{path}: array length {len(value)} exceeds max_items {spec.max_items}."
                )
            if spec.unique_items:
                serialized = [json.dumps(item, sort_keys=True, default=repr) for item in value]
                if len(set(serialized)) != len(serialized):
                    errors.append(f"{path}: array elements must be unique.")
            if spec.items is not None:
                for idx, elem in enumerate(value):
                    errors.extend(
                        self._validate_value(elem, spec.items, path=f"{path}[{idx}]")
                    )

        if spec.enum is not None:
            assert isinstance(spec.enum, tuple)
            if not _enum_contains(spec.enum, value):
                allowed_str = ", ".join(repr(v) for v in spec.enum)
                errors.append(
                    f"{path}: value {value!r} is not in allowed enum {{{allowed_str}}}."
                )

        return errors

    @staticmethod
    def _check_numeric_bounds(
        num: int | float,
        spec: FieldSpec,
        path: str,
    ) -> list[str]:
        errs: list[str] = []
        if spec.min_value is not None and num < spec.min_value:
            errs.append(
                f"{path}: value {num} is below minimum {spec.min_value}."
            )
        if spec.max_value is not None and num > spec.max_value:
            errs.append(
                f"{path}: value {num} exceeds maximum {spec.max_value}."
            )
        if spec.exclusive_min is not None and num <= spec.exclusive_min:
            errs.append(
                f"{path}: value {num} must be strictly greater than {spec.exclusive_min}."
            )
        if spec.exclusive_max is not None and num >= spec.exclusive_max:
            errs.append(
                f"{path}: value {num} must be strictly less than {spec.exclusive_max}."
            )
        return errs


@dataclass(frozen=True)
class ExtractionRequest:
    """Structured prompt and reflection feedback context passed to an extraction backend."""

    source_text: str
    prompt: str
    schema: SchemaSpec
    attempt: int
    previous_output: str | None = None
    validation_errors: tuple[str, ...] = ()


class ExtractionBackend(Protocol):
    """Protocol implemented by sync or async LLM / rule-based extraction backends."""

    def extract(self, request: ExtractionRequest) -> Any:
        ...


def build_initial_prompt(source_text: str, schema: SchemaSpec) -> str:
    """Build the first-attempt extraction prompt with explicit JSON Schema rules."""
    schema_json = json.dumps(schema.to_json_schema(), indent=2)
    return (
        f"Extract structured data from the source text into a valid JSON object "
        f"conforming strictly to schema '{schema.name}'.\n\n"
        f"JSON SCHEMA:\n{schema_json}\n\n"
        f"SOURCE TEXT:\n{source_text}\n\n"
        f"Respond ONLY with a single valid JSON object and no extra commentary."
    )


def build_reflection_prompt(
    *,
    source_text: str,
    schema: SchemaSpec,
    previous_output: str,
    errors: list[str] | tuple[str, ...],
    attempt: int,
) -> str:
    """Build a reflection critique prompt incorporating prior output and validation errors."""
    schema_json = json.dumps(schema.to_json_schema(), indent=2)
    bullet_errors = "\n".join(f"  - {err}" for err in errors)
    return (
        f"Reflection Repair Attempt #{attempt}: Your previous JSON extraction failed validation.\n\n"
        f"VALIDATION ERRORS TO FIX:\n{bullet_errors}\n\n"
        f"PREVIOUS INVALID OUTPUT:\n{previous_output}\n\n"
        f"TARGET JSON SCHEMA:\n{schema_json}\n\n"
        f"ORIGINAL SOURCE TEXT:\n{source_text}\n\n"
        f"Repair every listed syntax or constraint violation while keeping valid fields intact. "
        f"Respond ONLY with the corrected JSON object."
    )


class StructuredExtractionWorkflow(Workflow):
    """Cyclical event-driven extraction workflow with validation-reflection repair."""

    def __init__(
        self,
        *,
        schema: SchemaSpec | dict[str, Any],
        extractor: ExtractionBackend | Callable[[ExtractionRequest], Any],
        max_reflection_cycles: int = 3,
        retry_policy: RetryPolicy | None = None,
        max_recoveries: int = 2,
        max_steps: int = 50,
        sleep_fn: Callable[[float], Any] | None = None,
        allow_markdown_fences: bool = True,
        recovery_exception_types: tuple[type[BaseException], ...] | None = None,
    ) -> None:
        if (
            isinstance(max_reflection_cycles, bool)
            or not isinstance(max_reflection_cycles, int)
            or max_reflection_cycles < 0
        ):
            raise ValueError("max_reflection_cycles must be an integer >= 0.")
        if recovery_exception_types is not None:
            if not recovery_exception_types or not all(
                isinstance(tp, type) and issubclass(tp, BaseException)
                for tp in recovery_exception_types
            ):
                raise ValueError(
                    "recovery_exception_types must be a non-empty tuple of BaseException subclasses."
                )

        self.validator = SchemaValidator(
            schema,
            allow_markdown_fences=allow_markdown_fences,
        )
        self.schema = self.validator.schema
        self.extractor = extractor
        self.max_reflection_cycles = max_reflection_cycles

        default_policy = retry_policy or RetryPolicy(
            exception_types=(TimeoutError, ConnectionError, RuntimeError),
            max_attempts=3,
            base_delay=0.2,
            multiplier=2.0,
        )
        super().__init__(
            max_steps=max_steps,
            max_recoveries=max_recoveries,
            sleep_fn=sleep_fn,
            step_retry_policies={"extract": default_policy},
        )
        if recovery_exception_types is not None:
            orig = self._error_handlers["recover_extraction_failure"]
            self._error_handlers["recover_extraction_failure"] = ErrorHandlerSpec(
                name=orig.name,
                fn=orig.fn,
                exception_types=tuple(recovery_exception_types),
                output_types=orig.output_types,
                steps=orig.steps,
                accepts_context=orig.accepts_context,
                is_method=orig.is_method,
            )

    async def _invoke_extractor(self, request: ExtractionRequest) -> str:
        if hasattr(self.extractor, "extract"):
            outcome = self.extractor.extract(request)  # type: ignore[union-attr]
        elif callable(self.extractor):
            outcome = self.extractor(request)
        else:
            raise TypeError(
                f"Extractor must be a callable or implement .extract(request), got {self.extractor!r}."
            )
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if not isinstance(outcome, str):
            raise TypeError(
                f"Extractor must return raw JSON str, got {type(outcome).__name__}."
            )
        return outcome

    @staticmethod
    def _resolve_source_text(event: StartEvent) -> str:
        text = event.get("text")
        if isinstance(text, str):
            return text
        if isinstance(event.data, str):
            return event.data
        if isinstance(event.data, dict) and isinstance(event.data.get("text"), str):
            return event.data["text"]
        return ""

    @step
    async def extract(
        self,
        event: StartEvent | ValidationErrorEvent,
        ctx: WorkflowContext,
    ) -> ExtractionDone:
        """Produce candidate JSON from StartEvent or repair it from ValidationErrorEvent."""
        if isinstance(event, StartEvent):
            source_text = self._resolve_source_text(event)
            ctx.set("source_text", source_text)
            ctx.set("reflection_cycles_used", 0)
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

        raw_output = await self._invoke_extractor(request)
        return ExtractionDone(
            raw_output=raw_output,
            attempt=attempt,
            source_text=source_text,
            prompt_used=prompt,
        )

    @step
    async def validate(
        self,
        event: ExtractionDone,
        ctx: WorkflowContext,
    ) -> StopEvent | ValidationErrorEvent:
        """Validate candidate JSON and emit StopEvent or loop via ValidationErrorEvent."""
        outcome = self.validator.validate_json(event.raw_output)
        if outcome.is_valid:
            return StopEvent(
                result=outcome.data,
                attempt=event.attempt,
                raw_output=event.raw_output,
            )

        cycles_used = int(ctx.get("reflection_cycles_used", 0)) + 1
        if cycles_used > self.max_reflection_cycles:
            raise WorkflowBudgetExceeded(
                f"Exceeded max_reflection_cycles budget ({self.max_reflection_cycles}) "
                f"with {len(outcome.errors)} validation error(s): {'; '.join(outcome.errors)}",
                budget_type="max_reflection_cycles",
                limit=self.max_reflection_cycles,
                actual=cycles_used,
                step_name="validate",
                last_event=event,
                trace=ctx.trace,
            )

        ctx.set("reflection_cycles_used", cycles_used)
        critique = build_reflection_prompt(
            source_text=event.source_text,
            schema=self.schema,
            previous_output=event.raw_output,
            errors=outcome.errors,
            attempt=event.attempt + 1,
        )
        return ValidationErrorEvent(
            errors=outcome.errors,
            raw_output=event.raw_output,
            attempt=event.attempt,
            source_text=event.source_text,
            critique_prompt=critique,
            from_error_recovery=False,
        )

    @catch_error(steps=("extract",))
    async def recover_extraction_failure(
        self,
        failure: StepFailureEvent,
        ctx: WorkflowContext,
    ) -> ValidationErrorEvent:
        """Intercept exhausted step errors up to max_recoveries and trigger recovery."""
        src = failure.source_event
        if isinstance(src, StartEvent):
            source_text = self._resolve_source_text(src)
            ctx.set("source_text", source_text)
            prior_attempt = 0
            prior_raw = ""
        elif isinstance(src, ValidationErrorEvent):
            source_text = src.source_text or str(ctx.get("source_text", ""))
            prior_attempt = src.attempt
            prior_raw = src.raw_output
        else:
            source_text = str(ctx.get("source_text", ""))
            prior_attempt = 0
            prior_raw = ""

        err_msg = (
            f"Adapter error during extract after {failure.attempts_made} attempt(s) "
            f"({type(failure.exception).__name__}): {failure.exception}"
        )
        critique = build_reflection_prompt(
            source_text=source_text,
            schema=self.schema,
            previous_output=prior_raw or "<no output produced due to adapter exception>",
            errors=[err_msg],
            attempt=prior_attempt + 1,
        )
        return ValidationErrorEvent(
            errors=[err_msg],
            raw_output=prior_raw,
            attempt=prior_attempt,
            source_text=source_text,
            critique_prompt=critique,
            from_error_recovery=True,
        )
