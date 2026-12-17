"""Stdlib urllib LLM extraction adapters and deterministic offline test backends."""

from __future__ import annotations

import copy
import json
import math
import os
import re
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from .extractor import ExtractionRequest, FieldSpec, SchemaSpec

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


class AdapterError(RuntimeError):
    """Base runtime error for transient extraction backend failures."""


class TransientAdapterError(AdapterError):
    """Retryable network, timeout, rate-limit, or upstream 5xx error."""


class PermanentAdapterError(ValueError):
    """Non-retryable configuration, authentication, or request error."""


class OpenAIUrllibExtractor:
    """Zero-dependency OpenAI Chat Completions adapter using stdlib urllib.request."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")).strip()
        if not resolved_key:
            raise PermanentAdapterError(
                "OPENAI_API_KEY environment variable or api_key argument is required."
            )
        self.api_key = resolved_key
        self.model = (
            model if model is not None else os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        ).strip()
        if not self.model:
            raise PermanentAdapterError("OPENAI_MODEL must be non-empty.")
        raw_base = (
            base_url
            if base_url is not None
            else os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.endpoint = f"{raw_base}/chat/completions"
        self.timeout_seconds = timeout_seconds
        self._urlopen = urlopen_fn or urllib.request.urlopen

    def extract(self, request: ExtractionRequest) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a deterministic structured JSON extraction engine. "
                        "Return strictly valid JSON matching the requested schema."
                    ),
                },
                {"role": "user", "content": request.prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        parsed = _execute_json_http(http_req, self._urlopen, self.timeout_seconds)
        try:
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PermanentAdapterError(
                f"Unexpected OpenAI response payload structure: {parsed!r}"
            ) from exc
        if not isinstance(content, str):
            raise PermanentAdapterError(f"Expected string message content, got {content!r}")
        return content


class AnthropicUrllibExtractor:
    """Zero-dependency Anthropic Messages API adapter using stdlib urllib.request."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        resolved_key = (
            api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        ).strip()
        if not resolved_key:
            raise PermanentAdapterError(
                "ANTHROPIC_API_KEY environment variable or api_key argument is required."
            )
        resolved_model = (
            model if model is not None else os.environ.get("ANTHROPIC_MODEL", "")
        ).strip()
        if not resolved_model:
            raise PermanentAdapterError(
                "ANTHROPIC_MODEL environment variable or explicit model argument is required."
            )
        self.api_key = resolved_key
        self.model = resolved_model
        raw_base = (
            base_url
            if base_url is not None
            else os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
        ).rstrip("/")
        self.endpoint = f"{raw_base}/messages"
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._urlopen = urlopen_fn or urllib.request.urlopen

    def extract(self, request: ExtractionRequest) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "system": (
                "You are a deterministic structured JSON extraction engine. "
                "Return strictly valid JSON matching the requested schema."
            ),
            "messages": [{"role": "user", "content": request.prompt}],
        }
        body = json.dumps(payload).encode("utf-8")
        http_req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "accept": "application/json",
            },
        )
        parsed = _execute_json_http(http_req, self._urlopen, self.timeout_seconds)
        blocks = parsed.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise PermanentAdapterError(
                f"Unexpected Anthropic response payload structure: {parsed!r}"
            )
        text_parts = [
            b["text"]
            for b in blocks
            if isinstance(b, dict) and isinstance(b.get("text"), str)
        ]
        if not text_parts:
            raise PermanentAdapterError(
                f"Anthropic response contained no text blocks: {parsed!r}"
            )
        return "\n".join(text_parts)


def _execute_json_http(
    http_req: urllib.request.Request,
    urlopen_fn: Callable[..., Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Send an HTTP JSON request and classify HTTP/network failures accurately."""
    try:
        with urlopen_fn(http_req, timeout=timeout_seconds) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            detail = str(exc.reason)
        if exc.code in _TRANSIENT_HTTP_CODES:
            raise TransientAdapterError(
                f"Transient HTTP {exc.code} from {http_req.full_url}: {detail}"
            ) from exc
        raise PermanentAdapterError(
            f"Permanent HTTP {exc.code} from {http_req.full_url}: {detail}"
        ) from exc
    except (TimeoutError, ConnectionError) as exc:
        raise TransientAdapterError(f"Network timeout/connection error: {exc}") from exc
    except urllib.error.URLError as exc:
        raise TransientAdapterError(f"Transport error reaching {http_req.full_url}: {exc}") from exc

    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise PermanentAdapterError(f"Invalid JSON returned by HTTP endpoint: {exc}") from exc
    if not isinstance(decoded, dict):
        raise PermanentAdapterError(f"Expected JSON object from HTTP endpoint, got {type(decoded).__name__}")
    return decoded


ScriptAction = (
    str
    | BaseException
    | type[BaseException]
    | Callable[[ExtractionRequest], str]
)


class ScriptedFaultExtractor:
    """Deterministic scripted extractor supporting fault injection and feedback assertions."""

    def __init__(
        self,
        script: Sequence[ScriptAction],
        *,
        repeat_last: bool = False,
    ) -> None:
        if not script:
            raise ValueError("ScriptedFaultExtractor requires at least one scripted item.")
        self._script = list(script)
        self._repeat_last = repeat_last
        self.requests: list[ExtractionRequest] = []
        self.call_count: int = 0

    def extract(self, request: ExtractionRequest) -> str:
        self.requests.append(request)
        idx = self.call_count
        self.call_count += 1

        if idx >= len(self._script):
            if self._repeat_last:
                action = self._script[-1]
            else:
                raise PermanentAdapterError(
                    f"ScriptedFaultExtractor exhausted after {len(self._script)} call(s)."
                )
        else:
            action = self._script[idx]

        if isinstance(action, BaseException):
            raise action
        if isinstance(action, type) and issubclass(action, BaseException):
            raise action(f"Injected {action.__name__} on call #{self.call_count}")
        if callable(action):
            return action(request)
        if isinstance(action, str):
            return action
        raise TypeError(f"Unsupported scripted action: {action!r}")


class RuleBasedReflectiveExtractor:
    """Offline heuristic extractor that repairs syntax and constraint errors via reflection."""

    def __init__(
        self,
        *,
        inject_fault_modes: Sequence[str] = (),
    ) -> None:
        self._fault_modes = list(inject_fault_modes)
        self.requests: list[ExtractionRequest] = []
        self._call_index = 0

    def extract(self, request: ExtractionRequest) -> str:
        self.requests.append(request)
        idx = self._call_index
        self._call_index += 1

        fault_mode = self._fault_modes[idx] if idx < len(self._fault_modes) else None

        if request.attempt == 1 or not request.validation_errors:
            draft = self._heuristic_extract_object(request.source_text, request.schema)
        else:
            draft = self._repair_from_feedback(request)

        if fault_mode == "transient_timeout":
            raise TimeoutError("Simulated upstream socket read timeout")
        if fault_mode == "malformed_json":
            serialized = json.dumps(draft, indent=2)
            # Introduce realistic trailing comma + missing closing brace truncation
            lines = serialized.splitlines()
            if len(lines) >= 2:
                return "\n".join(lines[:-1]) + ",\n"
            return '{"broken_json": '
        if fault_mode == "constraint_violation":
            corrupted = copy.deepcopy(draft)
            self._inject_constraint_violation(corrupted, request.schema)
            return json.dumps(corrupted, indent=2)

        return json.dumps(draft, indent=2)

    def _heuristic_extract_object(
        self,
        source_text: str,
        schema: SchemaSpec,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for spec in schema.fields:
            val = self._extract_field_from_text(source_text, spec)
            if val is not None or spec.required:
                result[spec.name] = val if val is not None else self._default_for_field(spec)
        return result

    def _extract_field_from_text(self, text: str, spec: FieldSpec) -> Any:
        label_variants = [
            re.escape(spec.name),
            re.escape(spec.name.replace("_", " ")),
            re.escape(spec.name.replace("_", "-")),
        ]
        label_group = "|".join(label_variants)

        if spec.field_type == "object" and spec.nested_schema is not None:
            return self._heuristic_extract_object(text, spec.nested_schema)

        if spec.field_type == "array":
            return self._extract_array_from_text(text, spec)

        pattern = re.compile(
            rf"(?:{label_group})\s*[:=]\s*([^\n,;]+)",
            re.IGNORECASE,
        )
        match = pattern.search(text)
        raw_token = match.group(1).strip() if match else None

        if spec.enum is not None:
            if raw_token is not None:
                cleaned_tok = raw_token.strip("\"' ")
                for candidate in spec.enum:
                    cand_str = str(candidate)
                    if cleaned_tok.lower() == cand_str.lower() or re.search(
                        rf"\b{re.escape(cand_str)}\b", cleaned_tok, re.IGNORECASE
                    ):
                        return candidate
            for candidate in spec.enum:
                cand_str = str(candidate)
                if re.search(rf"\b{re.escape(cand_str)}\b", text, re.IGNORECASE):
                    return candidate

        if spec.field_type == "string":
            if raw_token:
                cleaned = raw_token.strip("\"' ")
                if spec.pattern is not None:
                    inner = re.search(spec.pattern.strip("^$"), cleaned)
                    if inner:
                        return inner.group(0)
                return cleaned
            if spec.pattern is not None:
                direct = re.search(spec.pattern.strip("^$"), text)
                if direct:
                    return direct.group(0)
            return None

        if spec.field_type == "integer":
            if raw_token:
                num_match = re.search(r"-?\d+", raw_token.replace(",", ""))
                if num_match:
                    return int(num_match.group(0))
            return None

        if spec.field_type == "number":
            if raw_token:
                is_pct = "%" in raw_token
                num_match = re.search(r"-?\d+(?:\.\d+)?", raw_token.replace(",", ""))
                if num_match:
                    val = float(num_match.group(0))
                    if is_pct and spec.max_value is not None and spec.max_value <= 1.0 and val > 1.0:
                        val = round(val / 100.0, 6)
                    return val
            return None

        if spec.field_type == "boolean":
            if raw_token:
                lowered = raw_token.lower()
                if lowered in ("true", "yes", "1", "approved", "active"):
                    return True
                if lowered in ("false", "no", "0", "rejected", "inactive"):
                    return False
            return None

        return None

    def _extract_array_from_text(self, text: str, spec: FieldSpec) -> list[Any]:
        if spec.items is not None and spec.items.field_type == "object" and spec.items.nested_schema:
            nested = spec.items.nested_schema
            bullet_lines = [
                line.strip(" -*\t")
                for line in text.splitlines()
                if line.strip().startswith(("-", "*"))
            ]
            items: list[dict[str, Any]] = []
            for line in bullet_lines:
                item_obj = self._heuristic_extract_object(line, nested)
                items.append(item_obj)
            if items:
                return items
            return [self._heuristic_extract_object(text, nested)]

        label = re.escape(spec.name.replace("_", " "))
        match = re.search(rf"(?:{re.escape(spec.name)}|{label})\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
        if match:
            parts = [p.strip(" \"'[]") for p in match.group(1).split(",") if p.strip(" \"'[]")]
            return parts
        if spec.min_items and spec.items is not None:
            return [self._default_for_field(spec.items) for _ in range(spec.min_items)]
        return []

    def _default_for_field(self, spec: FieldSpec) -> Any:
        if spec.enum:
            return spec.enum[0]
        if spec.field_type == "string":
            if spec.pattern and "INV" in spec.pattern:
                return "INV-1000"
            min_len = spec.min_length or 3
            return "N/A".ljust(min_len, "X")
        if spec.field_type == "integer":
            if spec.min_value is not None:
                return int(spec.min_value)
            if spec.exclusive_min is not None:
                return int(spec.exclusive_min) + 1
            return 1
        if spec.field_type == "number":
            if spec.min_value is not None:
                return float(spec.min_value)
            if spec.exclusive_min is not None:
                return float(spec.exclusive_min) + 0.1
            return 0.0
        if spec.field_type == "boolean":
            return False
        if spec.field_type == "object":
            if spec.nested_schema is not None:
                return {
                    f.name: self._default_for_field(f)
                    for f in spec.nested_schema.fields
                    if f.required
                }
            return {}
        if spec.field_type == "array":
            count = spec.min_items or 0
            if count and spec.items is not None:
                return [self._default_for_field(spec.items) for _ in range(count)]
            return []
        return None

    def _inject_constraint_violation(
        self,
        obj: dict[str, Any],
        schema: SchemaSpec,
    ) -> None:
        """Mutate a valid draft object so it violates numeric/enum/required constraints."""
        for spec in schema.fields:
            if spec.max_value is not None and spec.field_type in ("number", "integer"):
                obj[spec.name] = spec.max_value + 50
                continue
            if spec.enum is not None:
                obj[spec.name] = "__INVALID_ENUM__"
                continue
            if spec.field_type == "object" and spec.nested_schema is not None:
                nested_obj = obj.get(spec.name)
                if isinstance(nested_obj, dict) and spec.nested_schema.fields:
                    req_nested = [f.name for f in spec.nested_schema.fields if f.required]
                    if req_nested:
                        nested_obj.pop(req_nested[0], None)

    def _repair_from_feedback(self, request: ExtractionRequest) -> dict[str, Any]:
        """Parse previous invalid output + validation errors and repair violations."""
        fresh = self._heuristic_extract_object(request.source_text, request.schema)
        recovered: dict[str, Any] = {}
        if request.previous_output:
            recovered = self._best_effort_parse(request.previous_output)

        merged = self._reconcile_object(recovered, fresh, request.schema)
        return merged

    @staticmethod
    def _best_effort_parse(raw: str) -> dict[str, Any]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            pass
        # Attempt common syntax repair: strip trailing comma and close open brackets/braces
        repaired = re.sub(r",\s*$", "", cleaned)
        open_brackets = repaired.count("[") - repaired.count("]")
        if open_brackets > 0:
            repaired = repaired + ("]" * open_brackets)
        open_braces = repaired.count("{") - repaired.count("}")
        if open_braces > 0:
            repaired = repaired + ("}" * open_braces)
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
        try:
            parsed = json.loads(repaired)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _reconcile_object(
        self,
        candidate: dict[str, Any],
        reference: dict[str, Any],
        schema: SchemaSpec,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for spec in schema.fields:
            if spec.name in candidate:
                val = candidate[spec.name]
            elif spec.name in reference:
                val = reference[spec.name]
            elif spec.required:
                val = self._default_for_field(spec)
            else:
                continue

            out[spec.name] = self._repair_value(
                val,
                reference.get(spec.name),
                spec,
            )
        return out

    def _repair_value(self, val: Any, ref_val: Any, spec: FieldSpec) -> Any:
        if val is None:
            if spec.nullable:
                return None
            return ref_val if ref_val is not None else self._default_for_field(spec)

        if spec.field_type == "object" and spec.nested_schema is not None:
            cand_dict = val if isinstance(val, dict) else {}
            ref_dict = ref_val if isinstance(ref_val, dict) else {}
            return self._reconcile_object(cand_dict, ref_dict, spec.nested_schema)

        if spec.field_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                try:
                    val = int(float(str(val)))
                except Exception:
                    val = (
                        ref_val
                        if isinstance(ref_val, int) and not isinstance(ref_val, bool)
                        else self._default_for_field(spec)
                    )
            val = int(self._clamp_number(val, ref_val, spec))

        elif spec.field_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                try:
                    val = float(str(val))
                except Exception:
                    val = (
                        ref_val
                        if isinstance(ref_val, (int, float))
                        and not isinstance(ref_val, bool)
                        and math.isfinite(float(ref_val))
                        else self._default_for_field(spec)
                    )
            if not math.isfinite(float(val)):
                val = (
                    ref_val
                    if isinstance(ref_val, (int, float))
                    and not isinstance(ref_val, bool)
                    and math.isfinite(float(ref_val))
                    else self._default_for_field(spec)
                )
            val = float(self._clamp_number(float(val), ref_val, spec))

        elif spec.field_type == "string":
            if not isinstance(val, str):
                val = str(val)
            if spec.pattern is not None and re.fullmatch(spec.pattern, val) is None:
                if isinstance(ref_val, str) and re.fullmatch(spec.pattern, ref_val):
                    val = ref_val
                else:
                    val = self._default_for_field(spec)
            if spec.min_length is not None and len(val) < spec.min_length:
                val = ref_val if (isinstance(ref_val, str) and len(ref_val) >= spec.min_length) else val.ljust(spec.min_length, "X")
            if spec.max_length is not None and len(val) > spec.max_length:
                val = val[: spec.max_length]

        elif spec.field_type == "boolean":
            if not isinstance(val, bool):
                if isinstance(val, str):
                    lowered = val.strip().lower()
                    if lowered in ("true", "yes", "1", "on", "approved", "active"):
                        val = True
                    elif lowered in ("false", "no", "0", "off", "rejected", "inactive"):
                        val = False
                    elif isinstance(ref_val, bool):
                        val = ref_val
                    else:
                        val = self._default_for_field(spec)
                else:
                    val = ref_val if isinstance(ref_val, bool) else bool(val)

        elif spec.field_type == "array":
            if not isinstance(val, list):
                val = ref_val if isinstance(ref_val, list) else []
            if spec.items is not None:
                ref_items = ref_val if isinstance(ref_val, list) else []
                val = [
                    self._repair_value(
                        item,
                        ref_items[i] if i < len(ref_items) else None,
                        spec.items,
                    )
                    for i, item in enumerate(val)
                ]
            if spec.min_items is not None and len(val) < spec.min_items and spec.items is not None:
                while len(val) < spec.min_items:
                    val.append(self._default_for_field(spec.items))
            if spec.max_items is not None and len(val) > spec.max_items:
                val = val[: spec.max_items]

        if spec.enum is not None:
            if val not in spec.enum or isinstance(val, bool) != isinstance(spec.enum[0], bool):
                matched = None
                for allowed in spec.enum:
                    if str(allowed).lower() == str(val).lower():
                        matched = allowed
                        break
                if matched is not None:
                    val = matched
                elif ref_val in spec.enum:
                    val = ref_val
                else:
                    val = spec.enum[0]

        return val

    @staticmethod
    def _clamp_number(
        num: int | float,
        ref_val: Any,
        spec: FieldSpec,
    ) -> int | float:
        # Prefer extracted reference value if it already satisfies bounds
        if isinstance(ref_val, (int, float)) and not isinstance(ref_val, bool):
            ref_ok = True
            if spec.min_value is not None and ref_val < spec.min_value:
                ref_ok = False
            if spec.max_value is not None and ref_val > spec.max_value:
                ref_ok = False
            if spec.exclusive_min is not None and ref_val <= spec.exclusive_min:
                ref_ok = False
            if spec.exclusive_max is not None and ref_val >= spec.exclusive_max:
                ref_ok = False
            if ref_ok and (
                (spec.min_value is not None and num < spec.min_value)
                or (spec.max_value is not None and num > spec.max_value)
                or (spec.exclusive_min is not None and num <= spec.exclusive_min)
                or (spec.exclusive_max is not None and num >= spec.exclusive_max)
            ):
                return ref_val

        # Percentage normalization (e.g. 85 -> 0.85 when max_value == 1.0)
        if spec.max_value == 1.0 and 1.0 < num <= 100.0:
            num = round(num / 100.0, 6)

        if spec.min_value is not None and num < spec.min_value:
            num = spec.min_value
        if spec.max_value is not None and num > spec.max_value:
            num = spec.max_value
        if spec.exclusive_min is not None and num <= spec.exclusive_min:
            num = spec.exclusive_min + (1 if spec.field_type == "integer" else 0.01)
        if spec.exclusive_max is not None and num >= spec.exclusive_max:
            num = spec.exclusive_max - (1 if spec.field_type == "integer" else 0.01)
        return num


def create_default_extractor() -> Any:
    """Create an OpenAI, Anthropic, or offline rule-based extractor based on env vars."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return OpenAIUrllibExtractor()
    if (
        os.environ.get("ANTHROPIC_API_KEY", "").strip()
        and os.environ.get("ANTHROPIC_MODEL", "").strip()
    ):
        return AnthropicUrllibExtractor()
    return RuleBasedReflectiveExtractor()
