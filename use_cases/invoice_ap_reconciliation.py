"""Practical Use Case 1: Accounts Payable Invoice Extraction & Cross-Field Reconciliation.

Demonstrates ``StructuredExtractionWorkflow`` on realistic vendor invoice memos
where an extraction backend produces syntax truncations, enum/unit errors,
cross-field arithmetic discrepancies (line totals, subtotal, tax, total due, net
payment terms), transient gateway failures, and unreconcilable or overcharged
invoices quarantined via ``WorkflowBudgetExceeded``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
import copy
import json
import math
import random
import re
from typing import Any

from reflection_workflow import (
    ExtractionRequest,
    FieldSpec,
    PermanentAdapterError,
    RetryPolicy,
    SchemaSpec,
    SchemaValidator,
    StructuredExtractionWorkflow,
    TransientAdapterError,
    WorkflowBudgetExceeded,
)

SLUG = "invoice_ap_reconciliation"
TITLE = "Accounts Payable Invoice Extraction and Cross-Field Reconciliation"
SUMMARY = (
    "Extracts multi-line vendor invoices via StructuredExtractionWorkflow with "
    "arithmetic custom validators, cyclical reflection repair, retry backoff, "
    "and quarantine budgets."
)

ALLOWED_CURRENCIES: tuple[str, ...] = ("USD", "EUR", "GBP", "CAD")
ALLOWED_TERMS: tuple[str, ...] = ("NET15", "NET30", "NET45", "NET60")
TERMS_TO_DAYS: dict[str, int] = {
    "NET15": 15,
    "NET30": 30,
    "NET45": 45,
    "NET60": 60,
}
CURRENCY_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.74,
}
VALID_FAULT_PROFILES: frozenset[str] = frozenset(
    {
        "clean",
        "truncated_json",
        "schema_enum_and_percent",
        "arithmetic_drift",
        "transient_gateway_then_math",
        "retry_exhausted_then_recover",
        "multi_fault_chain",
        "poison_unreconcilable",
    }
)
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


def _validate_line_item_math(item: dict[str, Any]) -> list[str]:
    expected = round(item["quantity"] * float(item["unit_price"]), 2)
    actual = round(float(item["line_total"]), 2)
    if abs(actual - expected) > 0.01:
        return [
            f"line_total_mismatch(sku={item['sku']}, expected={expected:.2f}, got={actual:.2f})"
        ]
    return []


def _validate_invoice_cross_fields(obj: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    items = obj["line_items"]
    seen_skus: set[str] = set()
    for idx, item in enumerate(items):
        sku = item["sku"]
        if sku in seen_skus:
            errors.append(f"duplicate_sku(index={idx}, sku={sku})")
        seen_skus.add(sku)

    expected_subtotal = round(sum(float(item["line_total"]) for item in items), 2)
    actual_subtotal = round(float(obj["subtotal"]), 2)
    if abs(actual_subtotal - expected_subtotal) > 0.01:
        errors.append(
            f"subtotal_mismatch(expected={expected_subtotal:.2f}, got={actual_subtotal:.2f})"
        )

    taxable = round(expected_subtotal * (1.0 - float(obj["discount_rate"])), 2)
    expected_tax = round(taxable * float(obj["tax_rate"]), 2)
    actual_tax = round(float(obj["tax_amount"]), 2)
    if abs(actual_tax - expected_tax) > 0.01:
        errors.append(
            f"tax_amount_mismatch(expected={expected_tax:.2f}, got={actual_tax:.2f})"
        )

    expected_total = round(taxable + expected_tax, 2)
    actual_total = round(float(obj["total_due"]), 2)
    if abs(actual_total - expected_total) > 0.01:
        errors.append(
            f"total_due_mismatch(expected={expected_total:.2f}, got={actual_total:.2f})"
        )

    expected_days = TERMS_TO_DAYS[obj["payment_terms"]]
    if obj["due_days"] != expected_days:
        errors.append(
            f"due_days_mismatch(terms={obj['payment_terms']}, expected={expected_days}, got={obj['due_days']})"
        )

    return errors


def build_invoice_schema() -> SchemaSpec:
    """Build the recursive VendorInvoice schema with arithmetic custom validators."""
    line_item_schema = SchemaSpec(
        name="InvoiceLineItem",
        fields=[
            FieldSpec("sku", "string", min_length=3, max_length=32, pattern=r"^[A-Z0-9][A-Z0-9-]{2,31}$"),
            FieldSpec("description", "string", min_length=2, max_length=120),
            FieldSpec("quantity", "integer", min_value=1, max_value=10000),
            FieldSpec("unit_price", "number", exclusive_min=0.0, max_value=1000000.0),
            FieldSpec("line_total", "number", exclusive_min=0.0, max_value=10000000.0),
        ],
        custom_validators=[_validate_line_item_math],
    )
    return SchemaSpec(
        name="VendorInvoice",
        description="Structured accounts payable invoice with reconciled arithmetic totals.",
        fields=[
            FieldSpec("invoice_id", "string", pattern=r"^INV-\d{4,6}$"),
            FieldSpec("vendor_name", "string", min_length=2, max_length=80),
            FieldSpec("currency", "string", enum=ALLOWED_CURRENCIES),
            FieldSpec("payment_terms", "string", enum=ALLOWED_TERMS),
            FieldSpec("due_days", "integer", min_value=1, max_value=90),
            FieldSpec("discount_rate", "number", min_value=0.0, max_value=0.4),
            FieldSpec("tax_rate", "number", min_value=0.0, max_value=0.25),
            FieldSpec("subtotal", "number", exclusive_min=0.0),
            FieldSpec("tax_amount", "number", min_value=0.0),
            FieldSpec("total_due", "number", exclusive_min=0.0),
            FieldSpec(
                "line_items",
                "array",
                min_items=1,
                max_items=50,
                items=FieldSpec("line_item", "object", nested_schema=line_item_schema),
            ),
        ],
        custom_validators=[_validate_invoice_cross_fields],
    )


_VENDORS: tuple[str, ...] = (
    "Meridian Cloud Fabrics",
    "Cascade Thermal Controls",
    "Solstice Precision Optics",
    "Harborline Freight Logistics",
    "Vanguard Telemetry Corp",
    "Cobalt Storage Systems",
)
_SKU_CATALOG: tuple[tuple[str, str, float], ...] = (
    ("NVME-8TB-ENT", "Enterprise NVMe Drive 8TB", 640.00),
    ("NIC-200G-QSFP", "Dual-Port 200GbE Adapter", 1180.50),
    ("PSU-2400W-TI", "Titanium Redundant PSU 2400W", 425.00),
    ("CBL-DAC-3M", "Passive Twinax DAC Cable 3m", 78.25),
    ("COOL-LIQ-MAN", "Rack Liquid Cooling Manifold", 1590.00),
    ("SWT-TOR-48P", "Top-of-Rack Managed Switch", 3420.00),
)
_PROFILE_CYCLE: tuple[str, ...] = (
    "clean",
    "truncated_json",
    "clean",
    "schema_enum_and_percent",
    "arithmetic_drift",
    "clean",
    "transient_gateway_then_math",
    "retry_exhausted_then_recover",
    "clean",
    "multi_fault_chain",
    "clean",
    "poison_unreconcilable",
)


def build_sample_invoices(count: int = 12, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate a realistic batch of vendor invoice memos."""
    n = _require_strict_int(count, "count", min_value=1, max_value=200)
    s = _require_strict_int(seed, "seed")
    rng = random.Random(s)

    invoices: list[dict[str, Any]] = []
    for idx in range(n):
        invoice_num = 2100 + idx * 7 + rng.randint(0, 5)
        invoice_id = f"INV-{invoice_num:04d}"
        vendor = _VENDORS[idx % len(_VENDORS)]
        currency = ALLOWED_CURRENCIES[(idx + rng.randint(0, 3)) % len(ALLOWED_CURRENCIES)]
        terms = ALLOWED_TERMS[(idx + rng.randint(0, 3)) % len(ALLOWED_TERMS)]
        due_days = TERMS_TO_DAYS[terms]
        discount_pct = rng.choice((0, 5, 8, 10, 12, 15))
        tax_pct = rng.choice((0.0, 5.0, 7.5, 8.25, 10.0))

        num_items = 2 + (idx % 3)
        chosen_indices = rng.sample(range(len(_SKU_CATALOG)), num_items)
        lines: list[dict[str, Any]] = []
        for c_idx in chosen_indices:
            sku, desc, base_price = _SKU_CATALOG[c_idx]
            qty = rng.randint(1, 12)
            unit_price = round(base_price * rng.uniform(0.92, 1.08), 2)
            line_total = round(qty * unit_price, 2)
            lines.append(
                {
                    "sku": sku,
                    "description": desc,
                    "quantity": qty,
                    "unit_price": unit_price,
                    "line_total": line_total,
                }
            )

        subtotal = round(sum(item["line_total"] for item in lines), 2)
        taxable = round(subtotal * (1.0 - discount_pct / 100.0), 2)
        tax_amount = round(taxable * (tax_pct / 100.0), 2)
        total_due = round(taxable + tax_amount, 2)

        bullet_rows = "\n".join(
            f"  - sku: {it['sku']} | description: {it['description']} | "
            f"quantity: {it['quantity']} | unit_price: {it['unit_price']:.2f}"
            for it in lines
        )
        raw_text = (
            f"Accounts Payable Invoice Memo\n"
            f"invoice_id: {invoice_id}\n"
            f"vendor_name: {vendor}\n"
            f"currency: {currency}\n"
            f"payment_terms: {terms}\n"
            f"due_days: {due_days}\n"
            f"discount_rate: {discount_pct}%\n"
            f"tax_rate: {tax_pct}%\n"
            f"Line Items:\n"
            f"{bullet_rows}\n"
            f"subtotal: {subtotal:.2f}\n"
            f"tax_amount: {tax_amount:.2f}\n"
            f"total_due: {total_due:.2f}\n"
        )
        profile = _PROFILE_CYCLE[idx % len(_PROFILE_CYCLE)]
        invoices.append(
            {
                "doc_id": f"AP-{idx + 1:03d}",
                "raw_text": raw_text,
                "fault_profile": profile,
            }
        )
    return invoices


def _parse_optional_amount(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    m = re.search(r"-?[0-9]+(?:\.[0-9]+)?", cleaned)
    if not m:
        return None
    val = float(m.group(0))
    return round(val, 2) if math.isfinite(val) else None


def _parse_invoice_memo(source_text: str) -> dict[str, Any]:
    """Parse structured invoice fields faithfully from raw memo text.

    Respects explicitly printed ``subtotal``, ``tax_amount``, and ``total_due``
    values so genuine vendor overcharges in the source memo trigger cross-field
    validation rather than being silently overwritten.
    """
    def _grab(label: str) -> str:
        m = re.search(rf"^{label}\s*:\s*(.+)$", source_text, re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else ""

    invoice_id = _grab("invoice_id")
    vendor_name = _grab("vendor_name")
    currency = _grab("currency").upper()
    payment_terms = _grab("payment_terms").upper()
    due_raw = _grab("due_days")
    if re.fullmatch(r"-?[0-9]+", due_raw):
        due_days = int(due_raw)
    else:
        due_days = TERMS_TO_DAYS.get(payment_terms, 30)

    def _parse_rate(raw: str) -> float:
        is_pct = "%" in raw
        num_m = re.search(r"-?[0-9]+(?:\.[0-9]+)?", raw)
        if not num_m:
            return 0.0
        val = float(num_m.group(0))
        return round(val / 100.0, 6) if is_pct else val

    discount_rate = _parse_rate(_grab("discount_rate"))
    tax_rate = _parse_rate(_grab("tax_rate"))

    line_items: list[dict[str, Any]] = []
    for line in source_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith(("-", "*")):
            continue
        sku_m = re.search(r"sku\s*:\s*([A-Za-z0-9-]+)", stripped, re.IGNORECASE)
        desc_m = re.search(r"description\s*:\s*([^|]+)", stripped, re.IGNORECASE)
        qty_m = re.search(r"quantity\s*:\s*([0-9]+)", stripped, re.IGNORECASE)
        price_m = re.search(r"unit_price\s*:\s*([0-9]+(?:\.[0-9]+)?)", stripped, re.IGNORECASE)
        if sku_m and qty_m and price_m:
            qty = int(qty_m.group(1))
            unit_price = round(float(price_m.group(1)), 2)
            line_items.append(
                {
                    "sku": sku_m.group(1).strip().upper(),
                    "description": (desc_m.group(1).strip() if desc_m else sku_m.group(1).strip()),
                    "quantity": qty,
                    "unit_price": unit_price,
                    "line_total": round(qty * unit_price, 2),
                }
            )

    computed_subtotal = round(sum(it["line_total"] for it in line_items), 2)
    taxable = round(computed_subtotal * (1.0 - discount_rate), 2)
    computed_tax = round(taxable * tax_rate, 2)
    computed_total = round(taxable + computed_tax, 2)

    printed_subtotal = _parse_optional_amount(_grab("subtotal"))
    printed_tax = _parse_optional_amount(_grab("tax_amount"))
    printed_total = _parse_optional_amount(_grab("total_due"))

    return {
        "invoice_id": invoice_id,
        "vendor_name": vendor_name,
        "currency": currency,
        "payment_terms": payment_terms,
        "due_days": due_days,
        "discount_rate": discount_rate,
        "tax_rate": tax_rate,
        "subtotal": printed_subtotal if printed_subtotal is not None else computed_subtotal,
        "tax_amount": printed_tax if printed_tax is not None else computed_tax,
        "total_due": printed_total if printed_total is not None else computed_total,
        "line_items": line_items,
    }


def _recompute_expected_totals(truth: dict[str, Any]) -> tuple[float, float, float]:
    subtotal = round(sum(float(it["line_total"]) for it in truth["line_items"]), 2)
    taxable = round(subtotal * (1.0 - float(truth["discount_rate"])), 2)
    tax_amount = round(taxable * float(truth["tax_rate"]), 2)
    total_due = round(taxable + tax_amount, 2)
    return subtotal, tax_amount, total_due


class InvoiceReflectionExtractor:
    """Offline reflective extractor that injects realistic AP faults and repairs from feedback."""

    def __init__(self, *, fault_profile: str = "clean") -> None:
        if fault_profile not in VALID_FAULT_PROFILES:
            raise ValueError(f"Unsupported fault_profile {fault_profile!r}.")
        self.fault_profile = fault_profile
        self.calls: int = 0
        if fault_profile == "transient_gateway_then_math":
            self._transient_failures_left = 2
        elif fault_profile == "retry_exhausted_then_recover":
            self._transient_failures_left = 3
        else:
            self._transient_failures_left = 0

    def extract(self, request: ExtractionRequest) -> str:
        self.calls += 1

        if self._transient_failures_left > 0:
            self._transient_failures_left -= 1
            raise TransientAdapterError(
                f"Upstream OCR/LLM gateway HTTP 503 (attempt call #{self.calls})"
            )

        if self.fault_profile == "poison_unreconcilable":
            return json.dumps(
                {
                    "invoice_id": "CORRUPT-REF",
                    "vendor_name": "X",
                    "currency": "UNKNOWN",
                    "payment_terms": "NET99",
                    "due_days": -5,
                    "discount_rate": 2.5,
                    "tax_rate": -0.1,
                    "subtotal": -100.0,
                    "tax_amount": -10.0,
                    "total_due": -110.0,
                    "line_items": [],
                }
            )

        truth = _parse_invoice_memo(request.source_text)

        if request.attempt == 1:
            return self._emit_initial_draft(truth)

        return self._repair_using_feedback(request, truth)

    def _emit_initial_draft(self, truth: dict[str, Any]) -> str:
        if self.fault_profile == "clean":
            return json.dumps(truth)

        if self.fault_profile in ("truncated_json", "multi_fault_chain"):
            full = json.dumps(truth, indent=2)
            lines = full.splitlines()
            truncated = "\n".join(lines[: max(3, len(lines) // 2)]) + ",\n"
            return f"```json\n{truncated}"

        if self.fault_profile == "schema_enum_and_percent":
            bad = copy.deepcopy(truth)
            bad["currency"] = "US_DOLLAR"
            bad["discount_rate"] = round(truth["discount_rate"] * 100.0 + 15.0, 2)
            bad["due_days"] = str(truth["due_days"])
            return json.dumps(bad)

        if self.fault_profile in ("arithmetic_drift", "transient_gateway_then_math"):
            bad = copy.deepcopy(truth)
            if bad["line_items"]:
                bad["line_items"][0]["line_total"] = round(
                    bad["line_items"][0]["line_total"] + 37.50, 2
                )
            bad["subtotal"] = round(truth["subtotal"] + 50.00, 2)
            bad["tax_amount"] = round(truth["tax_amount"] + 9.95, 2)
            bad["total_due"] = round(truth["total_due"] + 75.00, 2)
            bad["due_days"] = 90 if truth["due_days"] != 90 else 15
            return json.dumps(bad)

        return json.dumps(truth)

    def _repair_using_feedback(
        self,
        request: ExtractionRequest,
        truth: dict[str, Any],
    ) -> str:
        joined = "\n".join(request.validation_errors)

        # Multi-fault chain: first reflection fixes JSON syntax yet leaves schema+math bugs
        if self.fault_profile == "multi_fault_chain" and request.attempt == 2:
            if "JSON syntax error" not in joined:
                return request.previous_output or "{}"
            stage2 = copy.deepcopy(truth)
            stage2["currency"] = "EURO_ZONE"
            stage2["subtotal"] = round(truth["subtotal"] + 42.00, 2)
            stage2["total_due"] = round(truth["total_due"] + 42.00, 2)
            return json.dumps(stage2)

        if "JSON syntax error" in joined:
            return json.dumps(truth)

        prev: dict[str, Any]
        try:
            parsed = json.loads(request.previous_output or "{}")
            prev = parsed if isinstance(parsed, dict) else copy.deepcopy(truth)
        except Exception:
            prev = copy.deepcopy(truth)

        exp_sub, exp_tax, exp_tot = _recompute_expected_totals(truth)
        # Preserve genuine vendor overcharges printed in the source memo so validation quarantines them
        source_subtotal_consistent = abs(truth["subtotal"] - exp_sub) <= 0.01
        source_tax_consistent = abs(truth["tax_amount"] - exp_tax) <= 0.01
        source_total_consistent = abs(truth["total_due"] - exp_tot) <= 0.01

        if "$.currency" in joined:
            prev["currency"] = truth["currency"]
        if "$.discount_rate" in joined:
            prev["discount_rate"] = truth["discount_rate"]
        if "$.due_days" in joined or "due_days_mismatch" in joined:
            prev["due_days"] = truth["due_days"]
        if "$.payment_terms" in joined:
            prev["payment_terms"] = truth["payment_terms"]
        if "line_total_mismatch" in joined or "$.line_items" in joined:
            for idx, item in enumerate(prev.get("line_items", [])):
                if isinstance(item, dict) and idx < len(truth["line_items"]):
                    item["line_total"] = round(
                        int(item.get("quantity", truth["line_items"][idx]["quantity"]))
                        * float(item.get("unit_price", truth["line_items"][idx]["unit_price"])),
                        2,
                    )
        if ("subtotal_mismatch" in joined or "$.subtotal" in joined) and source_subtotal_consistent:
            prev["subtotal"] = truth["subtotal"]
        if ("tax_amount_mismatch" in joined or "$.tax_amount" in joined) and source_tax_consistent:
            prev["tax_amount"] = truth["tax_amount"]
        if ("total_due_mismatch" in joined or "$.total_due" in joined) and source_total_consistent:
            prev["total_due"] = truth["total_due"]

        return json.dumps(prev)


def _normalize_invoices(invoices: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    if isinstance(invoices, (str, bytes, bytearray, Mapping)):
        raise ValueError("invoices must be an iterable of invoice record mappings, not a string or dict.")
    raw_list = list(invoices)
    if not raw_list:
        raise ValueError("invoices collection must not be empty.")

    normalized: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_list):
        if not isinstance(item, Mapping):
            raise ValueError(f"invoices[{idx}] must be a mapping, got {type(item).__name__}.")
        doc_id = item.get("doc_id")
        raw_text = item.get("raw_text")
        profile = item.get("fault_profile", "clean")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"invoices[{idx}].doc_id must be a non-empty string.")
        doc_id = doc_id.strip()
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate invoice doc_id '{doc_id}'.")
        seen_ids.add(doc_id)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError(f"invoices[{idx}].raw_text must be a non-empty string.")
        if not isinstance(profile, str) or profile not in VALID_FAULT_PROFILES:
            raise ValueError(
                f"invoices[{idx}].fault_profile '{profile}' must be one of {sorted(VALID_FAULT_PROFILES)}."
            )
        normalized.append(
            {
                "doc_id": doc_id,
                "raw_text": raw_text,
                "fault_profile": profile,
            }
        )
    return normalized


class _CountingExtractorProxy:
    """Thin proxy counting extract() invocations uniformly for custom or built-in backends."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: int = 0

    def extract(self, request: ExtractionRequest) -> Any:
        self.calls += 1
        if hasattr(self._inner, "extract"):
            return self._inner.extract(request)
        if callable(self._inner):
            return self._inner(request)
        raise TypeError(f"Extractor must implement .extract(request) or be callable, got {self._inner!r}.")


async def _run_batch_async(
    records: list[dict[str, str]],
    *,
    schema: SchemaSpec,
    max_reflection_cycles: int,
    max_retry_attempts: int,
    max_recoveries: int,
    base_delay: float,
    jitter_seed: int,
    extractor_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    reconciled: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    total_reflections = 0
    total_retries = 0
    total_recoveries = 0
    total_calls = 0
    total_backoff_s = 0.0
    arithmetic_repaired = 0
    syntax_repaired = 0
    total_usd = 0.0

    # Dynamically bound max_steps so configured reflection/recovery budgets always govern termination
    computed_max_steps = max(30, 4 + 2 * (max_reflection_cycles + max_recoveries + 1))
    base_policy = RetryPolicy(
        exception_types=TRANSIENT_RECOVERY_EXCEPTIONS,
        max_attempts=max_retry_attempts,
        base_delay=base_delay,
        multiplier=2.0,
        max_delay=5.0,
        jitter=0.05 if base_delay > 0.0 else 0.0,
        jitter_mode="additive",
        jitter_seed=jitter_seed,
        sleep_fn=lambda _d: None,
    )
    workflow = StructuredExtractionWorkflow(
        schema=schema,
        extractor=InvoiceReflectionExtractor(fault_profile="clean"),
        max_reflection_cycles=max_reflection_cycles,
        retry_policy=base_policy,
        max_recoveries=max_recoveries,
        max_steps=computed_max_steps,
        sleep_fn=lambda _d: None,
        recovery_exception_types=TRANSIENT_RECOVERY_EXCEPTIONS,
    )

    for idx, rec in enumerate(records):
        backend = (
            extractor_factory(dict(rec))
            if extractor_factory is not None
            else InvoiceReflectionExtractor(fault_profile=rec["fault_profile"])
        )
        counted = _CountingExtractorProxy(backend)
        recorded_sleeps: list[float] = []
        policy = RetryPolicy(
            exception_types=TRANSIENT_RECOVERY_EXCEPTIONS,
            max_attempts=max_retry_attempts,
            base_delay=base_delay,
            multiplier=2.0,
            max_delay=5.0,
            jitter=0.05 if base_delay > 0.0 else 0.0,
            jitter_mode="additive",
            jitter_seed=jitter_seed + idx,
            sleep_fn=recorded_sleeps.append,
        )
        workflow.extractor = counted
        workflow._step_retry_overrides["extract"] = policy
        workflow.sleep_fn = recorded_sleeps.append

        try:
            outcome = await workflow.run(text=rec["raw_text"])
            trace = outcome.trace
            total_reflections += trace.reflection_cycles
            total_retries += len(trace.retry_records)
            total_recoveries += trace.recoveries_used
            total_calls += counted.calls
            total_backoff_s += trace.total_backoff_seconds

            refl_text = "\n".join(
                err for _seq, errs in trace.all_reflection_errors() for err in errs
            )
            if any(
                tag in refl_text
                for tag in (
                    "line_total_mismatch",
                    "subtotal_mismatch",
                    "tax_amount_mismatch",
                    "total_due_mismatch",
                    "due_days_mismatch",
                )
            ):
                arithmetic_repaired += 1
            if "JSON syntax error" in refl_text:
                syntax_repaired += 1

            data = copy.deepcopy(outcome.result)
            usd_val = round(float(data["total_due"]) * CURRENCY_TO_USD[data["currency"]], 2)
            total_usd = round(total_usd + usd_val, 2)
            reconciled.append(
                {
                    "doc_id": rec["doc_id"],
                    "fault_profile": rec["fault_profile"],
                    "invoice_id": data["invoice_id"],
                    "currency": data["currency"],
                    "total_due": data["total_due"],
                    "total_due_usd": usd_val,
                    "attempts": outcome.stop_event.kwargs.get("attempt", 1),
                    "reflection_cycles": trace.reflection_cycles,
                    "retry_count": len(trace.retry_records),
                    "backoff_seconds": round(trace.total_backoff_seconds, 6),
                    "extracted": data,
                }
            )
        except WorkflowBudgetExceeded as exc:
            trace = exc.trace
            if trace is not None:
                total_reflections += trace.reflection_cycles
                total_retries += len(trace.retry_records)
                total_recoveries += trace.recoveries_used
                total_backoff_s += trace.total_backoff_seconds
            total_calls += counted.calls
            quarantined.append(
                {
                    "doc_id": rec["doc_id"],
                    "fault_profile": rec["fault_profile"],
                    "budget_type": exc.budget_type,
                    "limit": exc.limit,
                    "actual": exc.actual,
                    "reason": str(exc),
                }
            )
        except PermanentAdapterError as exc:
            total_calls += counted.calls
            quarantined.append(
                {
                    "doc_id": rec["doc_id"],
                    "fault_profile": rec["fault_profile"],
                    "budget_type": "permanent_adapter_error",
                    "limit": 0,
                    "actual": counted.calls,
                    "reason": str(exc),
                }
            )

    batch_size = len(records)
    reconciled_count = len(reconciled)
    return {
        "reconciled": reconciled,
        "quarantined": quarantined,
        "metrics": {
            "batch_size": batch_size,
            "reconciled_count": reconciled_count,
            "quarantined_count": len(quarantined),
            "reconciled_rate": round(reconciled_count / batch_size, 4),
            "arithmetic_violations_repaired": arithmetic_repaired,
            "syntax_errors_repaired": syntax_repaired,
            "transient_retries_absorbed": total_retries,
            "total_reflection_cycles": total_reflections,
            "total_recoveries_used": total_recoveries,
            "mean_calls_per_doc": round(total_calls / batch_size, 3),
            "simulated_backoff_seconds": round(total_backoff_s, 6),
            "total_reconciled_amount_usd": round(total_usd, 2),
        },
    }


async def run_baseline_single_pass_async(
    invoices: Iterable[Mapping[str, Any]],
    *,
    jitter_seed: int = 42,
    extractor_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Async single-pass baseline: same extractor + SchemaValidator with 0 reflection/retries."""
    records = _normalize_invoices(invoices)
    seed_val = _require_strict_int(jitter_seed, "jitter_seed")
    schema = build_invoice_schema()
    SchemaValidator(schema)
    return await _run_batch_async(
        records,
        schema=schema,
        max_reflection_cycles=0,
        max_retry_attempts=1,
        max_recoveries=0,
        base_delay=0.0,
        jitter_seed=seed_val,
        extractor_factory=extractor_factory,
    )


def run_baseline_single_pass(
    invoices: Iterable[Mapping[str, Any]],
    *,
    jitter_seed: int = 42,
    extractor_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Fair single-pass baseline: same extractor + SchemaValidator with 0 reflection/retries."""
    return asyncio.run(
        run_baseline_single_pass_async(
            invoices,
            jitter_seed=jitter_seed,
            extractor_factory=extractor_factory,
        )
    )


async def reconcile_invoice_batch_async(
    invoices: Iterable[Mapping[str, Any]] | None = None,
    *,
    max_reflection_cycles: int = 3,
    max_retry_attempts: int = 3,
    max_recoveries: int = 1,
    base_delay: float = 0.2,
    jitter_seed: int = 42,
    include_baseline: bool = True,
    extractor_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Async entrypoint for cyclical AP invoice reconciliation (reusable on an existing loop)."""
    refl_limit = _require_strict_int(max_reflection_cycles, "max_reflection_cycles", min_value=0, max_value=20)
    retry_limit = _require_strict_int(max_retry_attempts, "max_retry_attempts", min_value=1, max_value=20)
    rec_limit = _require_strict_int(max_recoveries, "max_recoveries", min_value=0, max_value=20)
    delay_val = _require_strict_float(base_delay, "base_delay", min_value=0.0, max_value=60.0)
    seed_val = _require_strict_int(jitter_seed, "jitter_seed")
    if not isinstance(include_baseline, bool):
        raise ValueError("include_baseline must be a bool.")
    if extractor_factory is not None and not callable(extractor_factory):
        raise ValueError("extractor_factory must be callable or None.")

    records = (
        build_sample_invoices(count=12, seed=seed_val)
        if invoices is None
        else _normalize_invoices(invoices)
    )
    schema = build_invoice_schema()

    solution = await _run_batch_async(
        records,
        schema=schema,
        max_reflection_cycles=refl_limit,
        max_retry_attempts=retry_limit,
        max_recoveries=rec_limit,
        base_delay=delay_val,
        jitter_seed=seed_val,
        extractor_factory=extractor_factory,
    )

    metrics = dict(solution["metrics"])
    baseline_summary: dict[str, Any] | None = None
    if include_baseline:
        baseline = await _run_batch_async(
            records,
            schema=schema,
            max_reflection_cycles=0,
            max_retry_attempts=1,
            max_recoveries=0,
            base_delay=0.0,
            jitter_seed=seed_val,
            extractor_factory=extractor_factory,
        )
        base_rate = baseline["metrics"]["reconciled_rate"]
        metrics["first_pass_valid_rate"] = base_rate
        metrics["recovery_gain_pct"] = round((metrics["reconciled_rate"] - base_rate) * 100.0, 2)
        baseline_summary = dict(baseline["metrics"])

    return {
        "metrics": metrics,
        "baseline_metrics": baseline_summary,
        "reconciled": solution["reconciled"],
        "quarantined": solution["quarantined"],
    }


def reconcile_invoice_batch(
    invoices: Iterable[Mapping[str, Any]] | None = None,
    *,
    max_reflection_cycles: int = 3,
    max_retry_attempts: int = 3,
    max_recoveries: int = 1,
    base_delay: float = 0.2,
    jitter_seed: int = 42,
    include_baseline: bool = True,
    extractor_factory: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Run cyclical reflection extraction and cross-field AP reconciliation on an invoice batch."""
    return asyncio.run(
        reconcile_invoice_batch_async(
            invoices,
            max_reflection_cycles=max_reflection_cycles,
            max_retry_attempts=max_retry_attempts,
            max_recoveries=max_recoveries,
            base_delay=base_delay,
            jitter_seed=jitter_seed,
            include_baseline=include_baseline,
            extractor_factory=extractor_factory,
        )
    )


def run_use_case(seed: int = 42) -> dict[str, Any]:
    """Standard entrypoint for `python -m use_cases`."""
    seed_val = _require_strict_int(seed, "seed")
    invoices = build_sample_invoices(count=12, seed=seed_val)
    outcome = reconcile_invoice_batch(invoices, jitter_seed=seed_val, include_baseline=True)
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": outcome["metrics"],
        "result": {
            "reconciled_invoice_ids": [r["invoice_id"] for r in outcome["reconciled"]],
            "quarantined_doc_ids": [q["doc_id"] for q in outcome["quarantined"]],
            "baseline_metrics": outcome["baseline_metrics"],
            "sample_reconciled": outcome["reconciled"][:2],
        },
    }
