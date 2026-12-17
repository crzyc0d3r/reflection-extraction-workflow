# Event-Driven Structured Extraction Workflow with Reflection Retries

Typed `asyncio` event-driven workflow engine supporting cyclical validation-reflection loops, tenacity-style retry policies, and recovery budgets — implemented purely with the Python standard library.

## Overview & Motivation

Rigid directed acyclic graph (DAG) orchestrators cannot cleanly express cyclical LLM validation-and-repair loops, while ad-hoc `while` loops lack typed event contracts, exponential backoff retries, static reachability checks, and bounded recovery budgets.

Inspired by LlamaIndex's event-driven workflow patterns for [Reflection Workflows](https://developers.llamaindex.ai/python/examples/workflow/reflection/) and [Step Retry Policies](https://developers.llamaindex.ai/python/llamaagents/workflows/retry_steps/), `reflection-extraction-workflow` models multi-turn structured JSON extraction as a strongly typed `asyncio` event bus:

1. **Typed Event Bus & Static Graph Validation**: `@step`-decorated `async` handlers declare their input and output contracts using `Event` dataclasses and `typing.Union` / `A | B` type annotations. At registration/validation time, `validate_workflow_graph()` verifies the directed topology and fails fast with `WorkflowValidationError` if a workflow lacks a `StartEvent` consumer, lacks a `StopEvent` producer, leaves a non-`StopEvent` emission unhandled, contains unreachable `@step` handlers, or traps execution in an infinite sink cycle with no path to `StopEvent`.
2. **Cyclical Validation-Reflection Loop**: `StructuredExtractionWorkflow` pairs an `extract` step (`StartEvent | ValidationErrorEvent -> ExtractionDone`) with a declarative `validate` step (`ExtractionDone -> StopEvent | ValidationErrorEvent`). When raw output contains broken JSON syntax or violates recursive field constraints (required keys, strict numeric/boolean types, numeric bounds, regex patterns, enum sets, arrays, and nested objects), `validate` emits a `ValidationErrorEvent(errors, raw_output, attempt)` with exact JSONPath diagnostics back to `extract` up to `max_reflection_cycles`.
3. **Tenacity-Style Step Retries & `@catch_error` Recovery Budgets**: Transient transport or gateway failures inside `@step` handlers are retried in-place according to per-step `RetryPolicy` rules (exception-type matching, base delay, exponential multiplier, max delay, optional seeded deterministic jitter, and pluggable `sleep_fn` callbacks). Exhausted step exceptions can be intercepted by `@catch_error` recovery handlers subject to a global `max_recoveries` circuit breaker (`WorkflowBudgetExceeded`).
4. **Deterministic Audit Tracing**: Every transition, event summary, retry delay, recovery invocation, and reflection critique is recorded into an `ExecutionTrace` for deterministic replay and budget enforcement.

## Architecture Diagram

![The extraction workflow separates transient retries from schema feedback and stops at the configured budgets.](docs/architecture.svg)

## CODE MAP

| Path | Responsibility |
| --- | --- |
| `reflection_workflow/__init__.py` | Public package exports for events, decorators, engine, schema validator, workflow, and adapters. |
| `reflection_workflow/events.py` | `Event`, `StartEvent`, `StopEvent`, `StepFailureEvent`, `@step`, `@catch_error`, and static `validate_workflow_graph` topology checker. |
| `reflection_workflow/engine.py` | Async `Workflow` dispatcher, `RetryPolicy` exponential backoff calculator, `max_recoveries` / `max_steps` circuit breakers, and `ExecutionTrace` recorder. |
| `reflection_workflow/extractor.py` | Declarative `FieldSpec` / `SchemaSpec` / `SchemaValidator`, reflection prompt builders, `ExtractionDone`, `ValidationErrorEvent`, and cyclical `StructuredExtractionWorkflow`. |
| `reflection_workflow/llm_adapter.py` | Optional zero-dependency `urllib.request` adapters (`OpenAIUrllibExtractor`, `AnthropicUrllibExtractor`) alongside offline `RuleBasedReflectiveExtractor` and `ScriptedFaultExtractor`. |
| `reflection_workflow/cli.py` | CLI runner demonstrating 3-attempt reflection repair, exponential backoff retries + circuit breaker, and static graph validation diagnostics. |
| `reflection_workflow/__main__.py` | Module execution entrypoint for `python -m reflection_workflow`. |
| `tests/__init__.py` | Test package marker. |
| `tests/test_workflow.py` | End-to-end and unit tests for reflection loops, schema constraints, retry backoff timings, budget limits, static graph validation, HTTP adapters, and CLI output. |
| `tests/test_use_cases.py` | Unit tests for practical use cases, core input-hardening regressions, determinism under varying `PYTHONHASHSEED`, and benchmark harness CLI/schema invariants. |
| `use_cases/__init__.py` | Practical use-case package exports and deterministic registry runner. |
| `use_cases/__main__.py` | CLI entrypoint for `python -m use_cases` (`--json`, `--seed`, `--only`). |
| `use_cases/invoice_ap_reconciliation.py` | Accounts payable invoice extraction and cross-field arithmetic reconciliation via `StructuredExtractionWorkflow`. |
| `use_cases/incident_triage_pipeline.py` | Custom multi-stage `Workflow` subclass with dual schema/policy reflection loops, catalog retries, and `@catch_error` degraded fallback. |
| `use_cases/workflow_resilience_planner.py` | Static workflow topology gate (`validate_workflow_graph`) and virtual-clock SLA resilience policy planner across `RetryPolicy` tiers. |
| `benchmarks/__init__.py` | Offline benchmark package marker. |
| `benchmarks/bench_use_cases.py` | Offline `time.perf_counter()` latency, isolated `tracemalloc` memory, baseline-comparison, and multi-scale benchmark suite. |

## Run & Test Instructions

Requires Python 3.10+ (no external packages needed; see `requirements.txt`).

### 1. Run the Built-in Workflow Demonstrations

```bash
python -m reflection_workflow
```

Emit machine-readable JSON output or extract custom text against the purchase order schema:

```bash
python -m reflection_workflow --json
python -m reflection_workflow --text "order_id: PO-1204, priority: high, discount_rate: 10%, name: Acme Corp, tier: preferred, verified: true, - sku: SSD-4TB, quantity: 6, unit_price: 410.0"
```

### 2. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Live LLM Extraction via Environment Variables

The built-in demos use scripted responses. With `--text`, `create_default_extractor()` selects OpenAI if `OPENAI_API_KEY` is set, then Anthropic if both `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` are set. Otherwise it runs `RuleBasedReflectiveExtractor` offline. Choose one provider configuration for live extraction.

```bash
# OpenAI Chat Completions API
export OPENAI_API_KEY="sk-..."
export OPENAI_MODEL="gpt-4o-mini"   # optional; defaults to gpt-4o-mini
python -m reflection_workflow --text "order_id: PO-8840, priority: medium, discount_rate: 5%, vendor: Orbit Labs (preferred, verified), 3x NIC-100G at 950.00"

# Anthropic Messages API (both ANTHROPIC_API_KEY and ANTHROPIC_MODEL are required)
export ANTHROPIC_API_KEY="sk-ant-..."
export ANTHROPIC_MODEL="your-anthropic-model-id"
python -m reflection_workflow --text "order_id: PO-8840, priority: medium, discount_rate: 5%, vendor: Orbit Labs (preferred, verified), 3x NIC-100G at 950.00"
```

## Quick Programmatic Example

```python
import asyncio
from reflection_workflow import (
    FieldSpec,
    RetryPolicy,
    SchemaSpec,
    ScriptedFaultExtractor,
    StructuredExtractionWorkflow,
)

schema = SchemaSpec(
    name="InvoiceSummary",
    fields=[
        FieldSpec("invoice_id", "string", pattern=r"^INV-\d{4}$"),
        FieldSpec("status", "string", enum=("pending", "paid", "void")),
        FieldSpec("tax_rate", "number", min_value=0.0, max_value=0.3),
    ],
)

extractor = ScriptedFaultExtractor([
    '{"invoice_id": "INV-2048", "status": "paid",',                  # Attempt 1: malformed JSON
    '{"invoice_id": "INV-2048", "status": "settled", "tax_rate": 2}', # Attempt 2: enum + bound errors
    '{"invoice_id": "INV-2048", "status": "paid", "tax_rate": 0.08}', # Attempt 3: repaired via feedback
])

workflow = StructuredExtractionWorkflow(
    schema=schema,
    extractor=extractor,
    max_reflection_cycles=3,
    retry_policy=RetryPolicy(max_attempts=3, base_delay=0.2, multiplier=2.0),
)

outcome = asyncio.run(workflow.run(text="Invoice INV-2048 paid with 8% tax."))
print(outcome.result)
print(outcome.trace.format_report())
```

## Practical Use Cases

Three standalone offline workflows in `use_cases/` demonstrate how typed events, cyclical validation-reflection loops, retry policies, and recovery budgets apply to operational problems:

1. **Accounts Payable Invoice Reconciliation** (`use_cases/invoice_ap_reconciliation.py`): Runs multi-line vendor invoices through `StructuredExtractionWorkflow` using a recursive `SchemaSpec` with arithmetic `custom_validators` (line totals, subtotal, discount, tax, total due, and `payment_terms` to `due_days` consistency) and an optional pluggable `extractor_factory`. Cyclical `ValidationErrorEvent` feedback repairs truncated JSON, invalid enums/units, and extractor arithmetic drift while preserving genuine vendor overcharges in source memos for quarantine; `RetryPolicy` and scoped `@catch_error` absorb transient gateway faults, and `WorkflowBudgetExceeded` isolates unreconcilable invoices.
2. **Multi-Stage Incident Triage and Escalation** (`use_cases/incident_triage_pipeline.py`): Directly subclasses `Workflow` (`IncidentTriageWorkflow`, statically checked via `validate_workflow_graph`) with five custom `Event` types, optional pluggable `extractor_fn`/`catalog_lookup_fn` hooks, true interleaved `asyncio.gather` concurrency with isolated per-run `WorkflowContext`, and two cyclical feedback loops — schema validation reflection (including `sev1` justification checks) and SRE escalation policy auditing (`enrich_and_route <-> audit_escalation_policy`) — plus step-scoped `RetryPolicy` backoff and a `@catch_error` static-catalog fallback for persistent service-catalog outages.
3. **Workflow Topology Gate and SLA Resilience Policy Planner** (`use_cases/workflow_resilience_planner.py`): Accepts caller-supplied or default candidate `Workflow` blueprints for static validation via `validate_workflow_graph()` (rejecting invalid recovery step filters, unhandled events, and sink cycles) and replays seeded transient bursts, multi-cycle schema/custom-validator faults, and fast-failing `PermanentAdapterError` records (1 call, 0 retries, 0 recoveries) through a shared `StructuredExtractionWorkflow` subclass across five `RetryPolicy` + reflection budget profiles (`single_pass_baseline`, `retry_only`, `reflection_only`, `balanced_hybrid`, `aggressive_recovery`) using virtual-clock callbacks to select the SLA-optimal configuration.

Run all practical use cases offline (no API keys required):

```bash
python -m use_cases
python -m use_cases --json --seed 42
python -m use_cases --only incident_triage_pipeline --json
```

## Benchmarks

Run the offline benchmark suite (real `time.perf_counter()` latency on a pre-created `asyncio` event loop with fixture construction excluded from timed loops, separate isolated `tracemalloc` peak heap measurement, baseline comparisons, and full-period multi-scale batch sweeps):

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
```

Measured locally on Python 3.13 (Windows, offline deterministic workloads with `--runs 20 --seed 42`, virtual-clock retry callbacks so wall-clock timings measure pure workflow engine overhead while `simulated_backoff_seconds` / `p95_backoff_s` record exact policy delays):

| Use Case | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak Memory (KiB) | Baseline vs. Workflow Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `invoice_ap_reconciliation` (12 invoices) | 5.57 | 5.08 | 7.62 | 179.5 | 119.9 | Valid rate `41.7%` -> `91.7%` (`+50.0 pp`), 1 poison pill quarantined (`5.57 ms` vs `2.00 ms` single-pass, `2.79x`) |
| `incident_triage_pipeline` (12 alerts, interleaved concurrent) | 2.37 | 2.31 | 2.55 | 421.6 | 132.3 | Compliant dispatch `41.7%` -> `91.7%` (`+50.0 pp`), `100%` SLA compliance (`2.37 ms` vs `0.39 ms` sync DAG, `6.11x`) |
| `workflow_resilience_planner` (20 jobs x 5 policies) | 12.58 | 11.69 | 19.82 | 79.5 | 94.9 | Success rate `40.0%` -> `90.0%` (`+50.0 pp`, `balanced_hybrid` at `0.103 s` p95 backoff & `1.90` calls/doc); 5-policy sweep `8.48x` vs 1-policy baseline (`1.48 ms`), steady-state `balanced_hybrid` `2.93 ms` (`72.2 KiB`) vs `1.48 ms` (`51.1 KiB`) baseline (`1.98x`), topology gate `0.94 ms` |

Timings vary by hardware and OS scheduling; `quality_metrics` are deterministic for any fixed `--seed` and invariant across `PYTHONHASHSEED`.

## References

- LlamaIndex Workflows — Reflection Example: https://developers.llamaindex.ai/python/examples/workflow/reflection/
- LlamaIndex Workflows — Retry Steps Guide: https://developers.llamaindex.ai/python/llamaagents/workflows/retry_steps/
