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

```mermaid
flowchart TD
    Start(["StartEvent (unstructured text)"]) --> Extract["extract (@step + RetryPolicy)<br/>Exponential backoff on transient errors"]
    Extract -->|"ExtractionDone(raw_output, attempt)"| Validate["validate (@step + SchemaValidator)<br/>JSON syntax + recursive constraint rules"]
    Validate -->|"Valid JSON & schema"| Stop(["StopEvent (validated dict)"])
    Validate -->|"Invalid (<= max_reflection_cycles)<br/>ValidationErrorEvent(errors, raw_output, attempt)"| Extract
    Validate -->|"Exceeds max_reflection_cycles"| BudgetErr(["WorkflowBudgetExceeded"])
    Extract -.->|"Retries exhausted: StepFailureEvent"| CatchErr["recover_extraction_failure (@catch_error)<br/>Enforces global max_recoveries budget"]
    CatchErr -->|"Recovery <= max_recoveries<br/>ValidationErrorEvent"| Extract
    CatchErr -.->|"Exceeds max_recoveries"| BudgetErr
```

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

By default, `create_default_extractor()` runs completely offline using `RuleBasedReflectiveExtractor`. To use a live HTTP LLM endpoint via stdlib `urllib.request`, set either OpenAI or Anthropic environment variables:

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

## References

- LlamaIndex Workflows — Reflection Example: https://developers.llamaindex.ai/python/examples/workflow/reflection/
- LlamaIndex Workflows — Retry Steps Guide: https://developers.llamaindex.ai/python/llamaagents/workflows/retry_steps/
