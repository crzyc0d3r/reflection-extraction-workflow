"""Practical domain use cases exercising reflection-extraction-workflow."""

from __future__ import annotations

from typing import Any

from . import (
    incident_triage_pipeline,
    invoice_ap_reconciliation,
    workflow_resilience_planner,
)

USE_CASE_MODULES = (
    invoice_ap_reconciliation,
    incident_triage_pipeline,
    workflow_resilience_planner,
)


def run_all_use_cases(seed: int = 42, *, only: str | None = None) -> list[dict[str, Any]]:
    """Run all registered practical use cases (or one selected by slug) deterministically."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer (bool not allowed), got {seed!r}.")
    if only is not None:
        matched = [mod for mod in USE_CASE_MODULES if mod.SLUG == only]
        if not matched:
            known = ", ".join(mod.SLUG for mod in USE_CASE_MODULES)
            raise ValueError(f"Unknown use case slug {only!r}; expected one of: {known}.")
        return [mod.run_use_case(seed=seed) for mod in matched]
    return [mod.run_use_case(seed=seed) for mod in USE_CASE_MODULES]


__all__ = [
    "USE_CASE_MODULES",
    "incident_triage_pipeline",
    "invoice_ap_reconciliation",
    "run_all_use_cases",
    "workflow_resilience_planner",
]
