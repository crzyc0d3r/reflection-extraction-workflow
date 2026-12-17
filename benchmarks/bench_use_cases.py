"""Offline latency, memory, baseline-comparison, and scaling benchmarks for practical use cases.

Measures real wall-clock latency with ``time.perf_counter()`` on a pre-created
``asyncio`` event loop (excluding fixture generation and event-loop construction from
timed loops) and measures peak Python heap allocation in a separate isolated
``tracemalloc`` pass so memory tracking never contaminates timing percentiles.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

from use_cases import (
    incident_triage_pipeline,
    invoice_ap_reconciliation,
    workflow_resilience_planner,
)


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (bool not allowed), got {value!r}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _percentile(sorted_samples: list[float], quantile: float) -> float:
    if not sorted_samples:
        raise ValueError("Cannot compute percentile of empty samples.")
    pos = quantile * (len(sorted_samples) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_samples[lo]
    return sorted_samples[lo] + (pos - lo) * (sorted_samples[hi] - sorted_samples[lo])


def _safe_ratio(numerator: float, denominator: float) -> float:
    return round(numerator / denominator, 3) if denominator > 0.0 else 0.0


def _measure_timing(fn: Callable[[], Any], runs: int) -> tuple[dict[str, float], Any]:
    """Warm up once, then measure ``runs`` wall-clock executions using time.perf_counter()."""
    last_result = fn()  # Warmup outside timed loop
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last_result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)

    samples_ms.sort()
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = _percentile(samples_ms, 0.50)
    p95_ms = _percentile(samples_ms, 0.95)
    ops_per_sec = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0

    return (
        {
            "mean_ms": round(mean_ms, 4),
            "p50_ms": round(p50_ms, 4),
            "p95_ms": round(p95_ms, 4),
            "ops_per_sec": round(ops_per_sec, 2),
        },
        last_result,
    )


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak Python heap allocation in KiB inside an isolated tracemalloc pass."""
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.stop()
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if was_tracing:
            tracemalloc.start()
    return round(peak_bytes / 1024.0, 2)


def _benchmark_invoice_reconciliation(
    loop: asyncio.AbstractEventLoop,
    runs: int,
    seed: int,
) -> dict[str, Any]:
    # Pre-build fixtures outside timed loops using exact multiples of period-12 fault cycle
    invoices_12 = invoice_ap_reconciliation.build_sample_invoices(count=12, seed=seed)
    scale_fixtures = {
        size: invoice_ap_reconciliation.build_sample_invoices(count=size, seed=seed)
        for size in (12, 24, 48)
    }

    def run_solution() -> dict[str, Any]:
        return loop.run_until_complete(
            invoice_ap_reconciliation.reconcile_invoice_batch_async(
                invoices_12,
                jitter_seed=seed,
                include_baseline=False,
            )
        )

    def run_baseline() -> dict[str, Any]:
        return loop.run_until_complete(
            invoice_ap_reconciliation.run_baseline_single_pass_async(
                invoices_12,
                jitter_seed=seed,
            )
        )

    sol_timing, sol_out = _measure_timing(run_solution, runs)
    base_timing, base_out = _measure_timing(run_baseline, runs)
    sol_mem_kb = _measure_peak_memory_kb(run_solution)
    base_mem_kb = _measure_peak_memory_kb(run_baseline)

    scale_runs = max(1, min(8, runs))
    scaling: list[dict[str, Any]] = []
    for size, fixture in scale_fixtures.items():
        st, so = _measure_timing(
            lambda f=fixture: loop.run_until_complete(
                invoice_ap_reconciliation.reconcile_invoice_batch_async(
                    f, jitter_seed=seed, include_baseline=False
                )
            ),
            scale_runs,
        )
        scaling.append(
            {
                "batch_size": size,
                "mean_ms": st["mean_ms"],
                "p95_ms": st["p95_ms"],
                "reconciled_rate": so["metrics"]["reconciled_rate"],
            }
        )

    sol_m = sol_out["metrics"]
    base_m = base_out["metrics"]
    quality_metrics = {
        "batch_size": sol_m["batch_size"],
        "baseline_valid_rate": base_m["reconciled_rate"],
        "solution_reconciled_rate": sol_m["reconciled_rate"],
        "recovery_gain_pct": round(
            (sol_m["reconciled_rate"] - base_m["reconciled_rate"]) * 100.0, 2
        ),
        "arithmetic_violations_repaired": sol_m["arithmetic_violations_repaired"],
        "syntax_errors_repaired": sol_m["syntax_errors_repaired"],
        "transient_retries_absorbed": sol_m["transient_retries_absorbed"],
        "total_recoveries_used": sol_m["total_recoveries_used"],
        "quarantined_count": sol_m["quarantined_count"],
        "total_reconciled_amount_usd": sol_m["total_reconciled_amount_usd"],
        "simulated_backoff_seconds": sol_m["simulated_backoff_seconds"],
    }

    return {
        "slug": invoice_ap_reconciliation.SLUG,
        "runs": runs,
        "mean_ms": sol_timing["mean_ms"],
        "p50_ms": sol_timing["p50_ms"],
        "p95_ms": sol_timing["p95_ms"],
        "ops_per_sec": sol_timing["ops_per_sec"],
        "peak_memory_kb": sol_mem_kb,
        "baseline": {
            "label": "single_pass_schema_extract",
            "mean_ms": base_timing["mean_ms"],
            "p50_ms": base_timing["p50_ms"],
            "p95_ms": base_timing["p95_ms"],
            "ops_per_sec": base_timing["ops_per_sec"],
            "peak_memory_kb": base_mem_kb,
            "latency_ratio_vs_baseline": _safe_ratio(
                sol_timing["mean_ms"], base_timing["mean_ms"]
            ),
        },
        "scaling": scaling,
        "quality_metrics": quality_metrics,
    }


def _benchmark_incident_triage(
    loop: asyncio.AbstractEventLoop,
    runs: int,
    seed: int,
) -> dict[str, Any]:
    # Pre-build fixtures outside timed loops using exact multiples of period-12 fault cycle
    alerts_12 = incident_triage_pipeline.build_sample_incidents(count=12, seed=seed)
    scale_fixtures = {
        size: incident_triage_pipeline.build_sample_incidents(count=size, seed=seed)
        for size in (12, 24, 48)
    }

    def run_solution() -> dict[str, Any]:
        return loop.run_until_complete(
            incident_triage_pipeline.triage_incident_batch_async(
                alerts_12,
                jitter_seed=seed,
                concurrent=True,
                include_baseline=False,
            )
        )

    def run_baseline() -> dict[str, Any]:
        return incident_triage_pipeline.run_baseline_dag_triage(alerts_12)

    sol_timing, sol_out = _measure_timing(run_solution, runs)
    base_timing, base_out = _measure_timing(run_baseline, runs)
    sol_mem_kb = _measure_peak_memory_kb(run_solution)
    base_mem_kb = _measure_peak_memory_kb(run_baseline)

    scale_runs = max(1, min(8, runs))
    scaling: list[dict[str, Any]] = []
    for size, fixture in scale_fixtures.items():
        st, so = _measure_timing(
            lambda f=fixture: loop.run_until_complete(
                incident_triage_pipeline.triage_incident_batch_async(
                    f, jitter_seed=seed, concurrent=True, include_baseline=False
                )
            ),
            scale_runs,
        )
        scaling.append(
            {
                "batch_size": size,
                "mean_ms": st["mean_ms"],
                "p95_ms": st["p95_ms"],
                "workflow_dispatch_rate": so["metrics"]["workflow_dispatch_rate"],
            }
        )

    sol_m = sol_out["metrics"]
    base_m = base_out["metrics"]
    quality_metrics = {
        "incidents_processed": sol_m["incidents_processed"],
        "baseline_dispatch_rate": base_m["dispatch_rate"],
        "workflow_dispatch_rate": sol_m["workflow_dispatch_rate"],
        "dispatch_gain_pct": round(
            (sol_m["workflow_dispatch_rate"] - base_m["dispatch_rate"]) * 100.0, 2
        ),
        "sla_compliance_rate": sol_m["sla_compliance_rate"],
        "schema_reflections_used": sol_m["schema_reflections_used"],
        "policy_corrections_used": sol_m["policy_corrections_used"],
        "transient_lookup_retries": sol_m["transient_lookup_retries"],
        "degraded_catalog_recoveries": sol_m["degraded_catalog_recoveries"],
        "escalated_to_manual_count": sol_m["escalated_to_manual_count"],
    }

    return {
        "slug": incident_triage_pipeline.SLUG,
        "runs": runs,
        "mean_ms": sol_timing["mean_ms"],
        "p50_ms": sol_timing["p50_ms"],
        "p95_ms": sol_timing["p95_ms"],
        "ops_per_sec": sol_timing["ops_per_sec"],
        "peak_memory_kb": sol_mem_kb,
        "baseline": {
            "label": "linear_dag_single_pass",
            "mean_ms": base_timing["mean_ms"],
            "p50_ms": base_timing["p50_ms"],
            "p95_ms": base_timing["p95_ms"],
            "ops_per_sec": base_timing["ops_per_sec"],
            "peak_memory_kb": base_mem_kb,
            "latency_ratio_vs_baseline": _safe_ratio(
                sol_timing["mean_ms"], base_timing["mean_ms"]
            ),
        },
        "scaling": scaling,
        "quality_metrics": quality_metrics,
    }


def _benchmark_resilience_planner(
    loop: asyncio.AbstractEventLoop,
    runs: int,
    seed: int,
) -> dict[str, Any]:
    # Pre-build fixtures outside timed loops using exact multiples of period-20 fault cycle
    workload_20 = workflow_resilience_planner.build_fault_workload(count=20, seed=seed)
    profiles = workflow_resilience_planner.default_policy_profiles()
    profile_by_name = {p.name: p for p in profiles}
    baseline_profile = profiles[0]
    scale_fixtures = {
        size: workflow_resilience_planner.build_fault_workload(count=size, seed=seed)
        for size in (20, 40, 60)
    }

    # Measure one-time static topology gate separately from repeated multi-policy replay
    topo_timing, topo_out = _measure_timing(
        workflow_resilience_planner.evaluate_workflow_blueprints,
        max(1, min(5, runs)),
    )

    def run_solution() -> dict[str, Any]:
        return loop.run_until_complete(
            workflow_resilience_planner.plan_resilience_policy_async(
                workload_20,
                profiles=profiles,
                include_topology_gate=False,
                seed=seed,
            )
        )

    def run_baseline() -> dict[str, Any]:
        return loop.run_until_complete(
            workflow_resilience_planner.evaluate_single_policy_async(
                workload_20,
                baseline_profile,
                seed=seed,
            )
        )

    sol_timing, sol_out = _measure_timing(run_solution, runs)
    base_timing, base_out = _measure_timing(run_baseline, runs)

    selected_name = (
        sol_out["metrics"]["recommended_policy"]
        or sol_out["metrics"]["best_available_policy"]
    )
    recommended_profile = profile_by_name[selected_name]

    def run_recommended_only() -> dict[str, Any]:
        return loop.run_until_complete(
            workflow_resilience_planner.evaluate_single_policy_async(
                workload_20,
                recommended_profile,
                seed=seed,
            )
        )

    rec_timing, rec_out = _measure_timing(run_recommended_only, runs)
    sol_mem_kb = _measure_peak_memory_kb(run_solution)
    base_mem_kb = _measure_peak_memory_kb(run_baseline)
    rec_mem_kb = _measure_peak_memory_kb(run_recommended_only)

    scale_runs = max(1, min(6, runs))
    scaling: list[dict[str, Any]] = []
    for size, fixture in scale_fixtures.items():
        st, so = _measure_timing(
            lambda f=fixture: loop.run_until_complete(
                workflow_resilience_planner.plan_resilience_policy_async(
                    f,
                    profiles=profiles,
                    include_topology_gate=False,
                    seed=seed,
                )
            ),
            scale_runs,
        )
        scaling.append(
            {
                "corpus_size": size,
                "mean_ms": st["mean_ms"],
                "p95_ms": st["p95_ms"],
                "recommended_policy": so["metrics"]["recommended_policy"],
            }
        )

    sol_m = sol_out["metrics"]
    quality_metrics = {
        "corpus_size": sol_m["corpus_size"],
        "valid_blueprints": topo_out["valid_blueprints"],
        "rejected_blueprints": topo_out["rejected_blueprints"],
        "recommended_policy": sol_m["recommended_policy"],
        "baseline_success_rate": base_out["success_rate"],
        "recommended_success_rate": sol_m["recommended_success_rate"],
        "success_rate_gain_pct": round(
            (sol_m["recommended_success_rate"] - base_out["success_rate"]) * 100.0, 2
        ),
        "recommended_p95_backoff_s": sol_m["recommended_p95_backoff_s"],
        "recommended_mean_calls": sol_m["recommended_mean_calls"],
        "recommended_recoveries_used": rec_out["total_recoveries_used"],
        "permanent_errors_fast_failed": sol_m["permanent_errors_fast_failed"],
        "permanent_fast_fail_verified": sol_m["permanent_fast_fail_verified"],
    }

    return {
        "slug": workflow_resilience_planner.SLUG,
        "runs": runs,
        "mean_ms": sol_timing["mean_ms"],
        "p50_ms": sol_timing["p50_ms"],
        "p95_ms": sol_timing["p95_ms"],
        "ops_per_sec": sol_timing["ops_per_sec"],
        "peak_memory_kb": sol_mem_kb,
        "topology_gate_mean_ms": topo_timing["mean_ms"],
        "baseline": {
            "label": "single_pass_policy_eval",
            "mean_ms": base_timing["mean_ms"],
            "p50_ms": base_timing["p50_ms"],
            "p95_ms": base_timing["p95_ms"],
            "ops_per_sec": base_timing["ops_per_sec"],
            "peak_memory_kb": base_mem_kb,
            "latency_ratio_vs_baseline": _safe_ratio(
                sol_timing["mean_ms"], base_timing["mean_ms"]
            ),
            "recommended_single_policy": selected_name,
            "recommended_single_policy_mean_ms": rec_timing["mean_ms"],
            "recommended_single_policy_p95_ms": rec_timing["p95_ms"],
            "recommended_single_policy_peak_memory_kb": rec_mem_kb,
            "recommended_vs_baseline_ratio": _safe_ratio(
                rec_timing["mean_ms"], base_timing["mean_ms"]
            ),
        },
        "scaling": scaling,
        "quality_metrics": quality_metrics,
    }


def run_benchmarks(*, runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Execute offline benchmarks across all 3 practical use cases on a shared event loop."""
    n_runs = _require_strict_int(runs, "runs", min_value=1)
    s_val = _require_strict_int(seed, "seed")
    loop = asyncio.new_event_loop()
    try:
        entries = [
            _benchmark_invoice_reconciliation(loop, n_runs, s_val),
            _benchmark_incident_triage(loop, n_runs, s_val),
            _benchmark_resilience_planner(loop, n_runs, s_val),
        ]
    finally:
        loop.close()
    return {
        "seed": s_val,
        "runs": n_runs,
        "benchmarks": entries,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline timing, memory, baseline, and scaling benchmarks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON benchmark report.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of timed iterations per use case (must be >= 1; default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for benchmark workloads (default: 42).",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1.")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m benchmarks.bench_use_cases`."""
    args = _parse_args(argv)
    report = run_benchmarks(runs=args.runs, seed=args.seed)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return 0

    print("=" * 84)
    print(f"OFFLINE USE-CASE BENCHMARKS (runs={report['runs']}, seed={report['seed']})")
    print("=" * 84)
    header = (
        f"{'Use Case':<30} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
        f"{'Ops/s':>9} {'PeakKB':>9}"
    )
    print(header)
    print("-" * 84)
    for row in report["benchmarks"]:
        print(
            f"{row['slug']:<30} {row['mean_ms']:>9.3f} {row['p50_ms']:>9.3f} "
            f"{row['p95_ms']:>9.3f} {row['ops_per_sec']:>9.1f} {row['peak_memory_kb']:>9.1f}"
        )
        base = row["baseline"]
        print(
            f"  baseline ({base['label']}): mean={base['mean_ms']:.3f}ms, "
            f"p95={base['p95_ms']:.3f}ms, peak={base['peak_memory_kb']:.1f}KB, "
            f"sweep_ratio={base['latency_ratio_vs_baseline']:.2f}x"
        )
        if "recommended_single_policy_mean_ms" in base:
            print(
                f"  steady-state ({base['recommended_single_policy']}): "
                f"mean={base['recommended_single_policy_mean_ms']:.3f}ms, "
                f"p95={base['recommended_single_policy_p95_ms']:.3f}ms, "
                f"peak={base['recommended_single_policy_peak_memory_kb']:.1f}KB, "
                f"ratio_vs_baseline={base['recommended_vs_baseline_ratio']:.2f}x"
            )
        qm = row["quality_metrics"]
        print(f"  quality: {json.dumps(qm, sort_keys=True, ensure_ascii=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
