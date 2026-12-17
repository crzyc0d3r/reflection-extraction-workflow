"""Comprehensive offline unit tests for practical use cases, core hardening, and benchmarks."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc
from typing import Any
import unittest

from benchmarks import bench_use_cases
from reflection_workflow import (
    Event,
    ExtractionRequest,
    FieldSpec,
    PermanentAdapterError,
    RetryPolicy,
    RuleBasedReflectiveExtractor,
    SchemaSpec,
    SchemaValidator,
    StartEvent,
    StopEvent,
    StructuredExtractionWorkflow,
    Workflow,
    step,
    validate_workflow_graph,
)
from use_cases import (
    USE_CASE_MODULES,
    incident_triage_pipeline,
    invoice_ap_reconciliation,
    run_all_use_cases,
    workflow_resilience_planner,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STRIPPED_API_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
)


def _offline_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in STRIPPED_API_KEYS:
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


class TestCoreHardeningRegressions(unittest.TestCase):
    """Regression tests for strict input validation and heuristic repair fixes in core."""

    def test_retry_policy_rejects_bool_and_non_finite_parameters_and_clamps_overflow(self) -> None:
        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryPolicy(base_delay=float("nan"))
        with self.assertRaises(ValueError):
            RetryPolicy(multiplier=float("inf"))
        with self.assertRaises(ValueError):
            RetryPolicy(max_delay=float("nan"))
        with self.assertRaises(ValueError):
            RetryPolicy(jitter=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RetryPolicy(jitter_seed=False)  # type: ignore[arg-type]

        policy = RetryPolicy(max_attempts=3, base_delay=0.25, multiplier=2.0, max_delay=10.0)
        with self.assertRaises(ValueError):
            policy.compute_delay(True)  # type: ignore[arg-type]
        # Large retry_number must clamp cleanly to max_delay rather than raising OverflowError
        self.assertEqual(policy.compute_delay(2000), 10.0)

    def test_workflow_and_extraction_reject_bool_budgets_and_bad_recovery_types(self) -> None:
        schema = SchemaSpec("Tiny", [FieldSpec("ok", "boolean")])
        with self.assertRaises(ValueError):
            StructuredExtractionWorkflow(
                schema=schema,
                extractor=RuleBasedReflectiveExtractor(),
                max_reflection_cycles=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            StructuredExtractionWorkflow(
                schema=schema,
                extractor=RuleBasedReflectiveExtractor(),
                max_steps=True,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            StructuredExtractionWorkflow(
                schema=schema,
                extractor=RuleBasedReflectiveExtractor(),
                max_recoveries=False,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            StructuredExtractionWorkflow(
                schema=schema,
                extractor=RuleBasedReflectiveExtractor(),
                recovery_exception_types=(),
            )

    def test_rule_based_extractor_labeled_enum_bool_string_nan_and_fenced_recovery(self) -> None:
        schema = SchemaSpec(
            name="AlertSnippet",
            fields=[
                FieldSpec("severity", "string", enum=("low", "medium", "high", "critical")),
                FieldSpec("verified", "boolean"),
            ],
        )
        extractor = RuleBasedReflectiveExtractor()
        # "low" appears in notes, but explicit label "severity: critical" must win
        extracted = extractor._heuristic_extract_object(
            "severity: critical\nnotes: low noise floor\nverified: false\n",
            schema,
        )
        self.assertEqual(extracted["severity"], "critical")
        self.assertIs(extracted["verified"], False)

        # Repairing string "false" for boolean field must yield False, not bool("false")==True
        bool_spec = FieldSpec("verified", "boolean")
        self.assertIs(extractor._repair_value("false", None, bool_spec), False)
        self.assertIs(extractor._repair_value("no", None, bool_spec), False)
        self.assertIs(extractor._repair_value("true", None, bool_spec), True)

        # Repairing string "nan"/"inf" for number field must yield finite fallback, never NaN
        num_spec = FieldSpec("score", "number", min_value=0.0, max_value=100.0)
        repaired_nan = extractor._repair_value("nan", 50.0, num_spec)
        self.assertTrue(math.isfinite(repaired_nan))
        self.assertEqual(repaired_nan, 50.0)
        repaired_inf = extractor._repair_value("inf", None, num_spec)
        self.assertTrue(math.isfinite(repaired_inf))
        self.assertEqual(repaired_inf, 0.0)

        # Best-effort parser unwraps truncated markdown JSON fences and closes open brackets
        fenced = '```json\n{"severity": "critical", "tags": ["a", "b",\n'
        recovered = extractor._best_effort_parse(fenced)
        self.assertEqual(recovered.get("severity"), "critical")
        self.assertEqual(recovered.get("tags"), ["a", "b"])


class TestInvoiceAPReconciliation(unittest.TestCase):
    """End-to-end, invariant, baseline, vendor-overcharge, and boundary tests for Use Case 1."""

    def test_end_to_end_reconciliation_invariants_and_baseline_gain(self) -> None:
        sample = invoice_ap_reconciliation.build_sample_invoices(count=12, seed=42)
        outcome = invoice_ap_reconciliation.reconcile_invoice_batch(
            sample,
            jitter_seed=42,
            include_baseline=True,
        )
        m = outcome["metrics"]
        base_m = outcome["baseline_metrics"]
        self.assertIsNotNone(base_m)

        self.assertEqual(m["batch_size"], 12)
        self.assertEqual(m["reconciled_count"], 11)
        self.assertEqual(m["quarantined_count"], 1)
        self.assertAlmostEqual(m["reconciled_rate"], round(11 / 12, 4))
        self.assertAlmostEqual(m["first_pass_valid_rate"], round(5 / 12, 4))
        self.assertGreater(m["reconciled_rate"], m["first_pass_valid_rate"])
        self.assertAlmostEqual(m["recovery_gain_pct"], 50.0)
        self.assertGreaterEqual(m["arithmetic_violations_repaired"], 3)
        self.assertGreaterEqual(m["syntax_errors_repaired"], 2)
        self.assertEqual(m["transient_retries_absorbed"], 4)
        self.assertEqual(m["total_recoveries_used"], 1)

        # 4 retries across 2 transient docs (2 retries each: base=0.2, mult=2.0 -> 0.2 + 0.4 = 0.6/doc)
        # Flat multiplier=1.0 max with jitter=0.05 would be <= 4*(0.2+0.05) = 1.00s; exponential > 1.20s
        self.assertGreater(m["simulated_backoff_seconds"], 1.20)
        self.assertLessEqual(m["simulated_backoff_seconds"], 1.40)

        # Only poison-pill AP-012 should be quarantined via max_reflection_cycles
        self.assertEqual([q["doc_id"] for q in outcome["quarantined"]], ["AP-012"])
        self.assertEqual(outcome["quarantined"][0]["budget_type"], "max_reflection_cycles")

        # Independent oracle verification of every reconciled invoice's schema + exact arithmetic
        validator = SchemaValidator(invoice_ap_reconciliation.build_invoice_schema())
        recomputed_usd = 0.0
        for rec in outcome["reconciled"]:
            ext = rec["extracted"]
            val_res = validator.validate_json(json.dumps(ext))
            self.assertTrue(val_res.is_valid, f"{rec['doc_id']} failed schema validation: {val_res.errors}")
            expected_sub = 0.0
            for item in ext["line_items"]:
                expected_lt = round(item["quantity"] * item["unit_price"], 2)
                self.assertAlmostEqual(item["line_total"], expected_lt, places=2)
                expected_sub = round(expected_sub + expected_lt, 2)
            self.assertAlmostEqual(ext["subtotal"], expected_sub, places=2)
            taxable = round(expected_sub * (1.0 - ext["discount_rate"]), 2)
            expected_tax = round(taxable * ext["tax_rate"], 2)
            self.assertAlmostEqual(ext["tax_amount"], expected_tax, places=2)
            expected_total = round(taxable + expected_tax, 2)
            self.assertAlmostEqual(ext["total_due"], expected_total, places=2)
            self.assertEqual(
                ext["due_days"],
                invoice_ap_reconciliation.TERMS_TO_DAYS[ext["payment_terms"]],
            )
            usd = round(expected_total * invoice_ap_reconciliation.CURRENCY_TO_USD[ext["currency"]], 2)
            self.assertAlmostEqual(rec["total_due_usd"], usd, places=2)
            recomputed_usd = round(recomputed_usd + usd, 2)

        self.assertAlmostEqual(m["total_reconciled_amount_usd"], recomputed_usd, places=2)

    def test_vendor_overcharge_in_source_memo_is_quarantined_not_overwritten(self) -> None:
        overcharged_memo = (
            "Accounts Payable Invoice Memo\n"
            "invoice_id: INV-9991\n"
            "vendor_name: Meridian Cloud Fabrics\n"
            "currency: USD\n"
            "payment_terms: NET30\n"
            "due_days: 30\n"
            "discount_rate: 0%\n"
            "tax_rate: 10%\n"
            "Line Items:\n"
            "  - sku: NVME-8TB-ENT | description: Drive | quantity: 1 | unit_price: 100.00\n"
            "subtotal: 100.00\n"
            "tax_amount: 10.00\n"
            "total_due: 999999.00\n"
        )
        res = invoice_ap_reconciliation.reconcile_invoice_batch(
            [{"doc_id": "AP-OVERCHARGE", "raw_text": overcharged_memo, "fault_profile": "clean"}],
            max_reflection_cycles=2,
            include_baseline=False,
        )
        self.assertEqual(res["metrics"]["reconciled_count"], 0)
        self.assertEqual(res["metrics"]["quarantined_count"], 1)
        self.assertEqual(res["quarantined"][0]["budget_type"], "max_reflection_cycles")
        self.assertIn("total_due_mismatch", res["quarantined"][0]["reason"])

    def test_malformed_due_days_high_budgets_and_pluggable_extractor_factory(self) -> None:
        base_doc = invoice_ap_reconciliation.build_sample_invoices(count=1, seed=42)[0]
        # Malformed due_days strings like '--15' or Unicode superscript must not crash parser
        for bad_due in ("--15", "\u00b2"):
            mutated = copy.deepcopy(base_doc)
            mutated["raw_text"] = mutated["raw_text"].replace("due_days: 15", f"due_days: {bad_due}")
            out = invoice_ap_reconciliation.reconcile_invoice_batch([mutated], include_baseline=False)
            self.assertEqual(out["metrics"]["reconciled_count"], 1)
            self.assertEqual(out["metrics"]["total_recoveries_used"], 0)

        # High max_reflection_cycles=18 must trip max_reflection_cycles, never hardcoded max_steps
        poison = [
            inv
            for inv in invoice_ap_reconciliation.build_sample_invoices(count=12, seed=42)
            if inv["fault_profile"] == "poison_unreconcilable"
        ]
        high_budget = invoice_ap_reconciliation.reconcile_invoice_batch(
            poison,
            max_reflection_cycles=18,
            include_baseline=False,
        )
        self.assertEqual(high_budget["quarantined"][0]["budget_type"], "max_reflection_cycles")
        self.assertEqual(high_budget["quarantined"][0]["limit"], 18)

        # Pluggable extractor_factory works with custom backend (and PermanentAdapterError fast-fails)
        def permanent_factory(_rec: dict[str, Any]) -> Any:
            def _fail(_req: ExtractionRequest) -> str:
                raise PermanentAdapterError("HTTP 401 unauthorized")

            return _fail

        perm_out = invoice_ap_reconciliation.reconcile_invoice_batch(
            [base_doc],
            max_recoveries=2,
            include_baseline=False,
            extractor_factory=permanent_factory,
        )
        self.assertEqual(perm_out["quarantined"][0]["budget_type"], "permanent_adapter_error")
        self.assertEqual(perm_out["quarantined"][0]["actual"], 1)
        self.assertEqual(perm_out["metrics"]["total_recoveries_used"], 0)

    def test_tight_reflection_and_recovery_budgets_change_outcomes(self) -> None:
        sample = invoice_ap_reconciliation.build_sample_invoices(count=12, seed=42)
        tight_refl = invoice_ap_reconciliation.reconcile_invoice_batch(
            sample,
            max_reflection_cycles=1,
            max_retry_attempts=3,
            max_recoveries=1,
            jitter_seed=42,
            include_baseline=False,
        )
        self.assertGreater(tight_refl["metrics"]["quarantined_count"], 1)
        self.assertLess(tight_refl["metrics"]["reconciled_count"], 11)

        zero_rec = invoice_ap_reconciliation.reconcile_invoice_batch(
            sample,
            max_reflection_cycles=3,
            max_retry_attempts=3,
            max_recoveries=0,
            jitter_seed=42,
            include_baseline=False,
        )
        quarantined_map = {q["doc_id"]: q["budget_type"] for q in zero_rec["quarantined"]}
        self.assertEqual(quarantined_map.get("AP-008"), "max_recoveries")
        self.assertEqual(zero_rec["metrics"]["total_recoveries_used"], 0)

    def test_baseline_single_pass_only_accepts_clean_documents(self) -> None:
        sample = invoice_ap_reconciliation.build_sample_invoices(count=12, seed=42)
        base = invoice_ap_reconciliation.run_baseline_single_pass(sample, jitter_seed=42)
        self.assertEqual(base["metrics"]["reconciled_count"], 5)
        self.assertEqual(base["metrics"]["quarantined_count"], 7)
        for rec in base["reconciled"]:
            self.assertEqual(rec["fault_profile"], "clean")

    def test_input_validation_generator_isolation_and_determinism(self) -> None:
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.build_sample_invoices(count=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.build_sample_invoices(count=0)
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.build_sample_invoices(seed=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch([])
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(x for x in [])
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch("not-a-list")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch({"doc_id": "1"})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(
                [{"doc_id": "   ", "raw_text": "invoice_id: INV-1000"}]
            )
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(
                [{"doc_id": "AP-1", "raw_text": "   "}]
            )
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(
                [
                    {"doc_id": "AP-1", "raw_text": "invoice_id: INV-1000"},
                    {"doc_id": "AP-1", "raw_text": "invoice_id: INV-1001"},
                ]
            )
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(
                [{"doc_id": "AP-1", "raw_text": "invoice_id: INV-1000", "fault_profile": "bogus"}]
            )
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(max_reflection_cycles=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(base_delay=float("nan"))
        with self.assertRaises(ValueError):
            invoice_ap_reconciliation.reconcile_invoice_batch(base_delay=float("inf"))

        sample = invoice_ap_reconciliation.build_sample_invoices(count=6, seed=17)
        snapshot = copy.deepcopy(sample)
        res_list = invoice_ap_reconciliation.reconcile_invoice_batch(sample, jitter_seed=17)
        res_gen = invoice_ap_reconciliation.reconcile_invoice_batch(
            (item for item in sample), jitter_seed=17
        )
        self.assertEqual(sample, snapshot)
        self.assertEqual(res_list, res_gen)

        res_list["reconciled"][0]["extracted"]["vendor_name"] = "CORRUPTED"
        res_repeat = invoice_ap_reconciliation.reconcile_invoice_batch(sample, jitter_seed=17)
        self.assertEqual(res_repeat, res_gen)


class TestIncidentTriagePipeline(unittest.TestCase):
    """End-to-end, static graph, dual-cycle, true interleaving, and boundary tests for Use Case 2."""

    def test_static_graph_and_end_to_end_triage_invariants(self) -> None:
        report = validate_workflow_graph(incident_triage_pipeline.IncidentTriageWorkflow)
        self.assertEqual(
            set(report.step_names),
            {"extract_incident", "validate_incident", "enrich_and_route", "audit_escalation_policy"},
        )
        self.assertEqual(report.error_handler_names, ("fallback_static_catalog",))
        self.assertEqual(report.start_consumers, ("extract_incident",))
        self.assertEqual(report.stop_producers, ("audit_escalation_policy",))
        self.assertEqual(len(report.edges), 8)

        alerts = incident_triage_pipeline.build_sample_incidents(count=12, seed=42)
        outcome = incident_triage_pipeline.triage_incident_batch(
            alerts,
            jitter_seed=42,
            concurrent=True,
            include_baseline=True,
        )
        m = outcome["metrics"]
        self.assertEqual(m["incidents_processed"], 12)
        self.assertEqual(m["dispatched_count"], 11)
        self.assertEqual(m["escalated_to_manual_count"], 1)
        self.assertAlmostEqual(m["workflow_dispatch_rate"], round(11 / 12, 4))
        self.assertAlmostEqual(m["baseline_dispatch_rate"], round(5 / 12, 4))
        self.assertAlmostEqual(m["dispatch_gain_pct"], 50.0)
        self.assertGreater(m["workflow_dispatch_rate"], m["baseline_dispatch_rate"])
        self.assertEqual(m["sla_compliance_rate"], 1.0)
        # 5 schema reflections: ALRT-002 (1), ALRT-008 (1), ALRT-010 sev1 custom validator (1), ALRT-012 (2)
        self.assertEqual(m["schema_reflections_used"], 5)
        self.assertEqual(m["policy_corrections_used"], 2)
        self.assertEqual(m["transient_lookup_retries"], 4)
        self.assertEqual(m["degraded_catalog_recoveries"], 1)
        # 4 retries across 2 catalog-fault alerts (base=0.15, mult=2.0 -> 0.15 + 0.30 = 0.45/alert = 0.90 base)
        # Flat multiplier=1.0 max with jitter=0.04 would be <= 4*(0.15+0.04) = 0.76s; exponential > 0.90s
        self.assertGreater(m["simulated_backoff_seconds"], 0.90)
        self.assertLessEqual(m["simulated_backoff_seconds"], 1.06)

        self.assertEqual([x["alert_id"] for x in outcome["manual_queue"]], ["ALRT-012"])
        self.assertEqual(outcome["manual_queue"][0]["budget_type"], "max_reflection_cycles")

        by_alert = {t["alert_id"]: t for t in outcome["dispatched"]}
        # ALRT-005 exercised @catch_error degraded catalog fallback
        self.assertTrue(by_alert["ALRT-005"]["degraded_lookup"])
        self.assertEqual(by_alert["ALRT-005"]["owner_team"], "sre-oncall-fallback")
        # ALRT-010 exercised _validate_incident_severity_consistency custom validator & was repaired
        self.assertEqual(by_alert["ALRT-010"]["severity"], "sev1")
        self.assertTrue(by_alert["ALRT-010"]["customer_impact"])
        self.assertGreaterEqual(by_alert["ALRT-010"]["error_rate_pct"], 5.0)

        for ticket in outcome["dispatched"]:
            sev = ticket["severity"]
            self.assertLessEqual(
                ticket["sla_minutes"],
                incident_triage_pipeline.SLA_LIMITS_MINUTES[sev],
            )
            if sev == "sev1":
                self.assertTrue(ticket["page_oncall"])
                self.assertEqual(ticket["escalation_channel"], "#sev1-war-room")
                self.assertTrue(ticket["customer_impact"] or ticket["error_rate_pct"] >= 5.0)
            if sev == "sev2" and ticket["customer_impact"]:
                self.assertTrue(ticket["page_oncall"])
                self.assertIn(
                    ticket["escalation_channel"],
                    ("#sev1-war-room", "#oncall-escalations"),
                )

    def test_concurrent_interleaves_coroutines_and_isolates_workflow_context(self) -> None:
        alerts = incident_triage_pipeline.build_sample_incidents(count=12, seed=42)
        conc = incident_triage_pipeline.triage_incident_batch(
            alerts, jitter_seed=42, concurrent=True, include_baseline=False
        )
        seq = incident_triage_pipeline.triage_incident_batch(
            alerts, jitter_seed=42, concurrent=False, include_baseline=False
        )
        self.assertEqual(conc, seq)

        # Explicitly prove coroutine step interleaving occurs under asyncio.gather
        wf = incident_triage_pipeline.IncidentTriageWorkflow(yield_on_io=True)
        step_alert_order: list[str] = []
        orig_exec = wf._execute_step_with_policy

        async def _tracking_exec(*args: Any, **kwargs: Any) -> Any:
            ev = kwargs.get("event")
            aid = getattr(ev, "alert_id", None) or (ev.get("alert_id") if hasattr(ev, "get") else None)
            if aid:
                step_alert_order.append(str(aid))
            return await orig_exec(*args, **kwargs)

        wf._execute_step_with_policy = _tracking_exec  # type: ignore[method-assign]

        async def _gather_subset() -> list[Any]:
            subset = alerts[:6]
            return list(
                await asyncio.gather(
                    *(
                        wf.run(
                            alert_id=a["alert_id"],
                            raw_text=a["raw_text"],
                            fault_mode=a["fault_mode"],
                        )
                        for a in subset
                    )
                )
            )

        results = asyncio.run(_gather_subset())
        # Verify returned alert_ids match each input alert in order (fails immediately if WorkflowContext leaks!)
        self.assertEqual([r.result["alert_id"] for r in results], [a["alert_id"] for a in alerts[:6]])
        # Verify an alert resumes after another alert ran between its steps (true interleaving)
        seen_prev: set[str] = set()
        switches_back = 0
        prev_aid: str | None = None
        for aid in step_alert_order:
            if aid != prev_aid and aid in seen_prev:
                switches_back += 1
            seen_prev.add(aid)
            prev_aid = aid
        self.assertGreater(switches_back, 0, "Expected true coroutine interleaving under asyncio.gather")

    def test_budgets_high_limits_and_pluggable_catalog_lookup(self) -> None:
        alerts = incident_triage_pipeline.build_sample_incidents(count=12, seed=42)
        no_rec = incident_triage_pipeline.triage_incident_batch(
            alerts, max_recoveries=0, jitter_seed=42, include_baseline=False
        )
        manual_map = {m["alert_id"]: m["budget_type"] for m in no_rec["manual_queue"]}
        self.assertEqual(manual_map.get("ALRT-005"), "max_recoveries")
        self.assertEqual(no_rec["metrics"]["degraded_catalog_recoveries"], 0)

        no_pol = incident_triage_pipeline.triage_incident_batch(
            alerts, max_policy_reflections=0, jitter_seed=42, include_baseline=False
        )
        self.assertEqual(no_pol["metrics"]["policy_corrections_used"], 0)
        self.assertEqual(no_pol["metrics"]["escalated_to_manual_count"], 3)

        # High max_schema_reflections=18 must trip max_reflection_cycles, never hardcoded max_steps
        unrec = [a for a in alerts if a["fault_mode"] == "unrecoverable_schema"]
        high_budget = incident_triage_pipeline.triage_incident_batch(
            unrec, max_schema_reflections=18, include_baseline=False
        )
        self.assertEqual(high_budget["manual_queue"][0]["budget_type"], "max_reflection_cycles")
        self.assertEqual(high_budget["manual_queue"][0]["limit"], 18)

        # Pluggable catalog_lookup_fn overrides ownership metadata cleanly
        custom_out = incident_triage_pipeline.triage_incident_batch(
            [alerts[0]],
            include_baseline=False,
            catalog_lookup_fn=lambda svc, _inc, _ctx: {
                "owner_team": f"custom-{svc}",
                "default_channel": "#custom-sre",
            },
        )
        self.assertTrue(custom_out["dispatched"][0]["owner_team"].startswith("custom-"))

    def test_input_validation_generator_and_defensive_copying(self) -> None:
        with self.assertRaises(ValueError):
            incident_triage_pipeline.build_sample_incidents(count=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch([])
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch(a for a in [])
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch("bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch(
                [{"alert_id": "A1", "raw_text": "incident_id: INC-1000", "fault_mode": "unknown"}]
            )
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch(
                [
                    {"alert_id": "A1", "raw_text": "incident_id: INC-1000"},
                    {"alert_id": "A1", "raw_text": "incident_id: INC-1001"},
                ]
            )
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch(base_delay=float("nan"))
        with self.assertRaises(ValueError):
            incident_triage_pipeline.triage_incident_batch(catalog_retry_attempts=True)  # type: ignore[arg-type]

        alerts = incident_triage_pipeline.build_sample_incidents(count=6, seed=19)
        orig = copy.deepcopy(alerts)
        r_list = incident_triage_pipeline.triage_incident_batch(alerts, jitter_seed=19)
        r_gen = incident_triage_pipeline.triage_incident_batch((a for a in alerts), jitter_seed=19)
        self.assertEqual(alerts, orig)
        self.assertEqual(r_list, r_gen)
        r_list["dispatched"][0]["affected_regions"].append("corrupted-region")
        r_again = incident_triage_pipeline.triage_incident_batch(alerts, jitter_seed=19)
        self.assertEqual(r_again, r_gen)


class TestWorkflowResiliencePlanner(unittest.TestCase):
    """End-to-end, topology gate, fast-fail permanent errors, SLA Pareto, and boundary tests."""

    def test_topology_gate_permanent_fast_fail_and_sla_pareto_selection(self) -> None:
        workload = workflow_resilience_planner.build_fault_workload(count=20, seed=42)
        outcome = workflow_resilience_planner.plan_resilience_policy(workload, seed=42)

        topo = outcome["topology_gate"]
        self.assertEqual(topo["valid_blueprints"], 2)
        self.assertEqual(topo["rejected_blueprints"], 3)
        by_bp = {r["blueprint"]: r for r in topo["reports"]}
        self.assertTrue(by_bp["incident_triage_workflow"]["valid"])
        self.assertTrue(by_bp["structured_reflection_workflow"]["valid"])
        for bad_bp in (
            "bad_recovery_filter_blueprint",
            "unhandled_escalation_blueprint",
            "sink_retry_cycle_blueprint",
        ):
            self.assertFalse(by_bp[bad_bp]["valid"])
            self.assertTrue(by_bp[bad_bp]["error"])

        m = outcome["metrics"]
        self.assertTrue(m["sla_satisfied"])
        self.assertEqual(m["recommended_policy"], "balanced_hybrid")
        self.assertEqual(m["baseline_success_rate"], 0.4)
        self.assertEqual(m["recommended_success_rate"], 0.9)
        self.assertAlmostEqual(m["success_rate_gain_pct"], 50.0)
        self.assertEqual(m["permanent_errors_fast_failed"], 2)
        self.assertTrue(m["permanent_fast_fail_verified"])
        self.assertTrue(m["permanent_zero_backoff_verified"])
        self.assertEqual(m["recommended_recoveries_used"], 1)
        self.assertAlmostEqual(m["recommended_mean_calls"], 1.9, places=3)

        evals = {ev["policy"]: ev for ev in outcome["policy_evaluations"]}
        self.assertEqual(evals["single_pass_baseline"]["success_rate"], 0.4)
        self.assertFalse(evals["single_pass_baseline"]["meets_sla"])
        self.assertEqual(evals["retry_only"]["success_rate"], 0.5)
        self.assertFalse(evals["retry_only"]["meets_sla"])
        self.assertEqual(evals["reflection_only"]["success_rate"], 0.6)
        self.assertEqual(evals["reflection_only"]["total_reflection_cycles"], 5)
        self.assertFalse(evals["reflection_only"]["meets_sla"])

        # balanced_hybrid: exact reflection cycles (8, requiring custom validator), exact 1 recovery (JOB-015 only)
        bh = evals["balanced_hybrid"]
        self.assertEqual(bh["success_rate"], 0.9)
        self.assertEqual(bh["total_reflection_cycles"], 8)
        self.assertEqual(bh["total_recoveries_used"], 1)
        self.assertAlmostEqual(bh["mean_extractor_calls"], 1.9, places=3)
        self.assertLessEqual(bh["p95_backoff_s"], 2.0)
        self.assertTrue(bh["permanent_fast_fail_verified"])
        self.assertTrue(bh["meets_sla"])

        # aggressive_recovery: 0 recoveries burned (permanent errors fast-failed!), but p95 > 2.0s violates SLA
        ag = evals["aggressive_recovery"]
        self.assertEqual(ag["total_recoveries_used"], 0)
        self.assertAlmostEqual(ag["mean_extractor_calls"], 1.9, places=3)
        self.assertGreater(ag["p95_backoff_s"], 2.0)
        self.assertTrue(ag["permanent_fast_fail_verified"])
        self.assertFalse(ag["meets_sla"])

        # Isolated permanent-only regression check even with huge max_recoveries=10
        perm_only = [j for j in workload if j["permanent_error"]]
        high_rec_prof = workflow_resilience_planner.PolicyProfile(
            name="high_rec_probe",
            max_attempts=5,
            max_reflection_cycles=3,
            max_recoveries=10,
            base_delay=0.5,
            multiplier=2.0,
            max_delay=5.0,
            jitter=0.0,
        )
        perm_eval = workflow_resilience_planner.evaluate_single_policy(
            perm_only, high_rec_prof, seed=42
        )
        self.assertEqual(perm_eval["permanent_failures_count"], 2)
        self.assertEqual(perm_eval["mean_extractor_calls"], 1.0)
        self.assertEqual(perm_eval["total_recoveries_used"], 0)
        self.assertEqual(perm_eval["p95_backoff_s"], 0.0)
        self.assertTrue(perm_eval["permanent_fast_fail_verified"])

        # Deterministic repeatability
        repeat = workflow_resilience_planner.plan_resilience_policy(workload, seed=42)
        self.assertEqual(outcome, repeat)

    def test_custom_blueprints_multi_reflection_faults_and_unsatisfiable_sla(self) -> None:
        # Caller-supplied Workflow classes can be gated directly
        class CustomGoodWorkflow(Workflow):
            @step
            async def start(self, ev: StartEvent) -> StopEvent:
                return StopEvent(result=ev.data)

        class CustomDeadEvent(Event):
            pass

        class CustomBadWorkflow(Workflow, validate=False):
            @step
            async def start(self, ev: StartEvent) -> StopEvent | CustomDeadEvent:
                return StopEvent(result=ev.data) if ev.data else CustomDeadEvent()

        gate = workflow_resilience_planner.evaluate_workflow_blueprints(
            {"good_wf": CustomGoodWorkflow, "bad_wf": CustomBadWorkflow}
        )
        self.assertEqual(gate["valid_blueprints"], 1)
        self.assertEqual(gate["rejected_blueprints"], 1)
        with self.assertRaises(ValueError):
            workflow_resilience_planner.evaluate_workflow_blueprints({})
        with self.assertRaises(ValueError):
            workflow_resilience_planner.evaluate_workflow_blueprints({"not_wf": object()})  # type: ignore[dict-item]

        # reflection_faults=4 must actually require 4 reflection cycles (fail at 2, pass at 4)
        base_job = dict(
            workflow_resilience_planner.build_fault_workload(count=1, seed=42)[0],
            transient_errors=0,
            reflection_faults=4,
            permanent_error=False,
        )
        p2 = workflow_resilience_planner.PolicyProfile("refl2", 1, 2, 0, 0.0, 1.0, 0.0, 0.0)
        p4 = workflow_resilience_planner.PolicyProfile("refl4", 1, 4, 0, 0.0, 1.0, 0.0, 0.0)
        e2 = workflow_resilience_planner.evaluate_single_policy([base_job], p2, seed=42)
        e4 = workflow_resilience_planner.evaluate_single_policy([base_job], p4, seed=42)
        self.assertEqual(e2["succeeded_count"], 0)
        self.assertEqual(e2["budget_exceeded_count"], 1)
        self.assertEqual(e4["succeeded_count"], 1)
        self.assertEqual(e4["total_reflection_cycles"], 4)

        # Unsatisfiable SLA returns recommended_policy=None honestly
        workload = workflow_resilience_planner.build_fault_workload(count=20, seed=42)
        strict = workflow_resilience_planner.plan_resilience_policy(
            workload,
            min_success_rate=0.99,
            seed=42,
        )
        self.assertFalse(strict["metrics"]["sla_satisfied"])
        self.assertIsNone(strict["metrics"]["recommended_policy"])
        self.assertEqual(strict["metrics"]["best_available_policy"], "balanced_hybrid")

    def test_input_validation_generator_and_profile_whitespace_dedup(self) -> None:
        with self.assertRaises(ValueError):
            workflow_resilience_planner.PolicyProfile(
                name="   ",
                max_attempts=1,
                max_reflection_cycles=0,
                max_recoveries=0,
                base_delay=0.0,
                multiplier=1.0,
                max_delay=0.0,
                jitter=0.0,
            )
        with self.assertRaises(ValueError):
            workflow_resilience_planner.PolicyProfile(
                name="bad_mode",
                max_attempts=2,
                max_reflection_cycles=1,
                max_recoveries=0,
                base_delay=0.1,
                multiplier=2.0,
                max_delay=1.0,
                jitter=0.0,
                jitter_mode="exponential",
            )
        # Whitespace-padded duplicate PolicyProfile names must be rejected
        p_a = workflow_resilience_planner.PolicyProfile("alpha", 1, 0, 0, 0.0, 1.0, 0.0, 0.0)
        p_b = workflow_resilience_planner.PolicyProfile(" alpha ", 2, 1, 0, 0.1, 2.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            workflow_resilience_planner.plan_resilience_policy(
                workflow_resilience_planner.build_fault_workload(count=2, seed=1),
                profiles=[p_a, p_b],
                seed=1,
            )
        with self.assertRaises(ValueError):
            workflow_resilience_planner.plan_resilience_policy([])
        with self.assertRaises(ValueError):
            workflow_resilience_planner.plan_resilience_policy(min_success_rate=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            workflow_resilience_planner.plan_resilience_policy(max_p95_backoff_s=float("nan"))
        with self.assertRaises(ValueError):
            workflow_resilience_planner.plan_resilience_policy(
                [{"job_id": "J1", "raw_text": "record_id: CMP-1000", "transient_errors": True}]
            )
        with self.assertRaises(ValueError):
            workflow_resilience_planner.plan_resilience_policy(
                [
                    {"job_id": "J1", "raw_text": "record_id: CMP-1000"},
                    {"job_id": "J1", "raw_text": "record_id: CMP-1001"},
                ]
            )

        jobs = workflow_resilience_planner.build_fault_workload(count=10, seed=11)
        profs = workflow_resilience_planner.default_policy_profiles()
        r_list = workflow_resilience_planner.plan_resilience_policy(jobs, profiles=profs, seed=11)
        r_gen = workflow_resilience_planner.plan_resilience_policy(
            (j for j in jobs),
            profiles=(p for p in profs),
            seed=11,
        )
        self.assertEqual(r_list, r_gen)


class TestUseCasesCLIAndBenchmarks(unittest.TestCase):
    """CLI, PYTHONHASHSEED determinism, tracemalloc preservation, and benchmark tests."""

    def test_use_cases_cli_json_text_and_filter(self) -> None:
        proc_json = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc_json.returncode, 0, proc_json.stderr)
        payload = json.loads(proc_json.stdout)
        self.assertIn("use_cases", payload)
        slugs = [entry["slug"] for entry in payload["use_cases"]]
        self.assertEqual(slugs, [mod.SLUG for mod in USE_CASE_MODULES])
        for entry in payload["use_cases"]:
            self.assertTrue(entry["title"])
            self.assertTrue(entry["summary"])
            self.assertIsInstance(entry["metrics"], dict)
            self.assertIsInstance(entry["result"], dict)

        proc_txt = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        proc_txt.stdout.encode("cp437")

        single = run_all_use_cases(seed=42, only="incident_triage_pipeline")
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["slug"], "incident_triage_pipeline")
        with self.assertRaises(ValueError):
            run_all_use_cases(seed=42, only="does_not_exist")
        with self.assertRaises(ValueError):
            run_all_use_cases(seed=True)  # type: ignore[arg-type]

    def test_pythonhashseed_invariance_across_use_cases_and_benchmarks(self) -> None:
        uc_outputs: list[dict[str, Any]] = []
        bench_qualities: list[dict[str, Any]] = []
        for hseed in ("1", "42"):
            env = _offline_env({"PYTHONHASHSEED": hseed})
            p_uc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            uc_outputs.append(json.loads(p_uc.stdout))

            p_bn = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.bench_use_cases",
                    "--json",
                    "--runs",
                    "2",
                    "--seed",
                    "42",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            parsed_bn = json.loads(p_bn.stdout)
            bench_qualities.append(
                {row["slug"]: row["quality_metrics"] for row in parsed_bn["benchmarks"]}
            )

        self.assertEqual(uc_outputs[0], uc_outputs[1])
        self.assertEqual(bench_qualities[0], bench_qualities[1])

    def test_benchmark_harness_cli_schema_timings_text_mode_and_tracemalloc(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "7",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["seed"], 7)

        rows = data["benchmarks"]
        self.assertEqual([r["slug"] for r in rows], [mod.SLUG for mod in USE_CASE_MODULES])
        for row in rows:
            self.assertEqual(row["runs"], 3)
            for key in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                val = row[key]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val) and val > 0.0, f"{row['slug']}.{key}={val}")
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])
            base = row["baseline"]
            self.assertTrue(base["mean_ms"] > 0.0 and base["p95_ms"] >= base["p50_ms"])
            self.assertEqual(len(row["scaling"]), 3)
            self.assertIsInstance(row["quality_metrics"], dict)

        # Full-period scaling preserves identical reconciled/dispatch rates across all 3 scales
        by_row = {r["slug"]: r for r in rows}
        self.assertEqual(
            [s["reconciled_rate"] for s in by_row["invoice_ap_reconciliation"]["scaling"]],
            [0.9167, 0.9167, 0.9167],
        )
        self.assertEqual(
            [s["workflow_dispatch_rate"] for s in by_row["incident_triage_pipeline"]["scaling"]],
            [0.9167, 0.9167, 0.9167],
        )
        # UC3 reports dynamic steady-state single-policy comparison with peak memory
        uc3_base = by_row["workflow_resilience_planner"]["baseline"]
        self.assertEqual(uc3_base["recommended_single_policy"], "balanced_hybrid")
        self.assertGreater(uc3_base["recommended_single_policy_peak_memory_kb"], 0.0)
        self.assertEqual(
            by_row["workflow_resilience_planner"]["quality_metrics"]["recommended_recoveries_used"],
            1,
        )
        self.assertTrue(
            by_row["workflow_resilience_planner"]["quality_metrics"]["permanent_fast_fail_verified"]
        )

        # Human-readable stdout mode must exit 0 and be cp437-safe
        proc_txt = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--runs",
                "1",
                "--seed",
                "7",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
        proc_txt.stdout.encode("cp437")
        self.assertIn("steady-state (balanced_hybrid)", proc_txt.stdout)

        # _measure_peak_memory_kb must restore caller's active tracemalloc session
        was_active = tracemalloc.is_tracing()
        if not was_active:
            tracemalloc.start()
        try:
            kb = bench_use_cases._measure_peak_memory_kb(lambda: [0] * 100)
            self.assertGreaterEqual(kb, 0.0)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            if not was_active and tracemalloc.is_tracing():
                tracemalloc.stop()

        # Verify invalid --runs fails cleanly
        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)

        with self.assertRaises(ValueError):
            bench_use_cases.run_benchmarks(runs=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bench_use_cases.run_benchmarks(seed=False)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
