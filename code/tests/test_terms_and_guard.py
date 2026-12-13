"""Tests for the signed-contribution terms, the negative-net guard and the evaluator.

These cover the three defects an external review found in the delivered build:

* contribution terms stated in an ad limit's reason were ignored, so a booking
  was funded on a term its own metric row then treated as zero;
* net_value requests could fund a booking that shows a negative net value;
* the evaluator passed all 500 rows anyway.
"""

import csv
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from support import needs_dataset, require_dataset  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from hr_orch import allocate, terms                    # noqa: E402
from hr_orch.data import Dataset                       # noqa: E402
from evaluation.main import check_case                 # noqa: E402

DATASET = os.path.join(ROOT, "dataset")


def requests():
    with open(os.path.join(DATASET, "marketing_requests.csv"), newline="",
              encoding="utf-8") as fh:
        return {row["case_id"]: row for row in csv.DictReader(fh)}


@needs_dataset
class ContributionTermTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = requests()

    def test_term_is_read_from_the_limit_reason_with_its_source(self):
        case = self.cases["case_59"]
        candidates = allocate.build_candidates(self.dataset, case, case["as_of"])
        by_ad = {c.ad_id: c for c in candidates}
        term = terms.terms_for_candidate(by_ad["ad_101"])
        self.assertIsNotNone(term)
        self.assertEqual(term["contribution_per_order"], 9.20)
        self.assertEqual(term["limit_id"], "ad-limit_737")
        # The later revision is not effective at the cutoff and must be ignored.
        self.assertEqual(term["effective_on"], "2026-07-23")

    def test_reservation_case_funds_the_best_projected_booking(self):
        case = self.cases["case_59"]
        candidates = allocate.build_candidates(self.dataset, case, case["as_of"])
        allocations, unallocated = allocate.allocate(case, candidates)
        self.assertEqual(len(allocations), 1)
        self.assertEqual(allocations[0]["ad_variant_id"], "ad_101")
        self.assertEqual(allocations[0]["allocation_usd"], 135.0)
        self.assertEqual(unallocated, 0.0)

    def test_booking_is_left_unallocated_when_every_projection_is_negative(self):
        case = self.cases["case_470"]
        candidates = allocate.build_candidates(self.dataset, case, case["as_of"])
        allocations, unallocated = allocate.allocate(case, candidates)
        self.assertEqual(allocations, [])
        self.assertEqual(unallocated, float(case["budget_usd"]))


@needs_dataset
class NegativeNetGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = requests()

    def test_no_net_value_row_funds_an_apparent_loss(self):
        offenders = []
        for case in self.cases.values():
            if case["objective"] != "net_value":
                continue
            candidates = allocate.build_candidates(self.dataset, case, case["as_of"])
            allocations, _ = allocate.allocate(case, candidates)
            funded = {a["ad_variant_id"] for a in allocations}
            for cand in candidates:
                if cand.ad_id not in funded:
                    continue
                term = terms.terms_for_candidate(cand)
                if term is not None:
                    continue      # the request states its own economics
                if (cand.primary_value or 0) <= 0:
                    offenders.append((case["case_id"], cand.ad_id))
        self.assertEqual(offenders, [])


@needs_dataset
class EvaluatorCatchesItTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = requests()

    def _plan(self, case_id):
        path = os.path.join(DATASET, "sample_output.csv")
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["case_id"] == case_id:
                    return row
        return None

    def test_a_negative_net_allocation_is_reported(self):
        case = self.cases["case_470"]
        plan = self._plan(case["case_id"]) if False else None
        # Build a minimal plan that funds the booking the old build funded.
        plan = {
            "case_id": case["case_id"],
            "allocations_json": json.dumps([
                {"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_564"},
                 "allocation_usd": 135.0}]),
            "unallocated_budget_usd": "0",
            "decision_metrics_json": json.dumps([
                {"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_564"},
                 "primary": {"name": "net_value", "value": -1074.87, "status": "confirmed"},
                 "secondary": {"name": case["secondary_metric"], "value": 6.19,
                               "status": "confirmed", "meets_limit": True}}]),
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([{"source_id": "ad_101", "detail": "x"}]),
            "rationale": "test",
            "creative_recommendations_json": "[]",
        }
        problems = check_case(self.dataset, case, plan)
        joined = " | ".join(problems)
        self.assertIn("net value", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)


@needs_dataset
class CheckedExtractionTest(unittest.TestCase):
    """The model may read freely; only terms it states and code verifies are used."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        from hr_orch.agent_plan import PlanTools
        cls.dataset = Dataset(DATASET)
        cls.cases = requests()
        cls.PlanTools = PlanTools

    def test_a_contribution_claim_needs_the_row_that_states_it(self):
        tools = self.PlanTools(self.dataset, self.cases["case_59"])
        good = tools.call("propose_terms", {"terms_json": json.dumps([
            {"kind": "contribution", "ad": "ad_101", "contribution_per_order": 9.20,
             "source_id": "ad-limit_737"}])})
        self.assertEqual(good["count"], 1)
        self.assertEqual(good["rejected"], [])
        bad = tools.call("propose_terms", {"terms_json": json.dumps([
            {"kind": "contribution", "ad": "ad_101", "contribution_per_order": 11.45,
             "source_id": "ad-limit_738"}])})
        self.assertEqual(bad["count"], 0)
        self.assertTrue(bad["rejected"])

    def test_a_unit_value_claim_is_checked_against_the_request_text(self):
        tools = self.PlanTools(self.dataset, self.cases["case_36"])
        good = tools.call("propose_terms", {"terms_json": json.dumps([
            {"kind": "unit_value", "ad": "ad_09", "value": 22.0}])})
        self.assertEqual(good["count"], 1)
        bad = tools.call("propose_terms", {"terms_json": json.dumps([
            {"kind": "unit_value", "ad": "ad_09", "value": 23.0}])})
        self.assertEqual(bad["count"], 0)
        self.assertIn("states 22.00", bad["rejected"][0]["reason"])

    def test_a_measurement_claim_is_checked_against_the_report(self):
        tools = self.PlanTools(self.dataset, self.cases["case_43"])
        notes = tools.call("measurement_notes", {})["notes"]
        quoted = next((n for n in notes if n.get("measurement_definition")), None)
        if quoted is None:
            self.skipTest("no measurement note in this case")
        good = tools.call("propose_terms", {"terms_json": json.dumps([
            {"kind": "measurement", "source_id": quoted["report_id"],
             "quote": quoted["measurement_definition"][:25]}])})
        self.assertEqual(good["count"], 1)
        bad = tools.call("propose_terms", {"terms_json": json.dumps([
            {"kind": "measurement", "source_id": quoted["report_id"],
             "quote": "a note that is not in the report"}])})
        self.assertEqual(bad["count"], 0)
        self.assertIn("does not contain", bad["rejected"][0]["reason"])


@needs_dataset
class ReservationObjectiveGuardTest(unittest.TestCase):
    """The objective guard must reject the worse booking and accept the better one."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        from hr_orch.agent_plan import PlanTools
        cls.dataset = Dataset(DATASET)
        cls.case = requests()["case_59"]
        cls.PlanTools = PlanTools

    def _tools(self):
        tools = self.PlanTools(self.dataset, self.case)
        tools.call("overview", {"why": "read the request and the candidates"})
        return tools

    def test_worse_booking_is_rejected_with_the_reason(self):
        tools = self._tools()
        out = tools.call("propose_plan", {"plan": [
            {"ad": "ad_102", "scope": "scope_340", "amount_usd": 135}], "why": "test"})
        self.assertEqual(out["accepted"], [])
        self.assertTrue(out["rejected"], "the worse booking must be refused")
        self.assertIn("ad_101", out["rejected"][0]["reason"])
        self.assertIn("46.65", out["rejected"][0]["reason"])

    def test_better_booking_is_accepted(self):
        tools = self._tools()
        out = tools.call("propose_plan", {"plan": [
            {"ad": "ad_101", "scope": "scope_340", "amount_usd": 135}], "why": "test"})
        self.assertEqual(len(out["accepted"]), 1)
        self.assertEqual(out["accepted"][0]["ad"], "ad_101")
        self.assertEqual(out["rejected"], [])
