"""Fresh edge cases the worked samples do not cover.

Three shapes that break a planner if a rule is read carelessly, each built by
changing one table of the synthetic dataset and nothing else:

* two contribution terms for the same placement, where only the one effective at
  the cutoff may decide the number;
* a cap that a later row supersedes, where the later cap has to bind;
* a request whose every placement is ineligible, where the only honest plan is to
  fund nothing and say so.

Every figure here is invented for the test. No supplied data is used.
"""

import json
import os
import shutil
import tempfile
import unittest

import demo_dataset
import support                                                        # noqa: F401

import agent_main                                                     # noqa: E402
from evaluation.main import check_case                                # noqa: E402
from hr_orch import allocate                                          # noqa: E402
from hr_orch.data import Dataset                                      # noqa: E402


def build_variant(tmpdir, **tables):
    """The demo dataset with the named tables replaced."""
    rows = dict(demo_dataset.ROWS)
    rows.update(tables)
    return demo_dataset.build(tmpdir, rows)


class EdgeCaseTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="edge-case-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def dataset(self, **tables):
        return Dataset(build_variant(self.dir, **tables))

    # ------------------------------------------------ two terms, one placement
    def test_only_the_term_effective_at_the_cutoff_decides_the_number(self):
        """A later term of $30 does not apply: it is not effective until April."""
        limits = list(demo_dataset.LIMITS) + [{
            "limit_id": "ad-limit_p9", "scope_id": "scope_p1", "ad_id": "ad_901",
            "max_spend_usd": 60.0, "remaining_capacity": None,
            "effective_on": "2026-04-01", "reported_on": "2026-03-18",
            "reason": "Signed contribution is $30 per qualifying order from April."}]
        dataset = self.dataset(ad_limits=limits)
        case = dataset.case("case_pub_01")
        candidates = {(c.ad_id, c.scope_id): c
                      for c in allocate.build_candidates(dataset, case, case["as_of"])}
        funded = candidates[("ad_901", "scope_p1")]
        self.assertEqual(funded.term["contribution_per_order"], 12.0)
        self.assertEqual(funded.term["limit_id"], "ad-limit_p1")
        self.assertEqual(funded.primary_value, 200.0)

    # ---------------------------------------------------- a superseded cap
    def test_a_superseded_cap_is_the_one_that_binds(self):
        """The $25 row is newer and effective, so the plan cannot book more."""
        limits = list(demo_dataset.LIMITS) + [{
            "limit_id": "ad-limit_p10", "scope_id": "scope_p1", "ad_id": "ad_901",
            "max_spend_usd": 25.0, "remaining_capacity": None,
            "effective_on": "2026-03-15", "reported_on": "2026-03-16",
            "reason": "Cap cut to $25 per qualifying order basis, effective 2026-03-15."}]
        dataset = self.dataset(ad_limits=limits)
        case = dataset.case("case_pub_01")
        plan = agent_main.deterministic_plan(dataset, case)
        funded = {row["ad_variant_id"]: row["allocation_usd"]
                  for row in plan["allocations_json"]}
        self.assertEqual(funded["ad_901"], 25.0)
        self.assertLessEqual(sum(funded.values()), float(case["budget_usd"]))
        # Cutting a cap does not retract the term behind it: the contribution
        # still comes from the last row that stated one.
        cand = {(c.ad_id, c.scope_id): c
                for c in allocate.build_candidates(dataset, case, case["as_of"])}
        booked = cand[("ad_901", "scope_p1")]
        self.assertEqual(booked.ad_limit["cap"], 25.0)
        self.assertEqual(booked.ad_limit["limit"]["limit_id"], "ad-limit_p10")
        self.assertEqual(booked.term["contribution_per_order"], 12.0)
        self.assertEqual(booked.term["limit_id"], "ad-limit_p1")

    # ------------------------------------------------------ nothing to fund
    def test_a_request_with_no_eligible_placement_funds_nothing(self):
        scopes = [dict(s, eligible=0) for s in demo_dataset.SCOPES]
        dataset = self.dataset(case_scopes=scopes)
        case = dataset.case("case_pub_01")
        plan = agent_main.deterministic_plan(dataset, case)
        self.assertEqual(plan["allocations_json"], [])
        self.assertEqual(float(plan["unallocated_budget_usd"]), float(case["budget_usd"]))
        self.assertTrue(plan["rationale"].strip())
        row = {"case_id": plan["case_id"],
               "allocations_json": json.dumps(plan["allocations_json"]),
               "unallocated_budget_usd": plan["unallocated_budget_usd"],
               "decision_metrics_json": json.dumps(plan["decision_metrics_json"]),
               "creative_recommendations_json": json.dumps(plan["creative_recommendations_json"]),
               "comparisons_json": json.dumps(plan["comparisons_json"]),
               "evidence_refs_json": json.dumps(plan["evidence_refs_json"]),
               "rationale": plan["rationale"]}
        self.assertEqual(check_case(dataset, case, row), [])

    # ------------------------------------------- an ineligible scope is skipped
    def test_an_ineligible_placement_never_becomes_a_candidate(self):
        dataset = self.dataset()
        case = dataset.case("case_pub_01")
        keys = {(c.ad_id, c.scope_id)
                for c in allocate.build_candidates(dataset, case, case["as_of"])}
        self.assertNotIn(("ad_901", "scope_p3"), keys)


if __name__ == "__main__":
    unittest.main()
