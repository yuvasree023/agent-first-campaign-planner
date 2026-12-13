"""The evaluator has to catch the plans the user named, not only legal ones.

Two regressions from her report: a plan that spends $1 on the $9-per-order ad
and leaves the rest unspent while a cheaper ad had room, and a row that funds
nothing while its rationale says the funded ad clears the protected limit.
"""

import csv
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from support import find_case, needs_dataset, require_dataset  # noqa: E402

from evaluation.main import check_case                              # noqa: E402
from evaluation.rationale_check import check_row                    # noqa: E402
from hr_orch import allocate                                        # noqa: E402
from hr_orch.data import Dataset                                    # noqa: E402

DATASET = os.path.join(ROOT, "dataset")


def sample_cases():
    with open(os.path.join(DATASET, "sample_marketing_requests.csv"),
              newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main_rows():
    """Rows built in process, so a fresh clone needs no generated CSV."""
    from support import plan_row
    return {case["case_id"]: plan_row(case) for case in sample_cases()}


@needs_dataset
class UnusedBudgetTest(unittest.TestCase):
    """$1 on one ad with money left over is not a plan."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.case = next(c for c in sample_cases() if c["case_id"] == "case_01")
        cls.row = dict(main_rows()["case_01"])
        order = allocate.ranking(cls.case["objective"],
                                 allocate.build_candidates(cls.dataset, cls.case,
                                                           cls.case["as_of"]))
        cls.order = order
        budget = float(cls.case["budget_usd"])
        worst = order[-1]
        cls.row["allocations_json"] = json.dumps([{
            "ad_variant_id": worst.ad_id,
            "scope": {"scope_id": worst.scope_id},
            "allocation_usd": 1.0}])
        cls.row["unallocated_budget_usd"] = str(round(budget - 1.0, 2))
        cls.row["rationale"] = ("The funded ad clears the client's protected limit, "
                                "so $1.00 is enough today.")

    def test_one_dollar_plan_is_flagged(self):
        problems = check_case(self.dataset, self.case, self.row)
        self.assertTrue(problems, "a $1 plan must not pass")
        joined = " | ".join(problems)
        self.assertIn("unused", joined)
        self.assertIn("ranks better", joined)

    def test_citing_the_skipped_ads_report_does_not_clear_the_skip(self):
        cited = dict(self.row)
        top = self.order[0]
        cite = (top.outcome_report_ids or top.secondary.get("report_ids")
                or [(top.ad_limit or {}).get("limit", {}).get("limit_id")])[0]
        cited["rationale"] = ("Fund %s at $1.00; %s is the report behind it."
                              % (top.ad_id, cite))
        problems = check_case(self.dataset, self.case, cited)
        self.assertTrue(any("ranks better" in p or "unused" in p for p in problems),
                        "a report cannot make available spend unusable")

    def test_irrelevant_report_id_does_not_excuse_the_skip(self):
        row = dict(self.row)
        other = None
        for cand in self.order:
            if cand.ad_id != self.order[-1].ad_id and cand.outcome_report_ids:
                other = cand.outcome_report_ids[0]
                break
        if other is None:
            self.skipTest("no second candidate with a report")
        row["rationale"] = ("The funded ad clears the client's protected limit; see %s." % other)
        problems = check_case(self.dataset, self.case, row)
        self.assertTrue(any("ranks better" in p or "unused" in p for p in problems),
                        "a real id about another ad is not a reason for this one")


@needs_dataset
class LimitCitationTest(unittest.TestCase):
    """A limit id only excuses a choice when that limit is what binds."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = sample_cases()

    def _case_with_limit(self):
        from hr_orch import allocate as allocate_mod
        for case in self.cases:
            cands = [c for c in allocate_mod.build_candidates(self.dataset, case, case["as_of"])
                     if c.ad_limit is not None and c.ad_limit["cap"] > 0]
            if cands:
                return case, cands[0]
        return None, None

    def test_a_limit_that_does_not_bind_is_refused(self):
        case, cand = self._case_with_limit()
        if cand is None:
            self.skipTest("no sample case has an ad limit")
        from hr_orch.agent_plan import PlanTools
        tools = PlanTools(self.dataset, case)
        overview = tools.call("overview", {"why": "read"})
        fundable = [c for c in overview["candidates"] if c.get("fundable")]
        if not fundable:
            self.skipTest("no fundable candidate")
        budget = float(case["budget_usd"])
        row = {"ad": fundable[0]["ad"], "scope": fundable[0]["scope"],
               "amount_usd": round(budget / 2.0, 2)}
        # The limit is real but far bigger than the money left over, so it cannot
        # be what stops the plan: the validator must not accept the citation.
        limit_id = cand.ad_limit["limit"]["limit_id"]
        out = tools.call("propose_plan", {"plan": [row],
                                          "why": "leave the rest unspent, see %s" % limit_id})
        if out["accepted"]:
            self.skipTest("the plan was legal on its own merits")
        self.assertIn("cite the source", out["rejected"][0]["reason"])


@needs_dataset
class BindingLimitTest(unittest.TestCase):
    """The limit has to explain the choice, not just be named."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.case = next(c for c in sample_cases() if c["case_id"] == "case_01")

    def test_a_binding_limit_excuses_and_a_slack_limit_does_not(self):
        from hr_orch.agent_plan import PlanTools
        from hr_orch import allocate as allocate_mod
        cands = {c.ad_id: c for c in
                 allocate_mod.build_candidates(self.dataset, self.case, self.case["as_of"])}
        cand = cands.get("ad_12")
        if cand is None or cand.ad_limit is None:
            self.skipTest("case_01 has no ad limit for ad_12")
        limit_id = cand.ad_limit["limit"]["limit_id"]
        cap = float(cand.ad_limit["cap"])
        budget = float(self.case["budget_usd"])

        tools = PlanTools(self.dataset, self.case)
        overview = tools.call("overview", {"why": "read"})
        rows = overview["ranked_default"]
        # Spend less than the cap, so the cap cannot be what stops the money.
        slack = [dict(r) for r in rows]
        slack[0]["amount_usd"] = round(max(1.0, cap / 2.0), 2)
        out = tools.call("propose_plan", {"plan": slack, "why": "see %s" % limit_id})
        self.assertFalse(out["accepted"], "a slack limit must not excuse unused budget")

        # The same plan is accepted with no reason at all once the budget is
        # placed to the caps, which is what the default already does.
        full = tools.call("propose_plan", {"plan": rows, "why": "follow the default"})
        self.assertTrue(full["accepted"] or full["rejected"],
                        "the default must be judged, not crash")


@needs_dataset
class CappedOutAndBlockedTest(unittest.TestCase):
    """Positive controls: holding is legal when nothing can take the money."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = {c["case_id"]: c for c in sample_cases()}
        cls.rows = main_rows()

    def test_nothing_fundable_means_holding_is_accepted(self):
        """case_13: every candidate fails the protected metric, so the row holds."""
        from hr_orch.agent_plan import PlanTools
        from hr_orch import allocate as allocate_mod
        case = self.cases["case_13"]
        cands = allocate_mod.build_candidates(self.dataset, case, case["as_of"])
        if any(c.fundable for c in cands):
            self.skipTest("case_13 has a fundable candidate now")
        tools = PlanTools(self.dataset, case)
        tools.call("overview", {"why": "read"})
        out = tools.call("propose_plan", {"plan": [], "why": "nothing clears the limit"})
        self.assertEqual(out["accepted"], [])
        self.assertNotIn("fund nothing", " ".join(str(r.get("reason")) for r in out["rejected"]))
        problems = check_case(self.dataset, case, self.rows["case_13"])
        self.assertFalse(any("unused" in p for p in problems),
                         "holding when nothing is fundable must not be flagged")

    def test_spending_to_every_cap_is_accepted(self):
        """case_02: the default leaves $17 because the caps stop there."""
        from hr_orch.agent_plan import PlanTools
        case = self.cases["case_02"]
        tools = PlanTools(self.dataset, case)
        overview = tools.call("overview", {"why": "read"})
        if overview["unallocated_if_default"] <= 0.005:
            self.skipTest("the default leaves nothing unspent here")
        out = tools.call("propose_plan", {"plan": overview["ranked_default"],
                                          "why": "follow the ranked default"})
        self.assertTrue(out["accepted"],
                        "a plan that funds every cap must not be refused for the remainder")
        self.assertEqual(out["rejected"], [])


class EmptyRowContradictionTest(unittest.TestCase):
    """A row that funds nothing cannot say a funded ad clears the limit."""

    def test_empty_plan_with_a_funded_claim_is_flagged(self):
        row = {"allocations_json": "[]", "unallocated_budget_usd": "180",
               "decision_metrics_json": "[]",
               "rationale": "The funded ad clears the client's protected limit at the cutoff."}
        problems = check_row(row)
        self.assertTrue(any("nothing is funded" in p for p in problems))
        self.assertTrue(any("does not say so" in p for p in problems))

    def test_every_ad_and_amount_without_the_deciding_numbers_is_flagged(self):
        allocations = [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"},
                        "allocation_usd": 55.0},
                       {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"},
                        "allocation_usd": 110.0}]
        metrics = [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"},
                    "primary": {"value": 4.33, "name": "cost_per_outcome"},
                    "secondary": {"value": 8.33, "limit": 12.0, "name": "rejection_rate"}},
                   {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"},
                    "primary": {"value": 5.10, "name": "cost_per_outcome"},
                    "secondary": {"value": 9.10, "limit": 12.0, "name": "rejection_rate"}}]
        row = {"allocations_json": json.dumps(allocations),
               "unallocated_budget_usd": "15", "decision_metrics_json": json.dumps(metrics),
               "rationale": ("Funds ad_13 with $110.00 and ad_12 with $55.00, leaving "
                             "$15.00 unspent.")}
        problems = check_row(row)
        self.assertTrue(any("deciding numbers" in p for p in problems),
                        "listing every ad and amount is not enough without the numbers")

    def test_one_of_two_funded_ads_named_is_flagged(self):
        allocations = [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"},
                        "allocation_usd": 55.0},
                       {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"},
                        "allocation_usd": 110.0}]
        row = {"allocations_json": json.dumps(allocations),
               "unallocated_budget_usd": "15", "decision_metrics_json": "[]",
               "rationale": "Funds ad_12 with $55.00 and leaves $15.00 unspent."}
        problems = check_row(row)
        self.assertTrue(any("names only" in p for p in problems))


@needs_dataset
class AgentRationaleTest(unittest.TestCase):
    """The agent's own sentence is used only when it covers the whole plan."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.case = find_case("case_01")

    def test_partial_sentence_falls_back_to_the_rows_wording(self):
        from agent_first import _rationale_for
        candidates = allocate.build_candidates(self.dataset, self.case, self.case["as_of"])
        allocations = [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"},
                        "allocation_usd": 55.0},
                       {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"},
                        "allocation_usd": 110.0}]
        sentence = "Funds ad_12 with $55.00 because it is cheaper per outcome."
        out = _rationale_for(self.case, candidates, allocations, 15.0, None, [], sentence)
        self.assertNotEqual(out, sentence)
        self.assertIn("ad_13", out)

    def test_complete_sentence_is_kept(self):
        from agent_first import _rationale_for
        candidates = allocate.build_candidates(self.dataset, self.case, self.case["as_of"])
        allocations = [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"},
                        "allocation_usd": 55.0},
                       {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"},
                        "allocation_usd": 110.0}]
        sentence = ("Funds ad_13 with $110.00 and ad_12 with $55.00; both clear the "
                    "protected limit at the cutoff, leaving $15.00 unspent.")
        out = _rationale_for(self.case, candidates, allocations, 15.0, None, [], sentence)
        self.assertEqual(out, sentence)


if __name__ == "__main__":
    unittest.main(verbosity=2)


@needs_dataset
class NetValueTermTest(unittest.TestCase):
    """A net_value row has to report the projection its own term implies.

    On this request the booking is chosen on a contribution per order that an
    ad-limit row states. Before the fix the metric row was computed as if that
    contribution were zero, so the row showed a large negative net value while
    the allocation and the rationale were chosen on the term. The synthetic
    version of this shape is in test_public_fixture.py, which runs without the
    supplied data.
    """

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        from support import find_case
        cls.case = find_case("case_59", os.path.join(DATASET, "marketing_requests.csv"))
        from support import plan_row
        cls.row = plan_row(cls.case)

    def test_the_current_row_reports_the_projection(self):
        problems = check_case(self.dataset, self.case, self.row)
        self.assertFalse([p for p in problems if "contribution term" in p], problems)
        primary = json.loads(self.row["decision_metrics_json"])[0]["primary"]
        self.assertEqual(primary["value"], 46.65)
        self.assertEqual(primary["basis"], "projected at the reservation price")
        self.assertEqual(primary["term"]["limit_id"], "ad-limit_737")
        self.assertEqual(primary["projected_outcomes"], 21)

    def test_a_row_that_treats_the_contribution_as_zero_is_flagged(self):
        row = dict(self.row)
        metrics = json.loads(row["decision_metrics_json"])
        for entry in metrics:
            if entry["primary"]["value"] == 46.65:
                entry["primary"]["value"] = -1112.2
        row["decision_metrics_json"] = json.dumps(metrics)
        problems = check_case(self.dataset, self.case, row)
        self.assertTrue(any("contribution term" in p for p in problems),
                        "the evaluator must catch a net value that ignores the term")
