"""Checks that run in a public clone, on the synthetic fixture dataset.

These are the tests a reader of the public repository can actually run: no
client data, no generated CSVs, nothing that has to be supplied. They cover the
rules that the supplied-data tests cover, on numbers small enough to check by
hand: the contribution term decides the projection, a negative projection is
never funded, a limit that is not yet effective at the cutoff is ignored, an
ineligible placement is not a candidate, the budget is never overspent, and the
evaluator flags a row that drops the term.
"""

import json
import shutil
import tempfile
import unittest

import support                                                       # noqa: F401,E402
import fixtures                                                      # noqa: E402
from evaluation.main import check_case                               # noqa: E402
from hr_orch import explain                                          # noqa: E402
from hr_orch.agent import AgentResult, validate_notes                # noqa: E402
from hr_orch.agent_plan import PlanLoop, PlanTools                   # noqa: E402
from hr_orch import allocate                                         # noqa: E402
from hr_orch.data import Dataset                                     # noqa: E402


class SyntheticFixtureTest(unittest.TestCase):
    """The plan for the fixture case, and the evaluator's reading of it."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="public-fixture-")
        fixtures.build(cls.dir)
        cls.dataset = Dataset(cls.dir)
        cls.case = cls.dataset.case("case_pub_01")
        cls.row, cls.plan = fixtures.plan_row(cls.dataset, cls.case)
        cls.metrics = json.loads(cls.row["decision_metrics_json"])
        cls.allocations = json.loads(cls.row["allocations_json"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def entry(self, ad_id, scope_id):
        for row in self.metrics:
            if row["ad_variant_id"] == ad_id and row["scope"]["scope_id"] == scope_id:
                return row
        raise AssertionError("no metrics row for %s/%s" % (ad_id, scope_id))

    # ---------------------------------------------------------- the term
    def test_net_value_is_the_projection_its_own_term_implies(self):
        """$12 per order, 10 outcomes on $40, a $100 block: 25 orders, $200."""
        entry = self.entry("ad_901", "scope_p1")
        self.assertEqual(entry["primary"]["term"]["contribution_per_order"], 12.0)
        self.assertEqual(entry["primary"]["projected_outcomes"], 25)
        self.assertEqual(entry["primary"]["value"], 200.0)
        self.assertEqual(entry["primary"]["basis"], "projected at the reservation price")

    def test_the_historical_figure_is_kept_beside_the_projection(self):
        """The observed spend already produced $80; it is not the decision number."""
        entry = self.entry("ad_901", "scope_p1")
        self.assertEqual(entry["historical"]["net_value"], 80.0)
        self.assertEqual(entry["historical"]["basis"], "observed spend and outcomes")

    def test_a_negative_projection_is_never_funded(self):
        """$8 per order on 5 outcomes over $50 projects -$20, so ad_902 stays out."""
        entry = self.entry("ad_902", "scope_p2")
        self.assertEqual(entry["primary"]["value"], -20.0)
        funded = {a["ad_variant_id"] for a in self.allocations}
        self.assertNotIn("ad_902", funded)

    # ------------------------------------------------- cutoff and eligibility
    def test_a_limit_that_is_not_effective_yet_does_not_raise_the_cap(self):
        """The $500 row takes effect after the cutoff; the $60 cap still binds."""
        entry = self.entry("ad_901", "scope_p1")
        self.assertEqual(entry["primary"]["term"]["limit_id"], "ad-limit_p1")
        self.assertEqual(self.allocations[0]["allocation_usd"], 60.0)

    def test_an_ineligible_placement_is_not_a_candidate(self):
        scopes = {row["scope"]["scope_id"] for row in self.metrics}
        self.assertEqual(scopes, {"scope_p1", "scope_p2"})
        self.assertNotIn("scope_p3", json.dumps(self.allocations))

    def test_the_budget_is_never_overspent(self):
        total = sum(a["allocation_usd"] for a in self.allocations)
        self.assertEqual(round(total + self.row["unallocated_budget_usd"], 2),
                         float(self.case["budget_usd"]))

    # ----------------------------------------------------------- evaluator
    def test_the_evaluator_flags_a_row_that_drops_the_term(self):
        """The stale net value is the historical $80; the term projects $200."""
        stale = json.loads(self.row["decision_metrics_json"])
        for entry in stale:
            if entry["ad_variant_id"] == "ad_901" and entry["scope"]["scope_id"] == "scope_p1":
                entry["primary"]["value"] = entry["historical"]["net_value"]
        doctored = dict(self.row)
        doctored["decision_metrics_json"] = json.dumps(stale)
        problems = check_case(self.dataset, self.case, doctored)
        self.assertTrue(any("contribution term" in p for p in problems),
                        "the evaluator did not flag the dropped term: %r" % (problems,))

    def test_the_evaluator_does_not_flag_the_fresh_row_for_its_terms(self):
        problems = check_case(self.dataset, self.case, self.row)
        self.assertFalse([p for p in problems if "contribution term" in p],
                         "the fresh row was flagged for its terms: %r" % (problems,))

    # ------------------------------------------------------------- candidates
    def test_the_candidate_carries_both_bases(self):
        candidates = allocate.build_candidates(self.dataset, self.case, self.case["as_of"])
        by_key = {(c.ad_id, c.scope_id): c for c in candidates}
        funded = by_key[("ad_901", "scope_p1")]
        self.assertEqual(funded.primary_value, 200.0)
        self.assertEqual(funded.historical_net, 80.0)
        self.assertEqual(funded.projected_outcomes, 25)


class BaselineFirstTest(unittest.TestCase):
    """The rules' plan is the starting point: keep it, or make one cited change."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="public-fixture-")
        fixtures.build(cls.dir)
        cls.dataset = Dataset(cls.dir)
        cls.case = cls.dataset.case("case_pub_01")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def tools(self):
        tools = PlanTools(self.dataset, self.case)
        tools.call("overview", {"why": "start from the rules' plan"})
        return tools

    def propose(self, tools, plan, why):
        return tools._tool_propose_plan(plan=plan, why=why)

    def test_the_rules_plan_is_accepted_as_it_stands(self):
        tools = self.tools()
        reference = tools._reference()
        self.assertEqual(len(reference["allocations"]), 2)
        out = self.propose(tools, reference["allocations"], "keep the rules' plan")
        self.assertEqual(out["rejected"], [])
        self.assertEqual(out["accepted"], reference["allocations"])

    def test_a_proposal_that_changes_two_rows_is_refused(self):
        tools = self.tools()
        out = self.propose(tools, [{"ad": "ad_901", "scope": "scope_p1", "amount_usd": 50},
                                   {"ad": "ad_903", "scope": "scope_p2", "amount_usd": 30}],
                           "trim both bookings")
        self.assertEqual(out["accepted"], [])
        self.assertIn("at most one change", out["rejected"][0]["reason"])

    def test_one_change_needs_the_source_that_justifies_it(self):
        tools = self.tools()
        out = self.propose(tools, [{"ad": "ad_901", "scope": "scope_p1", "amount_usd": 50},
                                   {"ad": "ad_903", "scope": "scope_p2", "amount_usd": 40}],
                           "trim the first booking")
        self.assertEqual(out["accepted"], [])
        reason = out["rejected"][0]["reason"]
        self.assertIn("cite one of:", reason)
        self.assertIn("ad-limit_p1", reason)

    def test_a_cited_one_row_change_clears_the_baseline_gate(self):
        """With the limit cited, the gate accepts the change and the next rule speaks."""
        tools = self.tools()
        out = self.propose(tools, [{"ad": "ad_901", "scope": "scope_p1", "amount_usd": 50},
                                   {"ad": "ad_903", "scope": "scope_p2", "amount_usd": 40}],
                           "ad-limit_p1 caps this placement, so trim it")
        reasons = " ".join(r.get("reason", "") for r in out["rejected"])
        self.assertNotIn("cite one of:", reasons)
        self.assertIn("still has room", reasons)


class CitedChangeAndNotesTest(unittest.TestCase):
    """A real source id is not enough, and a note may not invent a figure."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="public-fixture-")
        fixtures.build(cls.dir)
        cls.dataset = Dataset(cls.dir)
        cls.case = cls.dataset.case("case_pub_01")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def loop(self):
        loop = PlanLoop(self.dataset, self.case, None)
        loop.tools.call("overview", {"why": "start from the rules' plan"})
        return loop

    def facts(self, loop):
        reference = loop.tools._reference()
        loop.tools.accepted_plan = {"allocations": reference["allocations"],
                                    "unallocated_usd": reference["unallocated_usd"]}
        return loop._facts()

    def test_an_uninspected_source_is_not_a_citation(self):
        """Naming ad-limit_p5 without reading it does not make it evidence."""
        loop = self.loop()
        out = loop.tools._tool_propose_plan(
            plan=[{"ad": "ad_905", "scope": "scope_p1", "amount_usd": 60},
                  {"ad": "ad_903", "scope": "scope_p2", "amount_usd": 40}],
            why="ad-limit_p5 states the contribution for ad_905, so fund ad_905")
        self.assertEqual(out["accepted"], [])
        reason = " ".join(r.get("reason", "") for r in out["rejected"])
        self.assertIn("needs the source that justifies it", reason)
        self.assertIn("ad-limit_p1", reason)

    def test_a_read_source_does_not_justify_funding_a_worse_ad(self):
        """Read the limit, cite it, and the change is still refused on the objective."""
        loop = self.loop()
        loop.tools.call("limits", {"ad": "ad_905", "scope": "scope_p1",
                                   "why": "check the term before funding it"})
        out = loop.tools._tool_propose_plan(
            plan=[{"ad": "ad_905", "scope": "scope_p1", "amount_usd": 60},
                  {"ad": "ad_903", "scope": "scope_p2", "amount_usd": 40}],
            why="ad-limit_p5 states the contribution for ad_905, so fund ad_905")
        self.assertEqual(out["accepted"], [])
        reason = " ".join(r.get("reason", "") for r in out["rejected"])
        self.assertIn("ranks better", reason)
        self.assertIn("ad_901", reason)

    def test_a_note_that_miscounts_what_remains_is_refused(self):
        loop = self.loop()
        result = AgentResult()
        result.justification = ("Booking $60 to ad_901 and $40 for the experiment leaves "
                                "$10 remaining above the $40 experiment minimum.")
        problems = validate_notes(result, self.facts(loop))
        self.assertTrue(any("unallocated" in p for p in problems), problems)

    def test_a_note_with_an_invented_amount_is_refused(self):
        loop = self.loop()
        result = AgentResult()
        result.justification = "Booking $90 to ad_901 leaves $10 unallocated."
        problems = validate_notes(result, self.facts(loop))
        self.assertTrue(any("$90" in p for p in problems), problems)

    def test_a_note_that_names_an_unfunded_ad_is_refused_before_writing(self):
        """The evaluator's rationale rules now run before the row exists."""
        loop = self.loop()
        reference = loop.tools._reference()
        loop.tools.accepted_plan = {"allocations": reference["allocations"],
                                    "unallocated_usd": reference["unallocated_usd"]}
        problems = loop._note_problems(
            "ad_905 looks cheaper per order, so ad_901 is the wrong choice here.")
        self.assertTrue(any("does not fund" in p for p in problems), problems)

    def test_the_row_s_own_note_passes_the_same_check(self):
        loop = self.loop()
        facts = self.facts(loop)
        candidates = allocate.build_candidates(self.dataset, self.case, self.case["as_of"])
        reference = loop.tools._reference()
        allocations = [{"ad_variant_id": r["ad"], "scope": {"scope_id": r["scope"]},
                        "allocation_usd": r["amount_usd"]} for r in reference["allocations"]]
        funded = {(r["ad"], r["scope"]) for r in reference["allocations"]}
        ranked = allocate.ranking(self.case["objective"], candidates)
        top = next(c for c in ranked if (c.ad_id, c.scope_id) in funded)
        result = AgentResult()
        result.justification = explain.rationale(self.case, candidates, allocations,
                                                 reference["unallocated_usd"], top, [], None)
        self.assertEqual(validate_notes(result, facts), [])


if __name__ == "__main__":
    unittest.main()
