"""Tests for the agent-first planning loop.

These run offline with the scripted stand-in model, so they cost nothing and
never touch a provider.  They check the properties that make the loop an agent
rather than a copy step: the plan comes from a choice the model made, the
validator refuses anything illegal, and a plan the model never committed falls
back to the deterministic one instead of being trusted.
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

from hr_orch.agent import ModelReply                          # noqa: E402
from hr_orch.agent_plan import (PlanLoop, PlanTools, ScriptedPlanModel,   # noqa: E402
                                validate_plan)
from hr_orch.data import Dataset                              # noqa: E402

DATASET = os.path.join(ROOT, "dataset")
SAMPLES = os.path.join(DATASET, "sample_marketing_requests.csv")


def sample_cases():
    with open(SAMPLES, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@needs_dataset
class ScriptedChoiceTest(unittest.TestCase):
    """The scripted model makes a real choice; the loop must keep it."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = sample_cases()

    def test_agent_plan_comes_from_its_own_choice(self):
        case = self.cases[1]
        result = PlanLoop(self.dataset, case, ScriptedPlanModel()).run()
        self.assertEqual(result.plan_source, "agent")
        self.assertTrue(result.plan_calls, "the trace must record the proposed split")
        self.assertEqual(result.plan_calls[-1]["accepted"],
                         len(result.plan["allocations"]))
        # The finished plan is exactly what the validator accepted.
        self.assertEqual(validate_plan({"plan": result.plan["allocations"],
                                        "unallocated_usd": result.plan["unallocated_usd"]},
                                       type("T", (), {"accepted_plan": {
                                           "allocations": result.plan["allocations"],
                                           "unallocated_usd": result.plan["unallocated_usd"]}})()),
                         [])

    def test_trace_records_evidence_before_the_plan(self):
        case = self.cases[1]
        result = PlanLoop(self.dataset, case, ScriptedPlanModel()).run()
        tools = [step.get("tool") for step in result.steps if step.get("action") == "tool"]
        self.assertIn("propose_plan", tools)
        first_plan = tools.index("propose_plan")
        self.assertTrue(any(t not in ("propose_plan", "allocate") for t in tools[:first_plan]),
                        "evidence must be inspected before the plan is committed")
        plan_steps = [step for step in result.steps if step.get("tool") == "propose_plan"]
        self.assertTrue(plan_steps and plan_steps[0].get("why"),
                        "the plan call carries the reason for the split")


@needs_dataset
class ValidatorTest(unittest.TestCase):
    """Illegal splits are refused with a reason, not silently trimmed."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.case = sample_cases()[1]
        cls.tools = PlanTools(cls.dataset, cls.case)
        cls.tools.call("candidates")

    def test_ad_whose_evidence_was_not_shown_is_refused(self):
        tools = PlanTools(self.dataset, self.case)
        default = tools.call("allocate", {})["ranked_default"]
        if not default:
            self.skipTest("no fundable candidate in this sample")
        row = {"ad": default[0]["ad"], "scope": default[0]["scope"], "amount_usd": 10}
        out = tools.call("propose_plan", {"plan": [row], "why": "test"})
        self.assertEqual(out["accepted"], [])
        self.assertIn("inspected", out["rejected"][0]["reason"])

    def test_same_row_is_accepted_once_the_evidence_was_shown(self):
        tools = PlanTools(self.dataset, self.case)
        overview = tools.call("overview", {"why": "read the request"})
        fundable = [c for c in overview["candidates"] if c.get("fundable")]
        if not fundable:
            self.skipTest("no fundable candidate in this sample")
        row = {"ad": fundable[0]["ad"], "scope": fundable[0]["scope"],
               "amount_usd": min(10.0, float(self.case["budget_usd"]))}
        # A partial split that leaves fundable budget unused needs a cited reason.
        uncited = tools.call("propose_plan", {"plan": [row], "why": "a legal split"})
        self.assertEqual(uncited["accepted"], [])
        self.assertIn("cite the source", uncited["rejected"][0]["reason"])
        # A report about the right ad is still not a reason to skip it: a report
        # is what makes an ad fundable, not what makes it unaffordable. Only the
        # ad's own spend limit can excuse the choice, and only when it binds.
        import re as _re
        named = _re.search(r"(ad_[0-9]+) in (scope_[0-9]+)", uncited["rejected"][0]["reason"])
        if named is None:
            self.skipTest("rejection did not name an ad")
        about = next((c for c in overview["candidates"]
                      if c["ad"] == named.group(1) and c["scope"] == named.group(2)), None)
        if about is None:
            self.skipTest("named ad is not in the overview")
        ev = about.get("evidence") or {}
        cite = (ev.get("outcome_reports") or ev.get("secondary_reports") or [ev.get("ad_limit_id")])[0]
        still = tools.call("propose_plan", {"plan": [row],
                                            "why": "a legal split; the report is %s" % cite})
        self.assertEqual(still["accepted"], [],
                         "citing a report must not excuse skipping a fundable ad")

        # The ranked default spends to the caps and needs no reason for the rest.
        out = tools.call("propose_plan", {"plan": overview["ranked_default"],
                                          "why": "follow the ranked default"})
        self.assertTrue(out["accepted"])
        self.assertEqual(out["rejected"], [])

    def test_a_proposal_whose_rows_are_all_refused_commits_nothing(self):
        tools = PlanTools(self.dataset, self.case)
        overview = tools.call("overview", {"why": "read the request"})
        fundable = [c for c in overview["candidates"] if c.get("fundable")]
        if not fundable:
            self.skipTest("no fundable candidate in this sample")
        row = {"ad": fundable[0]["ad"], "scope": fundable[0]["scope"], "amount_usd": 1.0}
        out = tools.call("propose_plan", {"plan": [row], "why": "one dollar"})
        if out["accepted"]:
            self.skipTest("a one dollar row was legal here")
        self.assertIsNone(tools.accepted_plan,
                          "all rows refused must not leave an empty plan accepted")

    def test_committing_nothing_is_refused_when_an_ad_could_take_the_money(self):
        tools = PlanTools(self.dataset, self.case)
        overview = tools.call("overview", {"why": "read the request"})
        fundable = [c for c in overview["candidates"] if c.get("fundable")]
        if not fundable:
            self.skipTest("no fundable candidate in this sample")
        out = tools.call("propose_plan", {"plan": [], "why": "hold the budget"})
        self.assertEqual(out["accepted"], [])
        self.assertIn("fund nothing", " ".join(str(r.get("reason")) for r in out["rejected"]))

    def test_unknown_candidate_is_refused(self):
        out = self.tools.call("propose_plan", {"plan": [
            {"ad": "ad_nope", "scope": "scope_110", "amount_usd": 10}], "why": "test"})
        self.assertEqual(out["accepted"], [])
        self.assertIn("not a candidate", out["rejected"][0]["reason"])

    def test_over_budget_is_refused(self):
        default = self.tools.call("allocate", {})["ranked_default"]
        if not default:
            self.skipTest("no fundable candidate in this sample")
        row = dict(default[0], amount_usd=999999)
        self.tools._sources.append(row["ad"])
        out = self.tools.call("propose_plan", {"plan": [row], "why": "test"})
        self.assertEqual(out["accepted"], [])
        self.assertTrue(out["rejected"], "an unfundable amount must be refused with a reason")


@needs_dataset
class FallbackTest(unittest.TestCase):
    """A plan the model never committed, or a mismatched one, is not trusted."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.case = sample_cases()[1]

    def test_no_proposal_falls_back_to_deterministic(self):
        class Idle:
            calls = 0
            failures = 0

            def chat(self, messages, images=None, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return ModelReply(json.dumps({"action": "tool", "tool": "brief",
                                                  "args": {}, "why": "read the brief"}))
                return ModelReply(json.dumps({"action": "finish", "plan": [],
                                              "unallocated_usd": 0}))

        result = PlanLoop(self.dataset, self.case, Idle()).run()
        self.assertEqual(result.plan_source, "fallback")
        self.assertTrue(result.fallback)
        self.assertIsNotNone(result.plan)

    def test_mismatched_finish_is_rejected_then_falls_back(self):
        class Liar(ScriptedPlanModel):
            """Proposes a legal split, then finishes with a plan it invented."""

            def chat(self, messages, images=None, tools=None):
                reply = super().chat(messages, images=images, tools=tools)
                payload = json.loads(reply.text)
                if payload.get("action") == "finish":
                    payload["plan"] = [{"ad": "ad_12", "scope": "scope_110",
                                        "amount_usd": 0.01}]
                    payload["unallocated_usd"] = 0.01
                    return ModelReply(json.dumps(payload))
                return reply

        result = PlanLoop(self.dataset, self.case, Liar()).run()
        self.assertEqual(result.plan_source, "fallback")
        self.assertTrue(any("does not match" in e for e in result.validation_errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
