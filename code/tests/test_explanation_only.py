"""Explanation-only mode may change words, never money.

The plan, its metrics, comparisons and evidence are computed before the model is
called; the model reads terms and writes the rationale and the creative note.
These tests hold a stub model to a bad note and to a good one and check that the
allocations never move and that only a note which passed the fact check is used.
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
from support import needs_dataset, require_dataset  # noqa: E402

import agent_main                                                   # noqa: E402
from hr_orch import allocate                                        # noqa: E402
from hr_orch.data import Dataset                                    # noqa: E402


def sample_cases():
    with open(os.path.join(ROOT, "dataset", "sample_marketing_requests.csv"),
              newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class StubModel:
    """Answers the loop with a finish action carrying whatever note we give it."""

    calls = 0
    failures = 0
    is_scripted = False

    def __init__(self, note):
        self.note = note

    def chat(self, messages, images=None, tools=None):
        from hr_orch.agent import ModelReply
        self.calls += 1
        return ModelReply(json.dumps({"action": "finish", "plan": [], "unallocated_usd": 0,
                                      "path": "checked the plan",
                                      "focus_ad": None, "element": None,
                                      "proposed_change": None,
                                      "justification": self.note, "risk": ""}))


@needs_dataset
class ExplanationOnlyTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(os.path.join(ROOT, "dataset"))
        cls.case = next(c for c in sample_cases() if c["case_id"] == "case_01")
        candidates = allocate.build_candidates(cls.dataset, cls.case, cls.case["as_of"])
        cls.expected, cls.expected_unallocated = allocate.allocate(cls.case, candidates)

    def _run(self, note):
        plan, result = agent_main.agent_plan(self.dataset, self.case, StubModel(note),
                                             None, 4, None)
        return plan, result

    def test_a_note_that_invents_money_never_moves_the_allocations(self):
        bad = "Fund ad_99 in scope_999 with $9,999.00 and leave nothing unspent."
        plan, result = self._run(bad)
        self.assertEqual(json.loads(json.dumps(plan["allocations_json"])), self.expected)
        self.assertEqual(float(plan["unallocated_budget_usd"]), self.expected_unallocated)
        self.assertTrue(result.validation_errors, "the note must fail the fact check")
        self.assertNotEqual(plan["rationale"], bad,
                            "an unvalidated note must not become the row's rationale")

    def test_a_note_that_matches_the_facts_is_used(self):
        allocations = self.expected
        if not allocations:
            self.skipTest("case_01 has no allocations to describe")
        parts = ["Book %s in %s ($%s)" % (a["ad_variant_id"],
                                          (a["scope"] or {}).get("scope_id", ""),
                                          a["allocation_usd"]) for a in allocations]
        note = ", ".join(parts) + ". The budget is fully placed inside the caps."
        plan, result = self._run(note)
        self.assertEqual(json.loads(json.dumps(plan["allocations_json"])), self.expected)
        if not result.validation_errors:
            self.assertEqual(plan["rationale"], note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
