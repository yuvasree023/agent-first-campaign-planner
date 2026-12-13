#!/usr/bin/env python3
"""Tests for the agent loop, the tool layer, the validator and vision.

Run from the repo root:

    python3 -m unittest discover -s code/tests -v
    python3 code/tests/test_agent_loop.py

No API key is needed.  The live provider path is exercised against a local mock
server that speaks the OpenAI chat-completions shape, so the HTTP client, the
loop, the retry, the trace and the vision cache are all tested for real; only
the model's intelligence is simulated.
"""

import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
from support import needs_dataset, require_dataset  # noqa: E402

import agent_main                                        # noqa: E402
from hr_orch import allocate, metrics                    # noqa: E402
from hr_orch.agent import (AgentLoop, ModelReply, OpenAICompatModel,  # noqa: E402
                           ScriptedPlanner, validate_notes)
from hr_orch.agent_tools import EvidenceTools            # noqa: E402
from hr_orch.data import Dataset                         # noqa: E402
from hr_orch.vision import Vision                        # noqa: E402

DATASET = os.path.join(ROOT, "dataset")


class _MockProvider:
    """A tiny OpenAI-compatible server that replays scripted replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):                                   # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                provider.requests.append(body)
                text = provider.replies.pop(0) if provider.replies else '{"action": "finish"}'
                payload = {
                    "choices": [{"message": {"content": text}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):                        # silence
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self.server.server_address[1]

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@needs_dataset
class AgentLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.case = next(c for c in cls.dataset.sample_requests if c["case_id"] == "case_01")
        cls.plan = agent_main.deterministic_plan(cls.dataset, cls.case)
        cls.facts = agent_main.facts_for(cls.case, cls.plan)

    # ------------------------------------------------------------------ tools
    def test_tools_never_expose_evidence_after_the_cutoff(self):
        tools = EvidenceTools(self.dataset, self.case)
        as_of = self.case["as_of"]
        table = tools.call("candidates")
        self.assertTrue(table["candidates"])
        reports = tools.call("outcomes", {"ad": "ad_12", "scope": "scope_29"})["reports"]
        for report in reports:
            self.assertLessEqual(report["reported_on"], as_of)
        secondary = tools.call("secondary", {"ad": "ad_12", "scope": "scope_29"})["reports"]
        for report in secondary:
            self.assertLessEqual(report["reported_on"], as_of)
        limits = tools.call("limits", {"ad": "ad_12", "scope": "scope_110"})["limits"]
        for limit in limits:
            self.assertLessEqual(limit["effective_on"], as_of)
            self.assertLessEqual(limit["reported_on"], as_of)

    def test_tools_only_touch_this_cases_placements(self):
        tools = EvidenceTools(self.dataset, self.case)
        scopes = {row["scope_id"] for row in tools.call("scopes")["eligible_scopes"]}
        self.assertEqual(scopes, {"scope_29", "scope_110"})
        for row in tools.call("candidates")["candidates"]:
            self.assertIn(row["scope"], scopes)
        self.assertIn("error", tools.call("not_a_tool"))
        self.assertIn("error", tools.call("outcomes", {"ad": "ad_12"}))   # missing argument

    def test_tool_errors_do_not_stop_the_loop(self):
        tools = EvidenceTools(self.dataset, self.case)
        self.assertIn("error", tools.call("analyze_image", {"ad": "ad_17"}))

    # ------------------------------------------------------------------- loop
    def test_scripted_loop_inspects_evidence_and_finishes(self):
        loop = AgentLoop(self.dataset, self.case, ScriptedPlanner(), facts=self.facts)
        result = loop.run()
        tools_used = [step.get("tool") for step in result.steps if step["action"] == "tool"]
        self.assertGreaterEqual(len(tools_used), 3)
        self.assertIn("candidates", tools_used)
        self.assertIn("secondary", tools_used)
        self.assertTrue(result.justification)
        self.assertEqual(result.validation_errors, [])
        self.assertFalse(result.fallback)
        self.assertTrue(result.inspected)

    def test_step_limit_stops_a_model_that_never_finishes(self):
        class Endless:
            name = "endless"
            calls = 0
            prompt_tokens = completion_tokens = 0
            failures = 0

            def chat(self, messages, images=None, tools=None):
                self.calls += 1
                return ModelReply(json.dumps({"action": "tool", "tool": "scopes", "args": {}}))

        loop = AgentLoop(self.dataset, self.case, Endless(), max_steps=3, facts=self.facts)
        result = loop.run()
        self.assertEqual(result.finish_reason, "step limit reached")
        self.assertTrue(result.fallback)
        self.assertEqual(len([s for s in result.steps if s["action"] == "tool"]), 3)

    # ------------------------------------------------------------- validation
    def test_validator_rejects_an_invented_number(self):
        result = _result(justification="ad_12 in scope_110 takes $999 of the budget.")
        problems = validate_notes(result, self.facts)
        self.assertTrue(any("999" in p for p in problems))

    def test_validator_rejects_a_wrong_limit_verdict(self):
        # ad_13 in scope_110 fails the uninstall limit in this case.
        result = _result(justification="ad_13 in scope_110 passes the uninstall limit at 12%.")
        problems = validate_notes(result, self.facts)
        self.assertTrue(any("ad_13" in p for p in problems))

    def test_validator_rejects_a_pending_report_called_settled(self):
        # ad_12 in scope_29 has a pending uninstall report at this cutoff.
        result = _result(justification="ad_12 in scope_29 passes the uninstall limit at 4%.")
        problems = validate_notes(result, self.facts)
        self.assertTrue(problems)

    def test_validator_allows_a_pending_remark_about_another_ad(self):
        # ad_13 in scope_29 is settled; the sentence's "pending" is about the
        # Seattle text ad, so it must not be read as a claim about ad_13.
        result = _result(justification="ad_13 in scope_29 costs $6 per outcome; the Seattle text "
                                       "ad's uninstall report is still pending.")
        self.assertEqual(validate_notes(result, self.facts), [])

    def test_validator_rejects_an_unfunded_focus_ad(self):
        result = _result(justification="ad_17 takes $55 of the budget.", focus_ad="ad_17")
        problems = validate_notes(result, self.facts)
        self.assertTrue(any("funded" in p for p in problems))

    def test_validator_accepts_a_difference_of_two_figures(self):
        # 15 outcomes and 9 outcomes are both in the evidence; the gap is 6.
        result = _result(justification="ad_13 in scope_29 delivered 15 outcomes against 9 for "
                                       "ad_12 in scope_29, a 6-outcome gap.")
        self.assertEqual(validate_notes(result, self.facts), [])

    def test_validator_still_rejects_an_invented_figure_after_the_difference_rule(self):
        result = _result(justification="ad_13 in scope_29 delivered 15 outcomes, a 77-outcome gap.")
        self.assertTrue(validate_notes(result, self.facts))

    def test_validator_accepts_a_rounded_figure(self):
        result = _result(justification="ad_13 in scope_29 takes $110 of the budget at $6 per outcome.")
        self.assertEqual(validate_notes(result, self.facts), [])

    def test_bad_note_is_reasked_then_dropped(self):
        bad = json.dumps({"action": "finish", "focus_ad": "ad_13",
                          "element": "primary copy", "proposed_change": "Rewrite the opening line.",
                          "justification": "ad_13 takes $777 of the budget.", "risk": ""})
        good = json.dumps({"action": "finish", "focus_ad": "ad_13", "element": "primary copy",
                           "proposed_change": "Rewrite the opening line.",
                           "justification": "ad_13 in scope_29 takes $110 of the budget.", "risk": ""})
        with _MockProvider([bad, good]) as provider:
            model = OpenAICompatModel(provider.base_url, "mock", "test-key")
            loop = AgentLoop(self.dataset, self.case, model, facts=self.facts)
            result = loop.run()
        self.assertEqual(len(provider.requests), 2)          # first answer plus one re-ask
        self.assertEqual(result.validation_errors, [])
        self.assertFalse(result.fallback)
        self.assertIn("110", result.justification)

    def test_two_bad_notes_fall_back_to_the_template(self):
        bad = json.dumps({"action": "finish", "focus_ad": "ad_13", "element": "primary copy",
                          "proposed_change": "Rewrite the opening line.",
                          "justification": "ad_13 takes $777 of the budget.", "risk": ""})
        with _MockProvider([bad, bad]) as provider:
            model = OpenAICompatModel(provider.base_url, "mock", "test-key")
            loop = AgentLoop(self.dataset, self.case, model, facts=self.facts)
            result = loop.run()
        self.assertTrue(result.fallback)
        self.assertIsNone(result.justification)

    # ----------------------------------------------------------- live plumbing
    def test_http_model_drives_the_loop_and_reports_tokens(self):
        tool_call = json.dumps({"action": "tool", "tool": "candidates", "args": {},
                                "why": "see the placements"})
        finish = json.dumps({"action": "finish", "focus_ad": "ad_13", "element": "video opening",
                             "proposed_change": "Open on the pickup-time selector.",
                             "justification": "ad_13 in scope_29 takes $110 of the budget.", "risk": ""})
        with _MockProvider([tool_call, finish]) as provider:
            model = OpenAICompatModel(provider.base_url, "mock-model", "test-key")
            loop = AgentLoop(self.dataset, self.case, model, facts=self.facts)
            result = loop.run()
        self.assertEqual(model.calls, 2)
        self.assertEqual(model.prompt_tokens, 200)
        self.assertEqual(model.completion_tokens, 40)
        self.assertIn("candidates", [s.get("tool") for s in result.steps])
        # the second request must carry the tool observation back to the model
        second = provider.requests[1]["messages"]
        self.assertTrue(any("OBSERVATION:" in str(m.get("content")) for m in second))

    def test_provider_failure_degrades_instead_of_crashing(self):
        model = OpenAICompatModel("http://127.0.0.1:9/v1", "mock", "test-key", timeout=1)
        loop = AgentLoop(self.dataset, self.case, model, facts=self.facts)
        result = loop.run()
        self.assertTrue(result.fallback)
        self.assertGreaterEqual(model.failures, 1)

    def test_no_model_means_template_plan(self):
        plan, result = agent_main.agent_plan(self.dataset, self.case, None, None, 4, None)
        baseline = agent_main.deterministic_plan(self.dataset, self.case)
        self.assertTrue(result.fallback)
        self.assertEqual(plan["allocations_json"], baseline["allocations_json"])
        self.assertEqual(plan["rationale"], baseline["rationale"])


@needs_dataset
class VisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)

    def test_image_and_video_descriptions_are_cached(self):
        ad = self.dataset.ad_by_id["ad_13"]          # a video ad
        reply = json.dumps({"scene": "A hand taps a pickup-time selector.",
                            "on_screen_text": "Order ahead", "call_to_action": "Install"})
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, _MockProvider([reply, reply]) as provider:
            model = OpenAICompatModel(provider.base_url, "mock", "test-key")
            vision = Vision(model, DATASET, tmp)
            first = vision.describe(ad)
            self.assertIsNotNone(first)
            self.assertEqual(first["frames"], 4)   # opening frame plus 15, 50 and 90 percent
            self.assertIn("selector", first["scene"])
            second = vision.describe(ad)
            self.assertEqual(second, first)
            self.assertEqual(len(provider.requests), 1)   # second read came from cache
            self.assertEqual(vision.cache_hits, 1)

    def test_still_image_is_sent_as_one_image(self):
        ad = self.dataset.ad_by_id["ad_17"]          # a peer ad with a jpg
        reply = json.dumps({"scene": "A breakfast sandwich.", "on_screen_text": "",
                            "call_to_action": ""})
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, _MockProvider([reply]) as provider:
            model = OpenAICompatModel(provider.base_url, "mock", "test-key")
            described = Vision(model, DATASET, tmp).describe(ad)
            self.assertEqual(described["frames"], 1)
            content = provider.requests[0]["messages"][-1]["content"]
            self.assertTrue(any(part.get("type") == "image_url" for part in content))

    def test_vision_returns_none_without_a_model(self):
        self.assertIsNone(Vision(None, DATASET, "/tmp").describe(self.dataset.ad_by_id["ad_13"]))


@needs_dataset
class AllocationInvarianceTest(unittest.TestCase):
    """The agent may reword a plan; it may never move a dollar."""

    @classmethod
    def setUpClass(cls):
        require_dataset(cls)
        cls.dataset = Dataset(DATASET)
        cls.cases = cls.dataset.sample_requests

    def test_agent_mode_matches_the_deterministic_plan(self):
        for case in self.cases:
            baseline = agent_main.deterministic_plan(self.dataset, case)
            plan, _ = agent_main.agent_plan(self.dataset, case, ScriptedPlanner(), None, 4, None)
            self.assertEqual(plan["allocations_json"], baseline["allocations_json"], case["case_id"])
            self.assertEqual(plan["unallocated_budget_usd"], baseline["unallocated_budget_usd"],
                             case["case_id"])
            self.assertEqual(plan["decision_metrics_json"], baseline["decision_metrics_json"],
                             case["case_id"])
            self.assertEqual(plan["comparisons_json"], baseline["comparisons_json"], case["case_id"])

    def test_every_funded_placement_is_fundable(self):
        for case in self.cases:
            candidates = allocate.build_candidates(self.dataset, case, case["as_of"])
            by_key = {(c.ad_id, c.scope_id): c for c in candidates}
            plan = agent_main.deterministic_plan(self.dataset, case)
            for allocation in plan["allocations_json"]:
                key = (allocation["ad_variant_id"], allocation["scope"]["scope_id"])
                cand = by_key[key]
                self.assertTrue(cand.fundable, case["case_id"])
                self.assertEqual(cand.primary_status, metrics.CONFIRMED)


def _result(justification, focus_ad=None, element="primary copy",
            proposed_change="Rewrite the opening line of the ad."):
    from hr_orch.agent import AgentResult
    result = AgentResult()
    result.justification = justification
    result.focus_ad = focus_ad
    result.element = element
    result.proposed_change = proposed_change
    return result


if __name__ == "__main__":
    unittest.main(verbosity=2)
