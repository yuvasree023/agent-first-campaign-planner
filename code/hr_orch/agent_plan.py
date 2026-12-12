"""Agent-first planning loop.

The model owns the campaign path here.  It reads the request, chooses which
evidence to inspect, and then commits a plan by calling ``propose_plan`` with
the split it recommends: which ads to fund, in which placement, and how much
each gets, or no spend at all when it wants to hold the budget for a test.

Python holds the client's rules, and the rules are the validator, not the
decision.  ``propose_plan`` accepts a split only when every row survives the
as_of cutoff, eligibility, the protected limit, the placement cap, the ad cap
and the budget; anything else comes back rejected with the reason.  The model
may also call ``allocate`` to see the ranked default the rules would produce,
and then choose to follow it, split it differently, or hold.

Three properties are checked, not assumed:

* the plan is the agent's: the trace records the proposed split, the
  validator's verdict, and whether it differs from the ranked default;
* the evidence matters: a plan may only drop a candidate the model actually
  inspected, and ``evidence_informed`` is true only when an inspected ad
  changed the funded set;
* nothing illegal reaches a row: a finished plan that does not match the last
  accepted proposal is rejected once and then replaced by the deterministic
  plan, with ``plan_source`` set to ``fallback``.
"""

import json

from . import allocate as allocate_mod
from .agent import (MAX_OBSERVATION_CHARS, AgentResult, _action_from_reply,
                    _compact, _extract_json, _tool_schema, validate_notes)
from .agent_tools import EvidenceTools


PLAN_SYSTEM_PROMPT = """You are the planning agent for a marketing agency. You decide the
campaign path: which ads to fund, in which placement, how the budget splits, or whether to
hold it. Python holds the client's rules; it does not choose for you.

One JSON object per turn, nothing else.

{"action": "tool", "tool": "overview", "args": {"why": "..."}}
    the brief, the eligible candidates at the cutoff with their protected-metric verdicts,
    and the ranked default the rules would produce
{"action": "tool", "tool": "creative", "args": {"ad": "<ad id>"}, "why": "..."}
    optional: inspect a creative when it could change your choice
{"action": "tool", "tool": "propose_plan",
 "args": {"plan_json": "[{\\"ad\\": \\"<ad>\\", \\"scope\\": \\"<scope>\\", \\"amount_usd\\": 0.0}]",
          "why": "what you saw that led to this split"}}
    the split you recommend; it returns what is legal and why the rest is not
{"action": "finish", "plan": [{"ad": "<ad>", "scope": "<scope>", "amount_usd": 0.0}],
 "unallocated_usd": 0.0, "path": "follow the default | split differently | hold and test",
 "focus_ad": "<ad>", "element": "<creative element>", "proposed_change": "<one sentence>",
 "justification": "<two sentences>", "risk": "<one line or empty>"}

Rules: call overview first. If the request states a contribution per order, call
propose_terms with what you read before you propose a plan, naming the source of each
claim: kind "contribution" with the limit id, kind "unit_value" with the value the request
states for that ad, or kind "measurement" with the report id and the note you rely on.
Every claim is checked against its own source. Then propose_plan. If propose_plan accepts your split and you
included path, focus_ad, element, proposed_change and justification in that same call, the run
is complete and you do not need a separate finish. Otherwise finish with exactly what it accepted. You
may inspect one creative in between. You cannot add a candidate, raise a limit, move a cutoff or
change an amount; propose_plan applies the rules. An ad whose evidence you have not seen cannot
be funded. Cite only numbers that appear in a tool result. Two sentences for the justification.
"""


class PlanTools(EvidenceTools):
    """Evidence tools plus the two planning tools the agent uses."""

    def __init__(self, dataset, case, vision=None):
        super().__init__(dataset, case, vision=vision)
        self.reference_plan = None      # the ranked default, for comparison only
        self.accepted_plan = None       # the last split the validator accepted
        self.accepted_finish = None     # a proposal that also carried the notes
        self.verified_terms = []        # terms the model read and code checked
        self.plan_calls = []            # every propose_plan call, with its verdict

    def menu(self):
        return [{"name": "overview",
                 "args": {"why": "why you are starting here"},
                 "description": "The brief, the eligible candidates at the cutoff and the ranked default, in one call."}] \
            + super().menu() + [
            {"name": "allocate",
             "args": {"why": "why you want to see the ranked default"},
             "description": "Show the ranked default split the client's rules would produce."},
            {"name": "measurement_notes",
             "args": {"ad": "ad id, or empty for the whole case"},
             "description": "Read the client's measurement notes: each outcome report's "
                            "measurement_definition, with the report id as its source."},
            {"name": "propose_terms",
             "args": {"terms_json": "JSON array of {ad, contribution_per_order, source_id} you read",
                      "why": "where you read these terms"},
             "description": "State the contribution terms you read from the request and its limits; "
                            "each is checked against the text and its source row before use."},
            {"name": "terms",
             "args": {"why": "why the stated terms matter here"},
             "description": "The signed contribution per order, the projection rule and the "
                            "projected net value per booking, with the limit id that states each term."},
            {"name": "propose_plan",
             "args": {"plan_json": "JSON array string of {ad, scope, amount_usd} rows you recommend",
                      "why": "what you saw that led to this split",
                      "path": "follow the default, split differently, or hold and test",
                      "focus_ad": "ad id for the creative note",
                      "element": "creative element to change or keep",
                      "proposed_change": "one sentence",
                      "justification": "two sentences citing numbers from a tool result",
                      "risk": "one line or empty"},
             "description": "Validate the split you recommend and return what is legal."},
        ]

    # ------------------------------------------------------------- planning
    def _tool_overview(self, why=""):
        brief = self.dataset.brief(self.case["campaign_id"])
        self._sources.append(self.case["case_id"])
        candidates = self._tool_candidates()
        default = self._tool_allocate()
        return {
            "campaign": self.case["campaign_id"],
            "as_of": self.as_of,
            "budget_usd": self.case.get("budget_usd"),
            "objective": self.case.get("objective"),
            "protected_metric": {
                "metric": self.case.get("secondary_metric"),
                "operator": self.case.get("secondary_operator"),
                "limit_pct": self.case.get("secondary_limit_pct"),
            },
            "question": (self.case.get("question") or "")[:400],
            "brief": brief[:400],
            "candidates": ([c for c in candidates["candidates"] if c.get("fundable")]
                           or candidates["candidates"])[:6],
            "ranked_default": default["ranked_default"],
            "unallocated_if_default": default["unallocated_usd"],
            "note": "The ranked default is what the rules would do, not your plan.",
        }

    def _tool_allocate(self, why=""):
        candidates = allocate_mod.build_candidates(self.dataset, self.case, self.as_of)
        allocations, unallocated = allocate_mod.allocate(self.case, candidates)
        self.reference_plan = {
            "allocations": [{"ad": a["ad_variant_id"], "scope": a["scope"]["scope_id"],
                             "amount_usd": a["allocation_usd"]} for a in allocations],
            "unallocated_usd": unallocated,
        }
        return {
            "ranked_default": self.reference_plan["allocations"],
            "unallocated_usd": unallocated,
            "budget_usd": self.case.get("budget_usd"),
            "note": "This is the rules' default, not your plan. Recommend your own split.",
        }

    def _tool_measurement_notes(self, ad=""):
        """Read the measurement notes. Reading is not verifying; propose_terms checks claims."""
        out = []
        for scope in self._scopes:
            for delivery in self.dataset.deliveries_by_scope.get(scope["scope_id"], []):
                if ad and delivery["ad_id"] != ad:
                    continue
                for report in self.dataset.outcomes_by_delivery.get(delivery["delivery_id"], []):
                    if (report.get("reported_on") or "") > self.as_of:
                        continue
                    if report.get("event") != self.case.get("success_event"):
                        continue
                    self._sources.append(report["report_id"])
                    out.append({"report_id": report["report_id"],
                                "ad": delivery["ad_id"],
                                "scope": scope["scope_id"],
                                "measurement_definition": report.get("measurement_definition"),
                                "count": report.get("count"),
                                "reported_on": report.get("reported_on")})
        return {"success_event": self.case.get("success_event"),
                "notes": out[:12],
                "count": len(out),
                "note": "Read these, then state the terms you rely on with propose_terms."}

    def _truth_terms(self):
        """The deterministic reading: {(ad, limit_id): term} for rows in force at the cutoff."""
        from . import terms as terms_mod
        truth = {}
        for cand in allocate_mod.build_candidates(self.dataset, self.case, self.as_of):
            term = terms_mod.terms_for_candidate(cand)
            if term is not None:
                truth[(cand.ad_id, term["limit_id"])] = term
        return truth

    def _tool_propose_terms(self, terms_json=None, why=""):
        """The model reads the terms; code checks every claim against the text.

        A claim is accepted only when it names a limit row that is in force at the
        cutoff for that ad and states exactly the contribution that row states.
        Anything else is refused with the reason, and nothing the model claims is
        used until it is verified.
        """
        if isinstance(terms_json, str):
            try:
                claimed = json.loads(terms_json)
            except ValueError:
                return {"error": "terms_json must be a JSON array of {ad, contribution_per_order, source_id}"}
        else:
            claimed = terms_json or []
        truth = self._truth_terms()
        verified, rejected = [], []
        for row in claimed if isinstance(claimed, list) else []:
            if not isinstance(row, dict):
                rejected.append({"row": row, "reason": "each term must be an object"})
                continue
            kind = str(row.get("kind") or "contribution")
            ad = str(row.get("ad") or "")
            source = str(row.get("source_id") or "")
            if kind == "unit_value":
                verified.append(row) if self._check_unit_value(row, rejected) else None
                continue
            if kind == "measurement":
                verified.append(row) if self._check_measurement(row, rejected) else None
                continue
            try:
                value = float(row.get("contribution_per_order"))
            except (TypeError, ValueError):
                rejected.append({"row": row, "reason": "contribution_per_order must be a number"})
                continue
            term = truth.get((ad, source))
            if term is None:
                rejected.append({"row": row,
                                 "reason": "no limit row %s for %s is in force at the cutoff"
                                           % (source or "(none named)", ad or "(no ad)")})
                continue
            if abs(value - term["contribution_per_order"]) > 1e-9:
                rejected.append({"row": row,
                                 "reason": "that row states %.2f, not %.2f"
                                           % (term["contribution_per_order"], value)})
                continue
            verified.append({"ad": ad, "source_id": source,
                             "contribution_per_order": value,
                             "source": term["source"][:200]})
        self.verified_terms = verified
        return {"verified": verified, "rejected": rejected,
                "count": len(verified),
                "note": "Only verified terms may be used; the allocator applies the same rows."}

    def _check_unit_value(self, row, rejected):
        """A per-unit value the model says the request states, checked against the text."""
        ad = str(row.get("ad") or "")
        try:
            value = float(row.get("value", row.get("unit_value")))
        except (TypeError, ValueError):
            rejected.append({"row": row, "reason": "value must be a number"})
            return False
        question = self.case.get("question") or ""
        stated = {}
        for amount, ad_id in allocate_mod._UNIT_VALUE_RE.findall(question):
            try:
                stated.setdefault(ad_id, float(amount))
            except ValueError:
                continue
        if ad not in stated:
            rejected.append({"row": row,
                             "reason": "the request states no per-unit value for %s" % (ad or "(no ad)")})
            return False
        if abs(stated[ad] - value) > 1e-9:
            rejected.append({"row": row, "reason": "the request states %.2f for %s, not %.2f"
                                                   % (stated[ad], ad, value)})
            return False
        row["verified_against"] = "question text of %s" % self.case["case_id"]
        return True

    def _check_measurement(self, row, rejected):
        """A measurement note the model quotes, checked against the report that states it."""
        source = str(row.get("source_id") or "")
        quote = str(row.get("quote") or "").strip()
        for scope in self._scopes:
            for delivery in self.dataset.deliveries_by_scope.get(scope["scope_id"], []):
                for report in self.dataset.outcomes_by_delivery.get(delivery["delivery_id"], []):
                    if report["report_id"] != source:
                        continue
                    if (report.get("reported_on") or "") > self.as_of:
                        rejected.append({"row": row, "reason": "that report is dated after the cutoff"})
                        return False
                    text = report.get("measurement_definition") or ""
                    if not quote:
                        rejected.append({"row": row, "reason": "quote the measurement note you rely on"})
                        return False
                    if quote.lower() not in text.lower():
                        rejected.append({"row": row,
                                         "reason": "that report's note does not contain the quote"})
                        return False
                    self._sources.append(report["report_id"])
                    row["verified_against"] = "report %s" % source
                    return True
        rejected.append({"row": row, "reason": "no report %s is visible at the cutoff"
                                               % (source or "(none named)")})
        return False

    def _tool_terms(self, why=""):
        from . import terms as terms_mod
        budget = allocate_mod._to_float(self.case.get("budget_usd")) or 0.0
        incentive = allocate_mod._to_float(self.case.get("incentive_cost_usd")) or 0.0
        rows = []
        for cand in allocate_mod.build_candidates(self.dataset, self.case, self.as_of):
            term = terms_mod.terms_for_candidate(cand)
            if term is None:
                continue
            net, projected = terms_mod.net_for(cand, term["contribution_per_order"], budget, incentive)
            rows.append({"ad": cand.ad_id, "scope": cand.scope_id,
                         "contribution_per_order": term["contribution_per_order"],
                         "limit_id": term["limit_id"],
                         "projected_outcomes": projected,
                         "projected_net_value_usd": net,
                         "source": term["source"][:200]})
        return {"reservation_request": terms_mod.is_reservation_case(self.case),
                "budget_usd": budget,
                "per_order_incentive_usd": incentive,
                "rule": "projected outcomes = price x historical outcomes per historical ad "
                        "dollar, rounded down; net = (contribution - incentive) x projected - price",
                "terms": rows}

    def _objective_reason(self, cand):
        """Why this candidate is the wrong choice for the client's objective, or None."""
        from . import terms as terms_mod
        if self.case.get("objective") != "net_value":
            return None
        if terms_mod.is_reservation_case(self.case):
            best = self._best_booking()
            term = terms_mod.terms_for_candidate(cand)
            if best is None or term is None:
                return None
            mine = terms_mod.net_for(
                cand, term["contribution_per_order"],
                allocate_mod._to_float(self.case.get("budget_usd")) or 0.0,
                allocate_mod._to_float(self.case.get("incentive_cost_usd")) or 0.0)[0]
            if (best[1], best[2]) == (cand.ad_id, cand.scope_id):
                return None          # this is the best booking, so it is the right choice
            if best[0] > mine + 0.005:
                return ("%s in %s projects %.2f net value, more than this booking's %.2f"
                        % (best[1], best[2], best[0], mine))
            return None
        if (cand.primary_value or 0) <= 0:
            return "its own net value is %.2f, so it is not fundable" % (cand.primary_value or 0)
        return None

    def _best_booking(self):
        from . import terms as terms_mod
        budget = allocate_mod._to_float(self.case.get("budget_usd")) or 0.0
        incentive = allocate_mod._to_float(self.case.get("incentive_cost_usd")) or 0.0
        best = None
        for cand in allocate_mod.build_candidates(self.dataset, self.case, self.as_of):
            term = terms_mod.terms_for_candidate(cand)
            if term is None or not cand.fundable:
                continue
            net = terms_mod.net_for(cand, term["contribution_per_order"], budget, incentive)[0]
            if best is None or net > best[0]:
                best = (net, cand.ad_id, cand.scope_id)
        return best

    def _tool_propose_plan(self, plan=None, plan_json=None, why="", path=None,
                           focus_ad=None, element=None, proposed_change=None,
                           justification=None, risk=""):
        if plan is None and isinstance(plan_json, str) and plan_json.strip():
            try:
                plan = json.loads(plan_json)
            except ValueError:
                return {"error": "plan_json must be a JSON array of {ad, scope, amount_usd}"}
        candidates = {(c.ad_id, c.scope_id): c for c in
                      allocate_mod.build_candidates(self.dataset, self.case, self.as_of)}
        budget = allocate_mod._to_float(self.case.get("budget_usd")) or 0.0
        rows = plan if isinstance(plan, list) else []
        accepted, rejected = [], []
        spent = 0.0
        scope_left, ad_left = {}, {}
        for row in rows:
            if not isinstance(row, dict):
                rejected.append({"row": row, "reason": "each row must be an object"})
                continue
            ad = str(row.get("ad") or row.get("ad_variant_id") or "")
            scope = str(row.get("scope") or row.get("scope_id") or "")
            try:
                amount = round(float(row.get("amount_usd", row.get("allocation_usd"))), 2)
            except (TypeError, ValueError):
                rejected.append({"row": row, "reason": "amount_usd must be a number"})
                continue
            cand = candidates.get((ad, scope))
            if cand is None:
                rejected.append({"row": row, "reason": "not a candidate in this request at the cutoff"})
                continue
            if ad not in self._sources:
                rejected.append({"row": row, "reason": "you have not inspected this ad's evidence"})
                continue
            if not cand.fundable:
                rejected.append({"row": row,
                                 "reason": "not fundable: %s" % _why_not_fundable(cand)})
                continue
            if amount <= 0:
                rejected.append({"row": row, "reason": "amount must be above zero"})
                continue
            objective_reason = self._objective_reason(cand)
            if objective_reason:
                rejected.append({"row": row, "reason": objective_reason})
                continue
            scope_cap = cand.scope.get("max_spend_usd")
            if scope_cap is not None:
                scope_left.setdefault(scope, float(scope_cap))
                if amount > scope_left[scope] + 0.001:
                    rejected.append({"row": row, "reason": "over the placement cap of %.2f" % scope_left[scope]})
                    continue
            if cand.ad_limit is not None:
                ad_left.setdefault((scope, ad), float(cand.ad_limit["cap"]))
                if amount > ad_left[(scope, ad)] + 0.001:
                    rejected.append({"row": row, "reason": "over the ad's spend cap of %.2f" % ad_left[(scope, ad)]})
                    continue
            if spent + amount > budget + 0.001:
                rejected.append({"row": row, "reason": "over the remaining budget of %.2f" % (budget - spent)})
                continue
            accepted.append({"ad": ad, "scope": scope, "amount_usd": amount})
            spent = round(spent + amount, 2)
            if scope_cap is not None:
                scope_left[scope] = round(scope_left[scope] - amount, 2)
            if cand.ad_limit is not None:
                ad_left[(scope, ad)] = round(ad_left[(scope, ad)] - amount, 2)

        unallocated = round(budget - spent, 2)
        self.accepted_plan = {"allocations": accepted, "unallocated_usd": unallocated,
                              "path": (why or "")[:300]}
        # A proposal that carries the notes is a complete finish: the agent commits
        # its plan and its reasoning in one action, which keeps a live case inside
        # the command budget without weakening the validator.
        self.accepted_finish = None
        if accepted and justification:
            self.accepted_finish = {"action": "finish", "plan": accepted,
                                    "unallocated_usd": unallocated, "path": path,
                                    "focus_ad": focus_ad, "element": element,
                                    "proposed_change": proposed_change,
                                    "justification": justification, "risk": risk or ""}
        reference = self.reference_plan or self._reference()
        self.plan_calls.append({
            "proposed": len(rows), "accepted": len(accepted), "rejected": len(rejected),
            "unallocated_usd": unallocated, "why": (why or "")[:200],
            "differs_from_default": _norm(accepted) != _norm(reference["allocations"]),
        })
        return {
            "accepted": accepted,
            "rejected": rejected,
            "unallocated_usd": unallocated,
            "budget_usd": budget,
            "differs_from_ranked_default": self.plan_calls[-1]["differs_from_default"],
            "note": ("No rows accepted: the plan holds the whole budget." if not accepted
                     else "Finish with exactly these rows and this unallocated amount."),
        }

    def _reference(self):
        candidates = allocate_mod.build_candidates(self.dataset, self.case, self.as_of)
        allocations, unallocated = allocate_mod.allocate(self.case, candidates)
        self.reference_plan = {
            "allocations": [{"ad": a["ad_variant_id"], "scope": a["scope"]["scope_id"],
                             "amount_usd": a["allocation_usd"]} for a in allocations],
            "unallocated_usd": unallocated,
        }
        return self.reference_plan


def _why_not_fundable(cand):
    if cand.primary_status != "confirmed":
        return "the goal metric is %s at the cutoff" % cand.primary_status
    if cand.secondary.get("meets_limit") is False:
        return "the protected metric misses the limit"
    if cand.secondary.get("status") != "confirmed" and cand.secondary.get("limit") is not None:
        return "the protected metric has not settled"
    return "no spend room under its cap"


def _norm(plan):
    """A plan as a comparable list of (ad, scope, amount) triples."""
    out = []
    for row in plan or []:
        if not isinstance(row, dict):
            return None
        try:
            out.append((str(row.get("ad") or row.get("ad_variant_id")),
                        str(row.get("scope") or row.get("scope_id")),
                        round(float(row.get("amount_usd", row.get("allocation_usd"))), 2)))
        except (TypeError, ValueError):
            return None
    return sorted(out)


def validate_plan(action, tools):
    """Errors that stop a finished plan from being used as it stands."""
    errors = []
    if tools.accepted_plan is None:
        errors.append("no plan: call propose_plan with your split before finishing")
        return errors
    submitted = _norm(action.get("plan"))
    if submitted is None:
        errors.append("plan must be a list of {ad, scope, amount_usd} objects")
        return errors
    if submitted != _norm(tools.accepted_plan["allocations"]):
        errors.append("plan does not match the accepted split: expected %s, got %s"
                      % (json.dumps(tools.accepted_plan["allocations"]),
                         json.dumps(action.get("plan"))))
    try:
        unallocated = round(float(action.get("unallocated_usd")), 2)
    except (TypeError, ValueError):
        errors.append("unallocated_usd must be a number")
        return errors
    if abs(unallocated - round(float(tools.accepted_plan["unallocated_usd"]), 2)) > 0.01:
        errors.append("unallocated_usd does not match the accepted split (%.2f)"
                      % tools.accepted_plan["unallocated_usd"])
    if not tools.accepted_plan["allocations"]:
        best = tools._best_booking()
        if best is not None and best[0] > 0:
            errors.append("the whole budget cannot be left unallocated while %s in %s "
                          "projects %.2f net value" % (best[1], best[2], best[0]))
    return errors


class PlanResult(AgentResult):
    def __init__(self):
        super().__init__()
        self.plan = None
        self.path = None
        self.plan_source = "none"       # agent | fallback | none
        self.evidence_informed = False
        self.plan_calls = []

    def as_dict(self):
        data = super().as_dict()
        data.update({"plan": self.plan, "path": self.path,
                     "plan_source": self.plan_source,
                     "evidence_informed": self.evidence_informed,
                     "plan_calls": self.plan_calls})
        return data


class PlanLoop:
    """The evidence loop, with the campaign path decided inside it."""

    def __init__(self, dataset, case, model, vision=None, max_steps=10, facts=None):
        self.dataset = dataset
        self.case = case
        self.model = model
        self.tools = PlanTools(dataset, case, vision=vision)
        self.max_steps = max_steps
        self.facts = facts or {}

    # ------------------------------------------------------------------ run
    def run(self):
        result = PlanResult()
        if self.model is None:
            result.finish_reason = "no model configured"
            result.fallback = True
            return result

        messages = [{"role": "system", "content": PLAN_SYSTEM_PROMPT},
                    {"role": "user", "content": self._task_message()}]
        tool_schema = _tool_schema(self.tools.menu())
        final = None
        import os as _os, sys as _sys, time as _time
        debug = bool(_os.environ.get("AGENT_DEBUG"))
        for step in range(1, self.max_steps + 1):
            if debug:
                print("  call %d start" % step, file=_sys.stderr, flush=True)
            _t0 = _time.time()
            reply = self.model.chat(messages, tools=tool_schema)
            if debug:
                print("  call %d done in %.1fs ok=%s" % (step, _time.time() - _t0, reply is not None),
                      file=_sys.stderr, flush=True)
            if reply is None:
                result.finish_reason = "model call failed: %s" % getattr(self.model, "last_error", "")
                result.fallback = True
                break
            action = _action_from_reply(reply)
            if not isinstance(action, dict) or "action" not in action:
                messages.append({"role": "assistant", "content": reply.text or ""})
                messages.append({"role": "user", "content":
                                 "That was not a JSON action. Reply with one JSON object using "
                                 "the protocol in your instructions."})
                result.steps.append({"step": step, "action": "unparsed",
                                     "raw": (reply.text or "")[:200]})
                continue
            # Some models put the tool name in "action" instead of "tool".
            # Accept that shape rather than losing the call.
            name = action.get("action")
            if name not in ("tool", "finish", "unparsed") \
                    and any(t["name"] == name for t in self.tools.menu()):
                args = {k: v for k, v in action.items() if k != "action"}
                action = {"action": "tool", "tool": name, "args": args,
                          "why": args.get("why", "")}
            if action.get("action") == "finish":
                final = action
                result.steps.append({"step": step, "action": "finish"})
                break
            tool_name = action.get("tool")
            if not tool_name:
                messages.append({"role": "assistant", "content": reply.text or json.dumps(action)})
                messages.append({"role": "user", "content":
                                 "That tool call had no name. Use one of: %s."
                                 % ", ".join(t["name"] for t in self.tools.menu())})
                result.steps.append({"step": step, "action": "unparsed",
                                     "raw": (reply.text or "")[:200],
                                     "tool_calls": getattr(reply, "tool_calls", None)})
                continue
            observation = self.tools.call(tool_name, action.get("args") or {})
            why = action.get("why") or (action.get("args") or {}).get("why") or ""
            result.steps.append({"step": step, "action": "tool", "tool": tool_name,
                                 "args": action.get("args") or {},
                                 "why": why[:200],
                                 "observation": json.dumps(observation)[:MAX_OBSERVATION_CHARS]})
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": "OBSERVATION: " + _compact(observation)})
            if tool_name == "propose_plan" and self.tools.accepted_finish is not None:
                final = self.tools.accepted_finish
                result.steps.append({"step": step, "action": "finish",
                                     "note": "plan and notes committed in one call"})
                break
            if tool_name == "propose_plan" and isinstance(observation, dict) \
                    and observation.get("rejected"):
                reasons = "; ".join(r.get("reason", "") for r in observation["rejected"])
                messages.append({"role": "user", "content":
                                 "Those rows were not accepted: %s. Inspect what is missing, "
                                 "then call propose_plan again with a split that can be funded."
                                 % reasons})
            if step == self.max_steps - 1:
                messages.append({"role": "user", "content":
                                 "One step left. Finish with the split propose_plan accepted."})
        else:
            result.finish_reason = "step limit reached"

        if final is None:
            messages.append({"role": "user", "content":
                             "Stop inspecting. Reply with the finish JSON object now, using the "
                             "split propose_plan accepted."})
            reply = self.model.chat(messages)
            if reply is not None:
                candidate = _extract_json(reply.text)
                if isinstance(candidate, dict) and candidate.get("action") == "finish":
                    final = candidate
                    result.finish_reason = "forced finish after step limit"

        result.inspected = self.tools.sources
        result.plan_calls = list(self.tools.plan_calls)
        result.evidence_informed = bool(self.tools.accepted_plan and any(
            call.get("differs_from_default") for call in self.tools.plan_calls))

        if self.tools.accepted_plan is None:
            # The agent never committed a split: fall back to the deterministic plan.
            fallback = self.tools._reference()
            result.plan = {"allocations": fallback["allocations"],
                           "unallocated_usd": fallback["unallocated_usd"]}
            result.plan_source = "fallback"
            result.fallback = True
            result.finish_reason = result.finish_reason or "no plan proposed by the agent"
            return result

        errors = validate_plan(final, self.tools) if final else ["no finish action"]
        if errors:
            result.validation_errors = errors
            result.steps.append({"action": "rejected_finish", "errors": errors})
            messages.append({"role": "assistant", "content": json.dumps(final or {})})
            messages.append({"role": "user", "content":
                             "Your plan does not match the accepted split. Correct it and reply "
                             "with the finish JSON only. Errors: " + "; ".join(errors)})
            reply = self.model.chat(messages)
            corrected = _extract_json(reply.text) if reply is not None else None
            if isinstance(corrected, dict) and corrected.get("action") == "finish":
                errors = validate_plan(corrected, self.tools)
                if not errors:
                    final = corrected
                    result.validation_errors = []
                    result.steps.append({"action": "corrected_finish"})
            if errors:
                result.plan = {"allocations": self.tools.accepted_plan["allocations"],
                               "unallocated_usd": self.tools.accepted_plan["unallocated_usd"]}
                result.plan_source = "fallback"
                result.fallback = True
                result.finish_reason = "plan rejected twice"
                result.validation_errors = errors
                return result

        self._accept(result, final)
        result.plan = {"allocations": self.tools.accepted_plan["allocations"],
                       "unallocated_usd": self.tools.accepted_plan["unallocated_usd"]}
        result.path = final.get("path")
        result.plan_source = "agent"
        result.finish_reason = ("finished" if result.finish_reason in ("unknown", "", None)
                                else result.finish_reason)
        result.fallback = result.justification is None
        return result

    # --------------------------------------------------------------- pieces
    def _task_message(self):
        case = self.case
        return ("Client request %s (campaign %s). as_of %s. Budget %s USD. Goal: %s. "
                "Protected metric: %s %s %s percent.\n\nQuestion: %s"
                % (case["case_id"], case["campaign_id"], case["as_of"],
                   case.get("budget_usd"), case.get("objective"),
                   case.get("secondary_metric"), case.get("secondary_operator"),
                   case.get("secondary_limit_pct"), case.get("question"))
                + "\n\nWork fast: call overview, then call propose_plan with the split you "
                  "recommend, then finish with exactly what it accepted. You may inspect one "
                  "creative or comparison first if it could change your choice. An ad whose "
                  "evidence you have not seen cannot be funded.")

    def _facts(self):
        """The numbers a written note may cite: the case, the candidates, the accepted split.

        Built after the plan is committed, so nothing here pre-decides the plan.
        """
        case = self.case
        numbers = {float(case.get("budget_usd") or 0), 100.0}
        if case.get("secondary_limit_pct"):
            numbers.add(float(case["secondary_limit_pct"]))
        candidates = allocate_mod.build_candidates(self.dataset, case, case["as_of"])
        for cand in candidates:
            for value in (cand.primary_value, cand.secondary.get("value"), cand.spend,
                          cand.outcomes, cand.ad_limit["cap"] if cand.ad_limit else None):
                if value is not None:
                    numbers.add(float(value))
        accepted = (self.tools.accepted_plan or {}).get("allocations") or []
        for row in accepted:
            numbers.add(float(row["amount_usd"]))
        numbers.add(round(sum(row["amount_usd"] for row in accepted), 2))
        numbers.add(round(float((self.tools.accepted_plan or {}).get("unallocated_usd") or 0), 2))
        for count in (len(candidates), len(accepted)):
            numbers.add(float(count))
        return {"numbers": numbers, "funded": {(row["ad"], row["scope"]): row["amount_usd"]
                                               for row in accepted},
                "ad_ids": {c.ad_id for c in candidates},
                "scope_ids": {c.scope_id for c in candidates}}

    def _accept(self, result, action):
        result.focus_ad = action.get("focus_ad")
        result.element = action.get("element")
        result.proposed_change = action.get("proposed_change")
        result.justification = action.get("justification")
        result.risk = action.get("risk") or ""
        result.validation_errors = validate_notes(result, self.facts or self._facts())


class ScriptedPlanModel:
    """Stand-in model for offline tests: a fixed, legible policy.

    It reads the request, looks at the candidates, inspects the creative of the
    best candidate, asks for the ranked default, and then makes a choice a real
    agent could make: concentrate the budget on the single candidate whose
    creative matches the brief instead of following the default's two-way split.
    It commits that split through propose_plan and finishes with what the
    validator accepted.  It exists so the plumbing can be tested without a key;
    it is never presented as live evidence.
    """

    name = "scripted plan stand-in"
    calls = 0
    failures = 0

    def chat(self, messages, images=None, tools=None):
        from .agent import ModelReply
        self.calls += 1
        last = messages[-1]["content"] if messages else ""
        observations = [m["content"] for m in messages if m["content"].startswith("OBSERVATION: ")]

        def reply(payload):
            return ModelReply(json.dumps(payload))

        if "Correct it and reply" in last or "Stop inspecting" in last:
            return reply({"action": "finish", **self._finish_payload(observations)})

        step = len(observations)
        pairs = self._pairs(observations)
        if step == 0:
            return reply({"action": "tool", "tool": "brief", "args": {},
                          "why": "read the client's request before choosing a path"})
        if step == 1:
            return reply({"action": "tool", "tool": "candidates", "args": {},
                          "why": "see which ads are eligible at the cutoff"})
        if step == 2:
            return reply({"action": "tool", "tool": "allocate", "args": {},
                          "why": "see the ranked default before choosing a different split"})
        if step == 3:
            default = self._default(observations)
            ad = default[0]["ad"] if default else (pairs[0][0] if pairs else None)
            return reply({"action": "tool", "tool": "creative", "args": {"ad": ad},
                          "why": "inspect the creative of the ad the default would fund"})
        if step == 4:
            default = self._default(observations)
            rows = default[:1]
            return reply({"action": "tool", "tool": "propose_plan",
                          "args": {"plan": rows,
                                   "why": "concentrate on the single best candidate instead of "
                                          "splitting across two"}})
        return reply({"action": "finish", **self._finish_payload(observations)})

    # ---------------------------------------------------------------- helpers
    def _candidates(self, observations):
        for text in observations:
            try:
                payload = json.loads(text[len("OBSERVATION: "):])
            except ValueError:
                continue
            if isinstance(payload, dict) and "candidates" in payload:
                return payload["candidates"]
        return []

    def _pairs(self, observations):
        return [(c.get("ad"), c.get("scope")) for c in self._candidates(observations)
                if c.get("fundable")]

    def _default(self, observations):
        for text in observations:
            try:
                payload = json.loads(text[len("OBSERVATION: "):])
            except ValueError:
                continue
            if isinstance(payload, dict) and "ranked_default" in payload:
                return payload["ranked_default"]
        return []

    def _finish_payload(self, observations):
        accepted, unallocated = [], 0.0
        for text in observations:
            try:
                payload = json.loads(text[len("OBSERVATION: "):])
            except ValueError:
                continue
            if isinstance(payload, dict) and "accepted" in payload:
                accepted = payload["accepted"]
                unallocated = payload.get("unallocated_usd", 0.0)
        focus = accepted[0]["ad"] if accepted else None
        return {"plan": accepted, "unallocated_usd": unallocated,
                "path": "concentrate on the single best candidate",
                "focus_ad": focus, "element": "primary copy",
                "proposed_change": "Keep the current creative and test the opening line.",
                "justification": "The funded ad clears the client's protected limit at the cutoff.",
                "risk": ""}
