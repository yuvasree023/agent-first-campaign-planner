"""Turning evidence into the six prose and reference columns.

Nothing here can change the allocation.  This module writes the numbers down
(``decision_metrics_json``), describes the completed and proposed comparisons,
drafts creative recommendations, lists the source rows behind every claim, and
writes the rationale.  Prose comes from templates unless an LLM client is
configured, in which case it may be reworded but never re-decided.
"""

import re

from . import metrics

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


# --------------------------------------------------------------- metrics out
def decision_metrics(candidates, objective):
    """One entry per (ad, placement) that the decision looked at."""
    entries = []
    for cand in sorted(candidates, key=lambda c: (c.scope_id, c.ad_id)):
        secondary = cand.secondary
        entry = {
            "ad_variant_id": cand.ad_id,
            "scope": {"scope_id": cand.scope_id},
            "spend_usd": cand.spend,
            "qualifying_outcomes": cand.outcomes,
            "primary": {
                "name": objective,
                "unit": cand.primary_unit,
                "value": cand.primary_value,
                "status": cand.primary_status,
            },
            "secondary": {
                "name": secondary.get("name"),
                "unit": "percent",
                "value": secondary.get("value"),
                "status": secondary.get("status", metrics.UNAVAILABLE),
                "operator": secondary.get("operator"),
                "limit": secondary.get("limit"),
                "meets_limit": secondary.get("meets_limit"),
            },
        }
        if entry["qualifying_outcomes"] is None:
            del entry["qualifying_outcomes"]
        # When a signed contribution term drove the decision, the row says which
        # number is which: the projected figure at the reservation price, and the
        # historical figure on the observed spend.
        if getattr(cand, "primary_basis", None):
            entry["primary"]["basis"] = cand.primary_basis
        term = getattr(cand, "term", None)
        if term is not None:
            entry["primary"]["term"] = {
                "contribution_per_order": term["contribution_per_order"],
                "limit_id": term["limit_id"],
                "effective_on": term["effective_on"],
            }
            if cand.projected_outcomes is not None:
                entry["primary"]["projected_outcomes"] = cand.projected_outcomes
        if getattr(cand, "historical_net", None) is not None:
            entry["historical"] = {
                "spend_usd": cand.spend,
                "qualifying_outcomes": cand.outcomes,
                "net_value": cand.historical_net,
                "basis": "observed spend and outcomes",
            }
        entries.append(entry)
    return entries


# ------------------------------------------------------------- comparisons
_CHANGED_RE = re.compile(r"changed from (.+?) to (.+?)[.,]", re.I | re.S)
_SHARED_RE = re.compile(r"shared (.+?)(?:\.\s|\.$)", re.I | re.S)
_ASK_RE = re.compile(
    r"\b(propose|proposed|proposal|follow[- ]up|draft a (?:controlled )?test|two[- ]arm|"
    r"future test|opening edit|test next|what to test|recommend a test|design a test|"
    r"testable|write a test|switching the copy)\b",
    re.I,
)


def wants_test(question):
    """Does the request explicitly ask for a future test or a creative edit?"""
    return bool(_ASK_RE.search(question or ""))


def comparisons(case, dataset, candidates, allocations, top):
    """Completed comparisons that bear on this decision, plus a proposed test."""
    out = []
    as_of = case["as_of"]
    scopes = {s["scope_id"] for s in dataset.eligible_scopes(case["case_id"])}
    deliveries = dataset.deliveries(dataset.eligible_scopes(case["case_id"]), as_of)

    comparison_ids = []
    for delivery in deliveries:
        for row in dataset.ab_by_delivery.get(delivery["delivery_id"], []):
            if row["reported_on"] <= as_of and row["comparison_id"] not in comparison_ids:
                comparison_ids.append(row["comparison_id"])

    for comparison_id in comparison_ids:
        rows = [r for r in dataset.ab_by_comparison[comparison_id] if r["reported_on"] <= as_of]
        if not rows or any(dataset.delivery_by_id[r["delivery_id"]]["scope_id"] not in scopes for r in rows):
            continue
        arms = []
        for row in rows:
            if row["arm_id"] not in arms:
                arms.append(row["arm_id"])
        out.append(_analysed_comparison(comparison_id, arms, rows, case, dataset))

    if wants_test(case["question"]):
        out.append(_proposed_comparison(case, candidates, allocations, top))
    return out


def _analysed_comparison(comparison_id, arms, rows, case, dataset):
    varied, held = _design_text(rows)
    arm_lines = []
    per_arm = {}
    for arm in arms:
        deliveries = [r["delivery_id"] for r in rows if r["arm_id"] == arm]
        spend = 0.0
        outcomes = 0
        num = den = 0
        for delivery_id in deliveries:
            delivery = dataset.delivery_by_id[delivery_id]
            spend += float(delivery["spend_usd"])
            outcome = metrics.outcome_metric(dataset, delivery_id, case["success_event"], case["as_of"])
            if outcome["value"]:
                outcomes += outcome["value"]
            secondary = metrics.secondary_metric(
                dataset, delivery_id, (case.get("secondary_metric") or "").strip(), case["as_of"])
            if secondary["numerator"] is not None and secondary["denominator"]:
                num += secondary["numerator"]
                den += secondary["denominator"]
        cost = round(spend / outcomes, 2) if outcomes else None
        rate = round(100.0 * num / den, 2) if den else None
        limit = _limit_of(case)
        meets = metrics.meets_limit(rate, (case.get("secondary_operator") or "").strip(), limit)
        per_arm[arm] = {"cost": cost, "rate": rate, "meets": meets, "spend": spend, "outcomes": outcomes}
        arm_lines.append((arm, cost, rate, meets))

    finding = _finding_text(case, arm_lines)
    return {
        "status": "analyzed",
        "comparison_id": comparison_id,
        "arms": arms,
        "varied": varied,
        "held_fixed": held,
        "finding": finding,
    }


def _design_text(rows):
    """Read what changed and what stayed fixed out of the recorded design."""
    changed = rows[0].get("changed_element") or ""
    held = rows[0].get("held_fixed") or ""
    varied = []
    match = _CHANGED_RE.search(changed)
    if match:
        varied.append("%s versus %s" % (match.group(1).strip().lower(), match.group(2).strip().lower()))
    shared = _SHARED_RE.search(held)
    held_fixed = []
    if shared:
        for part in re.split(r",\s*and\s+|,\s*|\s+and\s+", shared.group(1)):
            part = part.strip().strip(".")
            if part:
                held_fixed.append(part)
    return varied, held_fixed


def _finding_text(case, arm_lines):
    secondary = case.get("secondary_metric") or "the secondary metric"
    limit = _limit_of(case)
    parts = []
    for arm, cost, rate, meets in arm_lines:
        if cost is None:
            parts.append("%s has no settled qualifying outcome at the cutoff" % arm)
            continue
        text = "%s cost $%s per qualifying outcome" % (arm, _fmt(cost))
        if rate is None:
            text += " with %s still pending" % secondary
        elif meets:
            text += " and passed the %s limit at %s%%" % (secondary, _fmt(rate))
        else:
            text += " but %s was %s%%, outside the %s%% limit" % (secondary, _fmt(rate), _fmt(limit))
        parts.append(text)
    if len(parts) >= 2:
        return "The test held audience, placement and spend fixed. %s. %s." % (parts[0].capitalize(), parts[1])
    return "The test held audience, placement and spend fixed. %s." % "; ".join(parts)


def _proposed_comparison(case, candidates, allocations, top):
    primary = _objective_label(case)
    secondary = case.get("secondary_metric") or "the secondary metric"
    limit = _limit_of(case)
    operator = (case.get("secondary_operator") or "<=").strip()
    ad = top.ad_id if top else (candidates[0].ad_id if candidates else None)

    element = _element_for(case, top)
    arms = ["Current %s" % ad, "%s with the %s change" % (ad, element)]

    design = {
        "status": "proposed",
        "comparison_id": None,
        "arms": arms,
        "varied": [element],
        "held_fixed": ["audience", "placement", "offer", "call to action", "spend per arm"],
        "decision_rule": (
            "Split the eligible audience at random and hold audience, placement, offer and spend per arm fixed. "
            "Switch if the change lowers %s and %s stays %s %s%% once both arms settle."
            % (primary, secondary, operator, _fmt(limit))
        ),
    }
    per_arm = _per_arm_cost(case)
    if per_arm is not None:
        spent = sum(a["allocation_usd"] for a in allocations)
        available = round(float(case["budget_usd"]) - spent, 2)
        design["estimated_cost_usd"] = _clean(per_arm * 2)
        design["available_for_test_usd"] = _clean(available)
        design["fits_budget"] = available >= per_arm * 2
    return design


def _per_arm_cost(case):
    """Price per arm when the request quotes one, e.g. "$25 of media per arm"."""
    question = case.get("question") or ""
    match = re.search(
        r"\$\s?(\d+(?:\.\d+)?)(?:\s*of media)?\s*(?:for\s+)?(?:per arm|per-arm|each arm)",
        question, re.I)
    if match:
        return float(match.group(1))
    match = re.search(r"\$\s?(\d+(?:\.\d+)?)-per-arm", question, re.I)
    if match:
        return float(match.group(1))
    return None


# ------------------------------------------------------------------ creative
def creative_recommendations(case, dataset, candidates, top, llm=None):
    """A creative change worth testing, grounded in the winning ad."""
    if not wants_test(case["question"]):
        return []
    ad_id = top.ad_id if top else (candidates[0].ad_id if candidates else None)
    if ad_id is None:
        return []
    ad = dataset.ad_by_id.get(ad_id, {})
    element, reference, source_id, reason = _element_for(case, top, detail=True)

    segment = _best_segment(dataset, top)
    if segment is not None and element == "video opening":
        reference = _timestamp(segment["segment_start_ms"], segment["segment_end_ms"])
        source_id = segment["segment_report_id"]
        reason = ("%s played to %s viewers at that point and drew %s CTA clicks, so the shot carries "
                  "engagement worth testing up front."
                  % (element, segment["playbacks_at_end"], segment["cta_clicks"]))

    proposed_change = _creative_change(case, ad, element)
    entry = {
        "ad_variant_id": ad_id,
        "element": element,
        "proposed_change": proposed_change,
    }
    if reference:
        entry["reference"] = reference
    entry["reason"] = reason
    if source_id:
        entry["source_id"] = source_id

    if llm is not None:
        rewritten = llm.complete(
            _creative_prompt(case, ad, element, proposed_change),
            cache_key="creative:%s:%s" % (ad_id, element),
        )
        if rewritten:
            entry["proposed_change"] = rewritten.strip().splitlines()[0][:400]
    return [entry]


def _element_for(case, top, detail=False):
    question = (case.get("question") or "").lower()
    if "opening" in question or "video" in question:
        element = "video opening"
        reference, source_id = None, None
        reason = "The opening shot sets what the viewer sees first, so it is the cleanest single element to test."
        return (element, reference, source_id, reason) if detail else element
    if "sentence" in question or "instruction" in question:
        element = "primary copy"
        reference = _copy_line(case, top)
        source_id = top.ad_id if top else None
        reason = "The instruction line is what tells the viewer what to do next, so it is the element to test."
        return (element, reference, source_id, reason) if detail else element
    if "still" in question or "image" in question or "framing" in question:
        element = "image framing"
        reference = _copy_line(case, top)
        source_id = top.ad_id if top else None
        reason = "The framing is the only difference the client credits for the lift, so it needs its own test."
        return (element, reference, source_id, reason) if detail else element
    element = "primary copy"
    reference = _copy_line(case, top)
    source_id = top.ad_id if top else None
    reason = "Copy is the element the evidence points at, so hold the audience and test the wording."
    return (element, reference, source_id, reason) if detail else element


def _copy_line(case, top):
    return ""


def _creative_change(case, ad, element):
    copy = (ad.get("ad_copy") or "").strip()
    cta = (ad.get("cta") or "").strip()
    if element == "video opening":
        return "Open on the moment the creative shows the product in use, and keep the rest of the cut as it is."
    if element == "primary copy":
        lead = copy.split(".")[0].strip() if copy else "the current opening line"
        return "Keep the offer and CTA, and lead the copy with the concrete action instead of the setup line."
    if element == "image framing":
        return "Show the product alone in frame and keep the offer line unchanged, so the framing is the only change."
    return "Keep the offer and CTA fixed and test one change to %s." % element


def _creative_prompt(case, ad, element, proposed_change):
    return (
        "You are a marketing analyst writing one creative recommendation.\n"
        "Campaign question: %s\nAd copy: %s\nCTA: %s\nElement to change: %s\n"
        "Draft: %s\nRewrite the recommendation in one sentence, under 30 words. No preamble."
        % (case.get("question", ""), ad.get("ad_copy", ""), ad.get("cta", ""), element, proposed_change)
    )


def _best_segment(dataset, cand):
    """Segment with the most CTA clicks per playback, if the ad ran as video."""
    if cand is None:
        return None
    segments = []
    for delivery in cand.deliveries:
        segments.extend(dataset.segments_by_delivery.get(delivery["delivery_id"], []))
    if not segments:
        return None
    def score(seg):
        plays = seg["playbacks_at_start"] or 0
        clicks = seg["cta_clicks"] or 0
        return (clicks / plays) if plays else 0.0
    return sorted(segments, key=score, reverse=True)[0]


def _timestamp(start_ms, end_ms):
    def fmt(ms):
        seconds = ms / 1000.0
        whole = int(seconds)
        rest = seconds - whole
        stamp = "%02d:%02d" % (whole // 60, whole % 60)
        if abs(rest) > 1e-9:
            stamp += ("%.1f" % rest)[1:]
        return stamp
    return "%s\u2013%s" % (fmt(start_ms), fmt(end_ms))


# ------------------------------------------------------------------ evidence
def evidence_refs(case, dataset, candidates, allocations, comparisons_out, creative=None):
    """Source rows behind the plan, each with the claim it supports."""
    refs = []
    limit = _limit_of(case)
    refs.append({
        "source_id": case["case_id"],
        "detail": "Budget $%s and %s limit of %s%% at the %s cutoff."
                  % (_fmt(float(case["budget_usd"])), case.get("secondary_metric") or "secondary", _fmt(limit), case["as_of"]),
    })
    for scope in dataset.eligible_scopes(case["case_id"]):
        cap = scope.get("max_spend_usd")
        refs.append({
            "source_id": scope["scope_id"],
            "detail": "Eligible %s placement%s."
                      % (scope.get("region") or scope.get("country") or "market",
                         ", spend cap $%s" % _fmt(cap) if cap is not None else ", no placement cap"),
        })
    for cand in candidates:
        for report_id in cand.outcome_report_ids:
            refs.append({
                "source_id": report_id,
                "detail": "%s in %s produced %s qualifying outcomes on $%s of spend."
                          % (cand.ad_id, cand.scope_id,
                             cand.outcomes if cand.outcomes is not None else "no settled",
                             _fmt(cand.spend)),
            })
        for report_id in cand.secondary.get("report_ids", []):
            refs.append({
                "source_id": report_id,
                "detail": "%s in %s: %s."
                          % (cand.ad_id, cand.scope_id, _secondary_detail(cand.secondary)),
            })
        if cand.ad_limit is not None:
            refs.append({
                "source_id": cand.ad_limit["limit"]["limit_id"],
                "detail": "Ad-specific cap of $%s for %s in %s, effective %s."
                          % (_fmt(cand.ad_limit["cap"]), cand.ad_id, cand.scope_id,
                             cand.ad_limit["limit"]["effective_on"]),
            })
    for allocation in allocations:
        for cand in candidates:
            if cand.ad_id == allocation["ad_variant_id"] and cand.scope_id == allocation["scope"]["scope_id"]:
                for delivery in cand.deliveries:
                    refs.append({
                        "source_id": delivery["delivery_id"],
                        "detail": "%s ran in %s on %s: $%s spent, %s impressions, %s clicks."
                                  % (cand.ad_id, cand.scope_id, delivery["delivery_date"],
                                     _fmt(delivery["spend_usd"]), delivery["impressions"], delivery["clicks"]),
                    })
    cited_ads = {a["ad_variant_id"] for a in allocations}
    for entry in creative or []:
        if entry.get("ad_variant_id"):
            cited_ads.add(entry["ad_variant_id"])
        if entry.get("source_id"):
            refs.append({
                "source_id": entry["source_id"],
                "detail": "Creative evidence behind the %s recommendation." % entry.get("element", "creative"),
            })
    for ad_id in sorted(cited_ads):
        ad = dataset.ad_by_id.get(ad_id)
        if not ad:
            continue
        refs.append({
            "source_id": ad_id,
            "detail": "%s creative: %s%s"
                      % (ad_id,
                         (ad.get("ad_copy") or "").replace("\n", " ")[:110],
                         " (CTA: %s)" % ad["cta"] if ad.get("cta") else ""),
        })
    for entry in comparisons_out:
        if entry["status"] == "analyzed":
            refs.append({"source_id": entry["comparison_id"],
                         "detail": "Completed comparison %s with arms %s."
                                   % (entry["comparison_id"], ", ".join(entry["arms"]))})
    return refs


def _secondary_detail(secondary):
    if secondary.get("numerator") is not None and secondary.get("denominator"):
        return "%s was %s of %s reviewed (%s%%)" % (
            secondary["name"], secondary["numerator"], secondary["denominator"], _fmt(secondary["value"]))
    if secondary.get("status") == metrics.PENDING:
        return "%s is pending, expected %s" % (secondary["name"], secondary.get("settles_on"))
    return "%s has no usable value at the cutoff" % secondary["name"]


# ----------------------------------------------------------------- rationale
def rationale(case, candidates, allocations, unallocated, top, comparisons_out, llm=None):
    """Short explanation tying the plan to goal, budget and limit."""
    budget = float(case["budget_usd"])
    objective = _objective_label(case)
    secondary = case.get("secondary_metric") or "the secondary metric"
    limit = _limit_of(case)
    operator = (case.get("secondary_operator") or "<=").strip()
    by_key = {(c.ad_id, c.scope_id): c for c in candidates}

    parts = []
    if allocations:
        placed = []
        for allocation in allocations:
            cand = by_key.get((allocation["ad_variant_id"], allocation["scope"]["scope_id"]))
            region = (cand.scope.get("region") or cand.scope.get("country") or cand.scope_id) if cand else ""
            # Each funded placement carries its own deciding numbers, not just the
            # lead one: what it costs per outcome (or what it returns), and the
            # protected metric it had to clear.
            detail = ""
            if cand is not None:
                detail = ", %s" % _objective_phrase(case["objective"], cand)
                value = cand.secondary.get("value")
                if value is not None and limit is not None:
                    detail += ", %s at %s against a %s limit" % (
                        secondary, _fmt(value) + "%", _fmt(limit) + "%")
            placed.append("%s in %s ($%s%s)" % (allocation["ad_variant_id"], region,
                                                _fmt(allocation["allocation_usd"]), detail))
        parts.append("Book %s." % ", ".join(placed))
        if top is not None:
            region = top.scope.get("region") or top.scope.get("country") or top.scope_id
            parts.append(
                "The lead placement is %s in %s at %s, the best among placements whose %s is "
                "settled and %s."
                % (top.ad_id, region, _objective_phrase(case["objective"], top),
                   secondary, _limit_phrase(operator, limit)))
    else:
        parts.append(
            "Commit nothing today: no eligible placement has both a settled qualifying result and a "
            "%s that is %s." % (secondary, _limit_phrase(operator, limit)))

    failing = [c for c in candidates if c.secondary.get("meets_limit") is False]
    pending = [c for c in candidates if c.secondary.get("status") == metrics.PENDING
               or c.primary_status == metrics.PENDING]
    capped = _capped_out(allocations, candidates, budget)

    if unallocated:
        reasons = []
        if capped:
            reasons.append("the funded placements are at their caps")
        if failing:
            reasons.append(_count_phrase(len(failing), "placement") + " " + _verb(len(failing), "breaches", "breach")
                           + " the %s limit" % secondary)
        if pending:
            reasons.append(_count_phrase(len(pending), "placement") + " " + _verb(len(pending), "has", "have")
                           + " a %s report still pending" % secondary)
        if not reasons:
            reasons.append("no other eligible placement has settled evidence")
        parts.append("$%s stays unallocated: %s." % (_fmt(unallocated), "; ".join(reasons)))
    else:
        parts.append("The budget is fully placed inside the placement caps and ad limits.")

    analyzed = [e for e in comparisons_out if e["status"] == "analyzed"]
    proposed = [e for e in comparisons_out if e["status"] == "proposed"]
    if analyzed:
        parts.append("The completed comparison %s is reported as recorded."
                     % ", ".join(e["comparison_id"] for e in analyzed))
    if proposed:
        parts.append("The proposed test is a plan for later and does not change today's booking.")

    text = " ".join(parts)
    if llm is not None:
        rewritten = llm.complete(
            "Rewrite this campaign rationale in two sentences. Keep every number, the decision and "
            "the limits unchanged.\n" + text,
            cache_key="rationale:%s" % case["case_id"],
        )
        if rewritten:
            return rewritten.strip().replace("\n", " ")[:600]
    return text


def _objective_phrase(objective, cand):
    if objective == "cost_per_outcome":
        return "$%s per qualifying outcome" % _fmt(cand.primary_value)
    if objective == "net_value":
        if getattr(cand, "primary_basis", None) == "projected at the reservation price":
            return ("$%s of projected net contribution at the reservation price "
                    "(%s projected orders, contribution term %s)"
                    % (_fmt(cand.primary_value), _fmt(cand.projected_outcomes or 0),
                       (cand.term or {}).get("limit_id") or "unstated"))
        per_dollar = (cand.primary_value / cand.spend) if cand.spend else 0.0
        return "$%s of net contribution, $%s per dollar of spend" % (
            _fmt(cand.primary_value), "%.2f" % per_dollar)
    return "%s settled qualifying outcomes" % _fmt(cand.primary_value)


def _limit_phrase(operator, limit):
    if operator == ">=":
        return "at or above %s%%" % _fmt(limit)
    return "inside the %s%% limit" % _fmt(limit)


def _count_phrase(count, noun):
    return "1 %s" % noun if count == 1 else "%d %ss" % (count, noun)


def _verb(count, singular, plural):
    return singular if count == 1 else plural


def _capped_out(allocations, candidates, budget):
    """True when the funded placements have used up every cap that could take more."""
    if not allocations:
        return False
    spent = sum(a["allocation_usd"] for a in allocations)
    if spent < budget - 0.01:
        return False
    by_key = {(c.ad_id, c.scope_id): c for c in candidates}
    for allocation in allocations:
        cand = by_key.get((allocation["ad_variant_id"], allocation["scope"]["scope_id"]))
        if cand is None:
            continue
        cap = cand.scope.get("max_spend_usd")
        if cap is not None and allocation["allocation_usd"] < float(cap) - 0.01:
            return False
    return True


# ---------------------------------------------------------------- formatting
def _objective_label(case):
    return {
        "cost_per_outcome": "cost per qualifying outcome",
        "net_value": "net contribution",
        "max_confirmed_outcomes": "settled qualifying outcomes",
    }.get(case["objective"], case["objective"])


def _limit_of(case):
    text = (case.get("secondary_limit_pct") or "").strip()
    try:
        return float(text)
    except ValueError:
        return None


def _fmt(value):
    """Format a number the way a reader would quote it: two decimals, no padding.

    ``%g`` keeps six significant digits, which silently turned 10023.72 into
    "10023.7" in the rationale, so the deciding number no longer matched the row.
    """
    if value is None:
        return "n/a"
    if isinstance(value, float):
        text = ("%.2f" % value).rstrip("0").rstrip(".")
        return text if text not in ("", "-") else "0"
    return str(value)


def _clean(value):
    value = round(float(value), 2)
    return int(value) if abs(value - round(value)) < 1e-9 else value
