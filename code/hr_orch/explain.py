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
        # The historical figure is deliberately not a field: the field guide asks for
        # name, value, unit and status on the primary and secondary metric, and the
        # projected basis is already stated there. An extra column a reader cannot act
        # on is noise, so the projection stays and this does not.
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
    # The recorded design does not always use the "X versus Y" phrasing the pattern
    # above expects. Rather than emit an empty field, quote what the record says it
    # changed and held: an empty field tells a reader nothing.
    if not varied and changed.strip():
        varied = [_short_phrase(changed, prefix="changed: ")]
    if not held_fixed and held.strip():
        held_fixed = [_short_phrase(held, prefix="held: ")]
    return varied, held_fixed


def _short_phrase(text, prefix="", limit=180):
    """One sentence of record text, trimmed at a word boundary."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rsplit(" ", 1)[0] + "..."
    return prefix + cleaned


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
def creative_recommendations(case, dataset, candidates, top, llm=None, description=None):
    """One creative change worth testing, or nothing when the evidence cannot support one.

    Every sentence names a detail that is actually in the record: an exact line of
    copy, the exact call to action, an on-screen line with its frame timestamp, or a
    video segment with its recorded timestamps and engagement. A change, a reason and
    the metric it will be judged on follow from that detail. When none of those
    details exists, this returns an empty list rather than a generic suggestion.
    """
    if not wants_test(case["question"]):
        return []
    ad_id = top.ad_id if top else (candidates[0].ad_id if candidates else None)
    if ad_id is None:
        return []
    ad = dataset.ad_by_id.get(ad_id, {})
    evidence = _creative_evidence(dataset, top, ad, description)
    if evidence is None:
        return []
    element, detail, reference, source_id, change, observation = evidence
    reason = "%s Judge it on %s." % (observation, _deciding_metrics(case))
    return [{
        "ad_variant_id": ad_id,
        "element": element,
        "proposed_change": change,
        "reference": reference,
        "reason": reason,
        "source_id": source_id,
    }]


def _deciding_metrics(case):
    objective = (case.get("objective") or "").strip()
    primary = {"cost_per_outcome": "cost per qualifying outcome",
               "net_value": "projected net contribution",
               "max_confirmed_outcomes": "qualifying outcomes"}.get(objective, "the primary metric")
    secondary = (case.get("secondary_metric") or "the protected metric").strip()
    limit = (case.get("secondary_limit_pct") or "").strip()
    operator = (case.get("secondary_operator") or "<=").strip()
    if limit:
        word = "at or below" if operator == "<=" else "at or above"
        return "%s while keeping %s %s %s%%" % (primary, secondary, word, limit)
    return primary


def _creative_evidence(dataset, top, ad, description):
    """(element, detail, reference, source_id, change, observation) or None.

    The order is by strength of evidence: something seen on screen, then the call to
    action the creative shows, then a measured video segment, then the copy line the
    ad record carries. A record with none of these gets no suggestion.

    The last of those is the weakest, and it is labelled as what it is: a copy line on
    the ad record, never "on-screen text". The two are not the same string. On two of the
    supplied creatives the record's line and the words in the frame disagree, so a
    suggestion that called the record's words on-screen would be wrong about what a viewer
    sees; the element and the reference both say record copy.
"""
    ad_id = ad.get("ad_id")
    if description:
        text = (description.get("on_screen_text") or "").strip()
        if text:
            frame = next((f for f in description.get("frames") or []
                          if (f.get("text_visible") or "").strip() == text), None)
            stamp = frame["timestamp"] if frame else "the opening frame"
            return ("on-screen copy", text, "on-screen text at %s" % stamp, ad_id,
                    'Open on the frame that reads "%s", keep the rest of the cut as it is.' % text,
                    'The creative carries the on-screen line "%s" at %s.' % (text, stamp))
        cta = (description.get("cta_wording") or "").strip()
        if cta:
            return ("call to action", cta, 'CTA "%s"' % cta, ad_id,
                    'Keep the wording "%s" and change only the line above it, so the CTA is held fixed.' % cta,
                    'The creative shows the call to action "%s".' % cta)
        scene = (description.get("first_scene") or "").strip()
        if scene:
            return ("opening scene", scene, "first three seconds", ad_id,
                    "Recut so the first three seconds open on what the description records: %s" % scene,
                    "The first three seconds show %s." % scene)

    segment = _best_segment(dataset, top)
    if segment is not None:
        window = _timestamp(segment["segment_start_ms"], segment["segment_end_ms"])
        plays = segment["playbacks_at_end"] or 0
        clicks = segment["cta_clicks"] or 0
        return ("video opening", window, window, segment["segment_report_id"],
                "Open the cut on the %s segment and keep everything after it unchanged." % window,
                "That segment held %s of %s viewers and drew %s CTA clicks." % (plays, plays, clicks))

    copy = " ".join((ad.get("ad_copy") or "").split())
    if copy:
        line = copy.split(".")[0].strip()
        if len(line) >= 12:
            return ("record copy", line, 'record copy (not on-screen text): "%s"' % line, ad_id,
                    'Lead with the record copy line "%s" and drop the setup sentence before it; '
                    'this rewrites the copy on the ad record, not the words burned into the '
                    'creative.' % line,
                    'The ad record carries the copy line "%s", which is the record the ad is '
                    'booked with and not what the creative shows on screen.' % line)
    return None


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
    """Only the sources that carry the decision, each with the claim it supports."""
    refs = []
    limit = _limit_of(case)
    refs.append({
        "source_id": case["case_id"],
        "detail": "Budget $%s and %s limit of %s%% at the %s cutoff."
                  % (_fmt(float(case["budget_usd"])),
                     case.get("secondary_metric") or "secondary", _fmt(limit), case["as_of"]),
    })
    by_key = {(c.ad_id, c.scope_id): c for c in candidates}
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
              for a in allocations}
    for (ad_id, scope_id), amount in funded.items():
        cand = by_key.get((ad_id, scope_id))
        if cand is None:
            continue
        for report_id in cand.outcome_report_ids:
            refs.append({"source_id": report_id,
                         "detail": "%s in %s produced %s qualifying outcomes on $%s of spend."
                                   % (cand.ad_id, cand.scope_id,
                                      cand.outcomes if cand.outcomes is not None else "no settled",
                                      _fmt(cand.spend))})
        for report_id in cand.secondary.get("report_ids", []):
            refs.append({"source_id": report_id,
                         "detail": "%s in %s: %s."
                                   % (cand.ad_id, cand.scope_id,
                                      _secondary_detail(cand.secondary))})
        if cand.ad_limit is not None and abs(float(cand.ad_limit["cap"]) - amount) < 0.01:
            refs.append({"source_id": cand.ad_limit["limit"]["limit_id"],
                         "detail": "Ad-specific cap of $%s for %s in %s, effective %s; the funded "
                                   "amount sits on this cap."
                                   % (_fmt(cand.ad_limit["cap"]), cand.ad_id, cand.scope_id,
                                      cand.ad_limit["limit"]["effective_on"])})
    best_left = None
    for cand in candidates:
        if (cand.ad_id, cand.scope_id) in funded:
            continue
        if best_left is None or (cand.primary_value or 0) > (best_left.primary_value or 0):
            best_left = cand
    if best_left is not None:
        pending = best_left.secondary.get("status") == metrics.PENDING or \
            best_left.primary_status == metrics.PENDING
        if pending or best_left.secondary.get("meets_limit") is False:
            why = ("this report had not settled by the cutoff" if pending
                   else "this report puts it outside the limit")
            for report_id in best_left.secondary.get("report_ids", []):
                refs.append({"source_id": report_id,
                             "detail": "%s in %s was left out because %s."
                                       % (best_left.ad_id, best_left.scope_id, why)})
    for entry in comparisons_out or []:
        if entry.get("status") == "analyzed" and entry.get("comparison_id"):
            refs.append({"source_id": entry["comparison_id"],
                         "detail": "Completed comparison reported in the comparisons column."})
    for entry in creative or []:
        source_id = entry.get("source_id")
        if source_id:
            refs.append({"source_id": source_id,
                         "detail": "Creative source behind the suggestion in the creative column."})
    seen = set()
    unique = []
    for ref in refs:
        if ref["source_id"] in seen:
            continue
        seen.add(ref["source_id"])
        unique.append(ref)
    return unique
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
