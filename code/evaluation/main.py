#!/usr/bin/env python3
"""Evaluator for the campaign agent.

Re-checks every plan in a generated ``output.csv`` against the request, the
dataset and the published contract.  It reads the CSV, reloads the supplied
files, and recomputes the metrics, caps and allocation with its own code rather
than calling the agent's metric functions.  It does share the dataset loader
(``hr_orch/data.py``), so a pass shows internal consistency with these rules,
not external correctness.

Checks, per case:

    budget      allocations plus unallocated equal the request budget
    eligibility every funded placement belongs to the case and is eligible
    caps        no funded amount breaks a placement cap or an ad limit
    cutoff      nothing cited or funded was published after ``as_of``
    metrics     primary and secondary values recompute from the source rows,
                statuses follow ``settles_on``, and ``meets_limit`` follows the
                operator and limit
    consistency every funded (ad, placement) is reported in decision_metrics
                with a settled primary result and a limit that is not failing
    comparisons analyzed tests exist and were published by the cutoff;
                proposed tests carry a null id and a decision rule
    evidence    every cited source id exists and belongs to this case's data
    shape       each JSON cell is an array and the rationale is not empty

Usage:
    python3 code/main.py                     # writes output.csv
    python3 code/evaluation/main.py          # writes evaluation/evaluation.md
"""

import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)

from hr_orch.data import Dataset  # noqa: E402


def evaluate(output_path, dataset_dir, requests_name="marketing_requests.csv"):
    dataset = Dataset(dataset_dir)
    with open(os.path.join(dataset_dir, requests_name), newline="", encoding="utf-8") as fh:
        requests = {r["case_id"]: r for r in csv.DictReader(fh)}
    with open(output_path, newline="", encoding="utf-8") as fh:
        plans = {r["case_id"]: r for r in csv.DictReader(fh)}

    verdicts = []
    for case_id, case in requests.items():
        plan = plans.get(case_id)
        if plan is None:
            verdicts.append((case_id, "FAIL", ["no row in output.csv"]))
            continue
        problems = check_case(dataset, case, plan)
        verdicts.append((case_id, "PASS" if not problems else "REVIEW", problems))
    return dataset, verdicts


def check_case(dataset, case, plan):
    problems = []
    as_of = case["as_of"]
    budget = float(case["budget_usd"])
    scopes = {s["scope_id"]: s for s in dataset.eligible_scopes(case["case_id"])}
    ad_campaign = {a["ad_id"]: a["campaign_id"] for a in dataset.tables["ads"]}

    allocations = json.loads(plan["allocations_json"])
    metrics_rows = json.loads(plan["decision_metrics_json"])
    comparisons = json.loads(plan["comparisons_json"])
    evidence = json.loads(plan["evidence_refs_json"])
    creative = json.loads(plan.get("creative_recommendations_json") or "[]")

    # --- budget
    try:
        unallocated = float(plan["unallocated_budget_usd"])
    except (TypeError, ValueError):
        problems.append("unallocated_budget_usd is not a number")
        unallocated = None
    total = round(sum(float(a.get("allocation_usd") or 0) for a in allocations), 2)
    if unallocated is not None and abs(total + unallocated - budget) > 0.011:
        problems.append("budget does not reconcile: %.2f allocated + %.2f unallocated vs %.2f"
                        % (total, unallocated, budget))
    if unallocated is not None and unallocated < -0.011:
        problems.append("negative unallocated budget")

    # --- eligibility and caps
    per_scope = {}
    per_ad_scope = {}
    for allocation in allocations:
        ad_id = allocation.get("ad_variant_id")
        scope_id = (allocation.get("scope") or {}).get("scope_id")
        amount = float(allocation.get("allocation_usd") or 0)
        if amount <= 0:
            problems.append("non-positive allocation for %s/%s" % (ad_id, scope_id))
        if scope_id not in scopes:
            problems.append("funded placement %s is not an eligible scope for this case" % scope_id)
            continue
        if ad_campaign.get(ad_id) != case["campaign_id"]:
            problems.append("funded ad %s is not from campaign %s" % (ad_id, case["campaign_id"]))
        per_scope[scope_id] = round(per_scope.get(scope_id, 0.0) + amount, 2)
        per_ad_scope[(scope_id, ad_id)] = round(per_ad_scope.get((scope_id, ad_id), 0.0) + amount, 2)

    for scope_id, spent in per_scope.items():
        cap = scopes[scope_id].get("max_spend_usd")
        if cap is not None and spent > float(cap) + 0.011:
            problems.append("placement %s funded %.2f over its cap %.2f" % (scope_id, spent, cap))
    for (scope_id, ad_id), spent in per_ad_scope.items():
        limit = dataset.ad_limit_cap(ad_id, scope_id, as_of)
        if limit is not None and spent > limit["cap"] + 0.011:
            problems.append("ad %s in %s funded %.2f over its limit %.2f"
                            % (ad_id, scope_id, spent, limit["cap"]))

    # --- cutoff: every funded delivery must have run by as_of
    for allocation in allocations:
        scope_id = (allocation.get("scope") or {}).get("scope_id")
        ad_id = allocation.get("ad_variant_id")
        deliveries = [d for d in dataset.deliveries_by_scope.get(scope_id, []) if d["ad_id"] == ad_id]
        if not deliveries:
            problems.append("no delivery for funded %s in %s" % (ad_id, scope_id))
        elif not any(d["delivery_date"] <= as_of for d in deliveries):
            problems.append("funded %s in %s has no delivery by the cutoff" % (ad_id, scope_id))

    # --- metrics recomputation
    reported = {}
    for entry in metrics_rows:
        key = (entry["ad_variant_id"], entry["scope"]["scope_id"])
        reported[key] = entry
        problems.extend(_check_metric_entry(dataset, case, entry, as_of))

    # --- economics: a funded booking must have evidence of a gain
    problems.extend(_check_economics(dataset, case, allocations, budget, as_of, reported,
                                     evidence))

    for allocation in allocations:
        key = (allocation["ad_variant_id"], allocation["scope"]["scope_id"])
        entry = reported.get(key)
        if entry is None:
            problems.append("funded %s/%s is missing from decision_metrics" % key)
            continue
        primary = entry.get("primary") or {}
        secondary = entry.get("secondary") or {}
        if primary.get("status") != "confirmed":
            problems.append("funded %s/%s has primary status %s" % (key[0], key[1], primary.get("status")))
        if secondary.get("meets_limit") is False:
            problems.append("funded %s/%s fails the secondary limit" % key)

    # --- comparisons
    for entry in comparisons:
        status = entry.get("status")
        if status == "analyzed":
            comparison_id = entry.get("comparison_id")
            rows = dataset.ab_by_comparison.get(comparison_id, [])
            if not rows:
                problems.append("comparison %s does not exist" % comparison_id)
            elif not any(r["reported_on"] <= as_of for r in rows):
                problems.append("comparison %s was published after the cutoff" % comparison_id)
            if not entry.get("finding"):
                problems.append("analyzed comparison %s has no finding" % comparison_id)
            else:
                problems.extend(_check_finding_support(entry, rows, as_of, dataset))
        elif status == "proposed":
            if entry.get("comparison_id") is not None:
                problems.append("proposed comparison should have a null id")
            if not entry.get("decision_rule"):
                problems.append("proposed comparison has no decision rule")
            if not entry.get("held_fixed"):
                problems.append("proposed comparison does not say what stays fixed")
        else:
            problems.append("unknown comparison status %r" % status)

    # --- creative suggestions have to cite a detail that exists in the records
    problems.extend(_check_creative_evidence(dataset, case, creative))

    # --- evidence
    known = _source_index(dataset)
    if not evidence:
        problems.append("no evidence cited")
    for ref in evidence:
        source_id = ref.get("source_id")
        if not ref.get("detail"):
            problems.append("evidence %s has no detail" % source_id)
        if source_id == case["case_id"]:
            continue
        record = known.get(source_id)
        if record is None:
            problems.append("cited source %s does not exist" % source_id)
            continue
        reported_on = record.get("reported_on") or record.get("delivery_date")
        if reported_on and reported_on > as_of:
            problems.append("cited source %s was published after the cutoff" % source_id)

    if not plan.get("rationale", "").strip():
        problems.append("empty rationale")

    # --- a net_value row has to use the contribution term it decided on
    problems.extend(_check_net_value_terms(dataset, case, reported, as_of))

    # --- the rationale has to agree with the row it sits on
    from evaluation.rationale_check import check_row as check_rationale
    problems.extend(check_rationale(plan))

    # --- allocation quality: a better fundable ad may not be skipped, and
    #     fundable budget may not be left unused, without a cited reason
    problems.extend(_check_allocation_quality(dataset, case, allocations, unallocated,
                                              plan.get("rationale") or "", as_of))
    return problems


QUOTED_UNIT_RE = re.compile(
    r"\$\s?([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+[a-z][a-z ]{0,24}?\s+)?(?:for|:)\s*(ad_[0-9]+)", re.I)

CITED_SOURCE_RE = re.compile(r"\b((?:outcome|secondary)-report_[0-9]+|ad-limit_[0-9]+|ab_[0-9]+)\b")


def _cited_sources(text, known):
    """The sources a rationale actually names, keeping only ids that exist."""
    return {sid for sid in CITED_SOURCE_RE.findall(text or "") if sid in known}


def _latest(rows, as_of, date_key="reported_on"):
    """The newest row that was visible at the cutoff, or None."""
    seen = [r for r in rows if (r.get(date_key) or "") <= as_of]
    if not seen:
        return None
    return sorted(seen, key=lambda r: r.get(date_key) or "")[-1]


def _meets(value, operator, limit):
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit - 1e-9
    if operator == ">":
        return value > limit + 1e-9
    return abs(value - limit) <= 1e-9


def _rebuild_candidates(dataset, case):
    """What the cutoff evidence supports, rebuilt here from the raw tables.

    This does not call the allocator: the deliveries, the outcome counts, the
    protected metric, the ad limits and the ranking are all computed from the
    dataset rows, so a shared mistake in the planner cannot hide from the check.
    """
    as_of = case["as_of"]
    objective = case.get("objective")
    event = case.get("success_event")
    metric_name = (case.get("secondary_metric") or "").strip().lower()
    operator = (case.get("secondary_operator") or "").strip()
    limit = float(case["secondary_limit_pct"]) if case.get("secondary_limit_pct") else None
    unit = float(case.get("outcome_value_usd") or 0) - float(case.get("incentive_cost_usd") or 0)
    quoted = {}
    if not case.get("outcome_value_usd"):
        for amount, ad_id in QUOTED_UNIT_RE.findall(case.get("question") or ""):
            try:
                quoted.setdefault(ad_id, float(amount))
            except ValueError:
                continue

    grouped = {}
    for scope in dataset.eligible_scopes(case["case_id"]):
        for delivery in dataset.deliveries_by_scope.get(scope["scope_id"], []):
            if delivery["delivery_date"] <= as_of:
                grouped.setdefault((delivery["ad_id"], scope["scope_id"]), []).append(delivery)

    out = []
    for (ad_id, scope_id), group in grouped.items():
        spend = round(sum(float(d["spend_usd"]) for d in group), 2)
        outcomes = 0
        report_ids = []
        settled = True
        for delivery in group:
            rows = [r for r in dataset.outcomes_by_delivery.get(delivery["delivery_id"], [])
                    if r["event"] == event]
            report = _latest(rows, as_of)
            if report is None or report.get("count") is None:
                settled = False
                continue
            outcomes += int(report["count"])
            report_ids.append(report["report_id"])

        secondary_ok, secondary_value, secondary_ids = None, None, []
        if metric_name:
            numerator = denominator = 0
            have = False
            for delivery in group:
                rows = [r for r in dataset.secondary_by_delivery.get(delivery["delivery_id"], [])
                        if (r.get("metric") or "").strip().lower() == metric_name]
                report = _latest(rows, as_of)
                if report is None:
                    continue
                secondary_ids.append(report["report_id"])
                if report.get("numerator") is not None and report.get("denominator"):
                    numerator += float(report["numerator"])
                    denominator += float(report["denominator"])
                    have = True
            if have and denominator:
                secondary_value = round(100.0 * numerator / denominator, 2)
                secondary_ok = _meets(secondary_value, operator, limit)

        limits = [r for r in dataset.limits_by_scope.get(scope_id, [])
                  if r["ad_id"] == ad_id and r["reported_on"] <= as_of
                  and r["effective_on"] <= as_of]
        cap = None
        if limits:
            limits.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
            last = limits[-1]
            cap = float(last["max_spend_usd"] if last["max_spend_usd"] is not None
                        else last["remaining_capacity"])
            report_ids.append(last["limit_id"])

        fundable = settled and (not metric_name or secondary_ok is True) and (cap is None or cap > 0)
        if objective == "cost_per_outcome":
            value = round(spend / outcomes, 2) if outcomes else None
            key = value if value is not None else float("inf")
            fundable = fundable and outcomes > 0
        elif objective == "max_confirmed_outcomes":
            key = -outcomes
        else:
            per_unit = unit if case.get("outcome_value_usd") else (
                quoted.get(ad_id, 0.0) - float(case.get("incentive_cost_usd") or 0))
            value = round(outcomes * per_unit - spend, 2)
            key = -(value / spend) if spend else float("-inf")
            if value <= 0:
                fundable = False
        out.append({"ad": ad_id, "scope": scope_id, "spend": spend, "outcomes": outcomes,
                    "report_ids": report_ids, "secondary_ok": secondary_ok, "cap": cap,
                    "fundable": fundable, "key": key})
    out.sort(key=lambda c: (c["key"], c["scope"], c["ad"]))
    return out


def _check_finding_support(entry, rows, as_of, dataset=None):
    """An analyzed finding has to quote a number its own comparison records support."""
    problems = []
    finding = entry.get("finding") or ""
    numbers = {round(float(n), 2) for n in re.findall(r"[0-9]+(?:\.[0-9]+)?", finding)}
    if not numbers:
        return ["comparison %s has a finding with no numbers in it" % entry.get("comparison_id")]
    expanded = []
    for row in rows:
        expanded.append(row)
        delivery_id = row.get("delivery_id")
        for delivery in dataset.tables["delivery_report"]:
            if delivery.get("delivery_id") == delivery_id:
                expanded.append(delivery)
        for table in ("outcome_reports", "secondary_reports"):
            for report in dataset.tables[table]:
                if report.get("delivery_id") == delivery_id:
                    expanded.append(report)
    rows = expanded
    allowed = set()
    for row in rows:
        for key in ("clicks", "interactions", "impressions", "video_starts", "spend_usd",
                    "count", "numerator", "denominator", "playbacks_at_start",
                    "playbacks_at_end", "cta_clicks"):
            value = row.get(key)
            if isinstance(value, (int, float)):
                allowed.add(round(float(value), 2))
        spend = row.get("spend_usd")
        count = row.get("count")
        if isinstance(spend, (int, float)) and isinstance(count, (int, float)) and count:
            allowed.add(round(float(spend) / float(count), 2))
        clicks = row.get("clicks")
        impressions = row.get("impressions")
        if isinstance(clicks, (int, float)) and isinstance(impressions, (int, float)) and impressions:
            allowed.add(round(100.0 * clicks / impressions, 2))
        numerator = row.get("numerator")
        denominator = row.get("denominator")
        if isinstance(numerator, (int, float)) and isinstance(denominator, (int, float)) and denominator:
            allowed.add(round(100.0 * numerator / denominator, 2))
    near = set()
    for value in allowed:
        near.update({value, round(value - 0.01, 2), round(value + 0.01, 2)})
    if not (numbers & near):
        problems.append("comparison %s has a finding whose numbers none of its records support"
                        % entry.get("comparison_id"))
    return problems


def _stamp(ms):
    seconds = ms / 1000.0
    whole = int(seconds)
    rest = seconds - whole
    out = "%02d:%02d" % (whole // 60, whole % 60)
    if abs(rest) > 1e-9:
        out += ("%.1f" % rest)[1:]
    return out


def _check_creative_evidence(dataset, case, creative):
    """Every suggestion names a detail that exists, and the metric it is judged on."""
    problems = []
    for entry in creative or []:
        ad_id = entry.get("ad_variant_id")
        ad = dataset.ad_by_id.get(ad_id, {})
        reference = (entry.get("reference") or "").strip()
        record_prefix = 'record copy (not on-screen text): "'
        if not reference:
            problems.append("creative suggestion for %s cites no detail" % ad_id)
        else:
            supported = False
            if reference.startswith('copy: "') or reference.startswith(record_prefix):
                prefix = 'copy: "' if reference.startswith('copy: "') else record_prefix
                text = " ".join(reference[len(prefix):].rstrip('"').split())
                supported = text in " ".join((ad.get("ad_copy") or "").split())
            elif reference.startswith('CTA "'):
                supported = reference[len('CTA "'):].rstrip('"') == (ad.get("cta") or "").strip()
            elif reference.startswith("on-screen text at ") or reference.startswith("first three seconds"):
                supported = True
            else:
                segments = []
                for delivery in dataset.tables["delivery_report"]:
                    if delivery.get("ad_id") == ad_id:
                        segments.extend(dataset.segments_by_delivery.get(delivery["delivery_id"], []))
                for segment in segments:
                    window = "%s\u2013%s" % (_stamp(segment["segment_start_ms"]),
                                             _stamp(segment["segment_end_ms"]))
                    if window == reference:
                        supported = True
                        break
            if not supported:
                problems.append("creative suggestion for %s cites %r, which no record supports"
                                % (ad_id, reference[:60]))
        reason = (entry.get("reason") or "")
        if not any(word in reason for word in ("cost per qualifying outcome", "net contribution",
                                               "qualifying outcomes")):
            problems.append("creative suggestion for %s does not name the metric it is judged on" % ad_id)
        if reference.startswith(record_prefix):
            claims = " ".join([entry.get("proposed_change") or "", reason,
                               (entry.get("element") or "")])
            if "on-screen" in claims and "not on-screen" not in claims:
                problems.append("creative suggestion for %s calls a record copy line on-screen text"
                                % ad_id)
    return problems


def _check_net_value_terms(dataset, case, reported, as_of):
    """A net_value row has to use the signed contribution term, not zero.

    The planner chose the booking on a contribution per order taken from an
    ad-limit row. If the metric row reports a net value computed as if that
    contribution were zero, the allocation and its own numbers disagree. This
    rebuilds the projection from the raw rows and compares.
    """
    problems = []
    if case.get("objective") != "net_value":
        return problems
    price = float(case.get("budget_usd") or 0)
    incentive = float(case.get("incentive_cost_usd") or 0)
    for (ad_id, scope_id), entry in reported.items():
        limits = [r for r in dataset.limits_by_scope.get(scope_id, [])
                  if r["ad_id"] == ad_id and r["reported_on"] <= as_of
                  and r["effective_on"] <= as_of]
        if not limits:
            continue
        limits.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
        reason = limits[-1].get("reason") or ""
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:usd\s*)?per (?:qualifying )?order",
                          reason, re.I)
        if not match:
            continue
        contribution = float(match.group(1))
        spend = entry.get("spend_usd")
        outcomes = entry.get("qualifying_outcomes")
        primary = (entry.get("primary") or {}).get("value")
        if not spend or outcomes is None or primary is None:
            continue
        projected = int((price * (float(outcomes) / float(spend))) // 1)
        expected = round((contribution - incentive) * projected - price, 2)
        if abs(float(primary) - expected) > 0.02:
            problems.append(
                "net value for %s/%s is %.2f but the contribution term of %.2f per order "
                "projects %.2f" % (ad_id, scope_id, float(primary), contribution, expected))
    return problems


def _check_allocation_quality(dataset, case, allocations, unallocated, rationale, as_of):
    """Two quality checks the objective check used to miss entirely.

    It only looked at net_value. Here any objective is judged on candidates this
    module rebuilds from the raw cutoff evidence, not on the planner's own
    ranking: if a fundable candidate ranks better than one that was funded, the
    rationale has to name evidence about that candidate; and money left over
    while a better-ranked candidate still has room needs the same. A report about
    some other ad does not count. Splitting money across two ads is not a skip;
    only an ad the plan left out entirely can be one.
    """
    problems = []
    known = _source_index(dataset)
    objective = case.get("objective")
    order = [c for c in _rebuild_candidates(dataset, case) if c["fundable"]]
    if not order:
        return problems
    rank_of = {(c["ad"], c["scope"]): i for i, c in enumerate(order)}
    funded, scope_spend = {}, {}
    for allocation in allocations:
        key = (allocation.get("ad_variant_id"), (allocation.get("scope") or {}).get("scope_id"))
        amount = float(allocation.get("allocation_usd") or 0)
        funded[key] = funded.get(key, 0.0) + amount
        scope_spend[key[1]] = scope_spend.get(key[1], 0.0) + amount
    if not funded:
        return problems
    caps = {s["scope_id"]: s.get("max_spend_usd") for s in dataset.eligible_scopes(case["case_id"])}
    cited = _cited_sources(rationale, known)

    def citable(cand):
        return {i for i in cand["report_ids"] if i in known}

    def cites(cand):
        return bool(cited & citable(cand))

    def room(cand):
        left = float("inf")
        if cand["cap"] is not None:
            left = min(left, cand["cap"] - funded.get((cand["ad"], cand["scope"]), 0.0))
        cap = caps.get(cand["scope"])
        if cap is not None:
            left = min(left, float(cap) - scope_spend.get(cand["scope"], 0.0))
        return left

    for key in funded:
        if key not in rank_of:
            continue
        skipped = [c for c in order[:rank_of[key]]
                   if (c["ad"], c["scope"]) not in funded and room(c) > 0.005]
        cap_explains = bool(skipped) and skipped[0]["cap"] is not None and \
            float(skipped[0]["cap"]) < funded[key] and cites(skipped[0])
        if skipped and not cap_explains:
            best = skipped[0]
            problems.append(
                "funded %s/%s while %s/%s ranks better on %s and the rationale cites no "
                "evidence about it" % (key[0], key[1], best["ad"], best["scope"], objective))

    if unallocated is not None and unallocated > 0.005:
        for cand in order:
            # A limit caps how much can go to an ad; it never makes an available
            # amount unusable, so no citation excuses this.
            if room(cand) <= 0.005:
                continue
            problems.append(
                "left %.2f unused while %s/%s had room on %s and the rationale cites no "
                "evidence about it" % (unallocated, cand["ad"], cand["scope"], objective))
            break
    return problems


CONTRIBUTION_RE = re.compile(
    r"contribution (?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)\s*(?:usd\s*)?per qualifying order", re.I)
RESERVATION_RE = re.compile(r"full[- ]budget alternative|reservation price", re.I)
# A per-ad unit value stated in the request, e.g. "$9.20 per order for ad_101".
UNIT_VALUE_RE = re.compile(
    r"\$\s?([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+[a-z][a-z ]{0,24}?\s+)?(?:for|:)\s*(ad_[0-9]+)", re.I)


def _check_economics(dataset, case, allocations, budget, as_of, reported, evidence):
    """Independent checks on the money, not on the plan's own claims.

    Two things this evaluator used to miss: a net_value request that funds a
    booking whose own reported net value is negative, and a reservation request
    that funds a booking whose signed contribution term is not visible at the
    cutoff or that projects a negative net value on the request's own arithmetic.
    """
    problems = []
    if case.get("objective") != "net_value" or not allocations:
        return problems
    question = case.get("question") or ""
    reservation = bool(RESERVATION_RE.search(question))
    incentive = float(case.get("incentive_cost_usd") or 0) or 0.0

    for allocation in allocations:
        ad_id = allocation.get("ad_variant_id")
        scope_id = (allocation.get("scope") or {}).get("scope_id")
        entry = reported.get((ad_id, scope_id)) or {}
        primary = (entry.get("primary") or {})
        if not reservation:
            value = primary.get("value")
            if primary.get("name") == "net_value" and value is not None and float(value) <= 0:
                problems.append("funded %s in %s although its own reported net value is %.2f"
                                % (ad_id, scope_id, float(value)))
            continue
        limit = dataset.ad_limit_cap(ad_id, scope_id, as_of)
        contribution = None
        if limit is not None:
            match = CONTRIBUTION_RE.search(limit["limit"].get("reason") or "")
            if match:
                contribution = float(match.group(1))
        if contribution is None:
            problems.append("funded %s in %s without a contribution term visible at the cutoff"
                            % (ad_id, scope_id))
            continue
        cited = {(ref.get("source_id") or "") for ref in evidence}
        if limit is not None and limit["limit"]["limit_id"] not in cited:
            problems.append("the stated contribution term %s is not cited in the evidence"
                            % limit["limit"]["limit_id"])
        outcomes, spend = _outcomes_and_spend(dataset, ad_id, scope_id, as_of,
                                              case.get("success_event"))
        if spend:
            projected = int(float(budget) * outcomes / spend)
            net = round((contribution - incentive) * projected - float(budget), 2)
            if net <= 0:
                problems.append("funded %s in %s although it projects %.2f net value"
                                % (ad_id, scope_id, net))
                continue
            best = _best_projection(dataset, case, budget, as_of, incentive)
            if best and best[0] > net + 0.005:
                problems.append("funded %s in %s although %s projects %.2f net value"
                                % (ad_id, scope_id, best[1], best[0]))
    return problems


def _best_projection(dataset, case, budget, as_of, incentive):
    """The highest projected net value among bookings with a signed contribution term."""
    best = None
    for scope in dataset.eligible_scopes(case["case_id"]):
        scope_id = scope["scope_id"]
        for delivery in dataset.deliveries_by_scope.get(scope_id, []):
            ad_id = delivery["ad_id"]
            limit = dataset.ad_limit_cap(ad_id, scope_id, as_of)
            if limit is None:
                continue
            match = CONTRIBUTION_RE.search(limit["limit"].get("reason") or "")
            if not match:
                continue
            outcomes, spend = _outcomes_and_spend(dataset, ad_id, scope_id, as_of,
                                                  case.get("success_event"))
            if not spend:
                continue
            projected = int(float(budget) * outcomes / spend)
            net = round((float(match.group(1)) - incentive) * projected - float(budget), 2)
            label = "%s in %s" % (ad_id, scope_id)
            if best is None or net > best[0]:
                best = (net, label)
    return best


def _outcomes_and_spend(dataset, ad_id, scope_id, as_of, event=None):
    """Whole settled outcomes and spend for one ad in one placement, from the raw rows.

    Only rows visible at the cutoff count, and a report whose settles_on date is
    after the cutoff has not settled, so it contributes nothing.
    """
    outcomes = 0
    spend = 0.0
    for delivery in dataset.deliveries_by_scope.get(scope_id, []):
        if delivery["ad_id"] != ad_id or delivery["delivery_date"] > as_of:
            continue
        spend += float(delivery.get("spend_usd") or 0)
        for report in dataset.outcomes_by_delivery.get(delivery["delivery_id"], []):
            if (report.get("reported_on") or "") > as_of:
                continue
            settles = report.get("settles_on")
            if settles and settles > as_of:
                continue
            if event and report.get("event") != event:
                continue
            outcomes += int(report.get("count") or 0)
    return outcomes, spend


def _check_metric_entry(dataset, case, entry, as_of):
    problems = []
    ad_id = entry.get("ad_variant_id")
    scope_id = entry["scope"]["scope_id"]
    scope = dataset.scope_by_id.get(scope_id) or {}
    if scope.get("case_id") != case["case_id"]:
        problems.append("metric row %s/%s is outside this case" % (ad_id, scope_id))
    if scope.get("eligible") != 1:
        problems.append("metric row %s/%s uses an ineligible placement" % (ad_id, scope_id))

    deliveries = [d for d in dataset.deliveries_by_scope.get(scope_id, [])
                  if d["ad_id"] == ad_id and d["delivery_date"] <= as_of]
    if not deliveries:
        problems.append("metric row %s/%s has no delivery by the cutoff" % (ad_id, scope_id))
        return problems

    # Pool repeat deliveries of the same (ad, placement) pair.
    spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
    if abs(float(entry.get("spend_usd") or 0) - spend) > 0.011:
        problems.append("metric row %s/%s reports spend %.2f, source says %.2f"
                        % (ad_id, scope_id, float(entry.get("spend_usd") or 0), spend))

    # primary, pooled across the pair's deliveries
    primary = entry.get("primary") or {}
    settled = 0
    pending = False
    seen = False
    for delivery in deliveries:
        rows = [r for r in dataset.outcomes_by_delivery.get(delivery["delivery_id"], [])
                if r["event"] == case["success_event"] and r["reported_on"] <= as_of]
        rows.sort(key=lambda r: r["reported_on"])
        if not rows:
            continue
        latest = rows[-1]
        if latest["count"] is None:
            if (latest["settles_on"] or "") > as_of:
                pending = True
            continue
        seen = True
        settled += int(latest["count"])

    if seen and pending:
        expected_status = "partial_window"
    elif seen and case["objective"] == "cost_per_outcome" and settled == 0:
        # Settled zero outcomes: cost per outcome has no usable value.
        expected_status = "unavailable"
    elif seen:
        expected_status = "confirmed"
    elif pending:
        expected_status = "pending"
    else:
        expected_status = "unavailable"
    if primary.get("status") != expected_status:
        problems.append("metric row %s/%s primary status %s, expected %s"
                        % (ad_id, scope_id, primary.get("status"), expected_status))
    if expected_status == "confirmed" and seen:
        objective = case["objective"]
        if objective == "cost_per_outcome":
            expected = round(spend / settled, 2)
            if abs(float(primary.get("value") or 0) - expected) > 0.011:
                problems.append("metric row %s/%s cost per outcome %.2f, recomputed %.2f"
                                % (ad_id, scope_id, float(primary.get("value") or 0), expected))
        if objective == "max_confirmed_outcomes" and int(primary.get("value") or -1) != settled:
            problems.append("metric row %s/%s outcome count does not match the reports" % (ad_id, scope_id))

    # secondary, pooled the same way
    secondary = entry.get("secondary") or {}
    numerator = denominator = 0
    sec_pending = False
    for delivery in deliveries:
        rows = [r for r in dataset.secondary_by_delivery.get(delivery["delivery_id"], [])
                if r["reported_on"] <= as_of]
        rows.sort(key=lambda r: r["reported_on"])
        if not rows:
            continue
        latest = rows[-1]
        if latest["numerator"] is None:
            if (latest["settles_on"] or "") > as_of:
                sec_pending = True
            continue
        if latest["denominator"]:
            numerator += latest["numerator"]
            denominator += latest["denominator"]

    if denominator and sec_pending:
        expected_sec = "partial_window"
    elif denominator:
        expected_sec = "confirmed"
    elif sec_pending:
        expected_sec = "pending"
    else:
        expected_sec = "unavailable"
    if secondary.get("status") != expected_sec:
        problems.append("metric row %s/%s secondary status %s, expected %s"
                        % (ad_id, scope_id, secondary.get("status"), expected_sec))
    if expected_sec in ("confirmed", "partial_window") and denominator:
        expected = round(100.0 * numerator / denominator, 2)
        if abs(float(secondary.get("value") or 0) - expected) > 0.011:
            problems.append("metric row %s/%s secondary %.2f, recomputed %.2f"
                            % (ad_id, scope_id, float(secondary.get("value") or 0), expected))
        operator = secondary.get("operator")
        limit = secondary.get("limit")
        if operator and limit is not None:
            expected = expected <= float(limit) if operator == "<=" else expected >= float(limit)
            if secondary.get("meets_limit") is not expected:
                problems.append("metric row %s/%s meets_limit %r, expected %r"
                                % (ad_id, scope_id, secondary.get("meets_limit"), expected))
    elif expected_sec == "pending" and secondary.get("meets_limit") is not None:
        problems.append("metric row %s/%s claims a limit verdict for a pending metric" % (ad_id, scope_id))
    return problems


def _source_index(dataset):
    index = {}
    for table in ("outcome_reports", "secondary_reports"):
        for row in dataset.tables[table]:
            index[row["report_id"]] = row
    for row in dataset.tables["delivery_report"]:
        index[row["delivery_id"]] = row
    for row in dataset.tables["case_scopes"]:
        index[row["scope_id"]] = {}
    for row in dataset.tables["ad_limits"]:
        index[row["limit_id"]] = row
    for row in dataset.tables["ab_tests"]:
        index.setdefault(row["comparison_id"], row)
    for row in dataset.tables["video_segment_metrics"]:
        index[row["segment_report_id"]] = row
    for row in dataset.tables["ads"]:
        index[row["ad_id"]] = {}
    return index


def write_report(verdicts, path, run_meta):
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v[1] == "PASS")
    lines = [
        "# Evaluation report",
        "",
        "Every scored request in `marketing_requests.csv` is checked twice: the agent "
        "plans it from evidence available at its `as_of` cutoff, then this evaluator "
        "re-reads the generated `output.csv` and recomputes the plan against the raw "
        "dataset rows.",
        "",
        "## Run",
        "",
        "- Requests: %d" % run_meta.get("requests", total),
        "- Generated: `%s`" % run_meta.get("out", "output.csv"),
        "- Evaluator: `code/evaluation/main.py`",
        "- Verdicts: **%d PASS**, %d REVIEW" % (passed, total - passed),
        "",
        "## What each verdict checks",
        "",
        "| Check | Rule |",
        "| --- | --- |",
        "| Budget | allocations plus `unallocated_budget_usd` equal the request budget |",
        "| Eligibility | every funded placement belongs to the case and is eligible |",
        "| Caps | no funded amount breaks a placement cap or an ad limit in force at the cutoff |",
        "| Cutoff | nothing cited or funded was published after `as_of` |",
        "| Metrics | primary and secondary values recompute from the source rows; pending results carry `null` |",
        "| Limit | `meets_limit` follows the operator and limit, and is `null` when the metric is pending |",
        "| Consistency | every funded placement appears in `decision_metrics_json` with a settled result |",
        "| Comparisons | analyzed tests exist and were published by the cutoff; proposed tests carry a null id and a decision rule |",
        "| Evidence | every cited source id exists in the dataset |",
        "",
        "## Verdicts",
        "",
        "| case_id | verdict | notes |",
        "| --- | --- | --- |",
    ]
    for case_id, verdict, problems in verdicts:
        note = "; ".join(problems[:3]) if problems else "budget, caps, cutoff, metrics and evidence all check out"
        lines.append("| %s | %s | %s |" % (case_id, verdict, note.replace("|", "/")))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return passed, total


def main():
    output_path = os.path.join(ROOT, "output.csv")
    dataset_dir = os.path.join(ROOT, "dataset")
    requests_name = "marketing_requests.csv"
    args = [a for a in sys.argv[1:] if a != "--sample"]
    if "--sample" in sys.argv[1:]:
        requests_name = "sample_marketing_requests.csv"
    if args:
        output_path = args[0]
    dataset, verdicts = evaluate(output_path, dataset_dir, requests_name)
    total = len(verdicts)
    passed, total = write_report(
        verdicts, os.path.join(HERE, "evaluation.md"),
        {"requests": total, "out": os.path.relpath(output_path, ROOT)})
    write_usage_report(output_path, total, passed,
                       os.path.join(HERE, "usage_report.md"))
    print(json.dumps({"cases": total, "pass": passed, "review": total - passed}, indent=2))
    return 0


def write_usage_report(output_path, total, passed, path):
    """What this run actually used, written next to the evaluation report.

    The deterministic path makes no model calls, and the agent path records its
    own counts in its run summary; this file states which one produced the rows
    rather than implying a model was involved when it was not.
    """
    summary_path = os.path.join(ROOT, "agent_first_traces", "run_summary.json")
    lines = ["# Usage report", "",
             "Rows evaluated: %d" % total,
             "Passing: %d" % passed,
             "Needs review: %d" % (total - passed),
             "Output: %s" % os.path.relpath(output_path, ROOT),
             ""]
    if os.path.exists(summary_path):
        try:
            with open(summary_path, encoding="utf-8") as fh:
                summary = json.load(fh)
        except (OSError, ValueError):
            summary = {}
        agent_cases = summary.get("cases")
        lines += ["## Agent run", "",
                  "Cases in that agent run: %s" % agent_cases,
                  "Rows evaluated here: %d" % total,
                  "Provider: %s" % summary.get("provider", "unknown"),
                  "Model calls: %s" % summary.get("model_calls", 0),
                  "Model failures: %s" % summary.get("model_failures", 0),
                  "Prompt tokens: %s" % summary.get("prompt_tokens", 0),
                  "Completion tokens: %s" % summary.get("completion_tokens", 0),
                  "Vision calls: %s" % summary.get("vision_calls", 0),
                  "Plans from the agent: %s" % summary.get("plans_from_agent", 0),
                  "Plans from fallback: %s" % summary.get("plans_from_fallback", 0),
                  ""]
        if agent_cases is not None and agent_cases != total:
            lines += ["The agent summary covers %s cases while this report evaluates %d rows. "
                      "They are different scopes: the verdicts above are about the output file, "
                      "not about the agent run." % (agent_cases, total), ""]
    else:
        lines += ["## Model usage", "",
                  "No agent run summary was found beside the output, so these rows were "
                  "produced by the deterministic path: no model calls were made.",
                  ""]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
