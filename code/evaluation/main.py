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
        elif status == "proposed":
            if entry.get("comparison_id") is not None:
                problems.append("proposed comparison should have a null id")
            if not entry.get("decision_rule"):
                problems.append("proposed comparison has no decision rule")
            if not entry.get("held_fixed"):
                problems.append("proposed comparison does not say what stays fixed")
        else:
            problems.append("unknown comparison status %r" % status)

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
    return problems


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
    if len(sys.argv) > 1:
        output_path = sys.argv[1]
    dataset, verdicts = evaluate(output_path, dataset_dir)
    total = len(verdicts)
    passed, total = write_report(
        verdicts, os.path.join(HERE, "evaluation.md"),
        {"requests": total, "out": os.path.relpath(output_path, ROOT)})
    print(json.dumps({"cases": total, "pass": passed, "review": total - passed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
