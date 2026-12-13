#!/usr/bin/env python3
"""Score a generated sample run against the worked sample plans.

The worked plans in ``dataset/sample_output.csv`` are the only labelled data we
have, so this is the accuracy check the agent is tuned against.  The repo does
not ship a comparator, so this one is part of the solution.

Prose cannot be compared mechanically, so each column is scored on the part
that carries the decision:

    allocations_json               the set of (ad, placement) pairs, and the set
                                   of (ad, placement, amount) triples
    unallocated_budget_usd         exact number
    decision_metrics_json          per (ad, placement): primary value and status,
                                   secondary value and status, meets_limit
    creative_recommendations_json  whether a recommendation was given, and for
                                   which ad
    comparisons_json               the set of (status, comparison_id)
    evidence_refs_json             set overlap of cited source ids
    rationale                      present, and within a sane length band

Usage:
    python3 code/main.py --sample            # writes samples_out.csv
    python3 compare_samples.py               # prints the scorecard
"""

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD = os.path.join(HERE, "dataset", "sample_output.csv")
DEFAULT_RUN = os.path.join(HERE, "samples_out.csv")


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["case_id"]: row for row in csv.DictReader(fh)}


def _num(value):
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return None


def _alloc_pairs(cell):
    return {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in json.loads(cell)}


def _alloc_triples(cell):
    return {(a["ad_variant_id"], a["scope"]["scope_id"], _num(a["allocation_usd"]))
            for a in json.loads(cell)}


def _metrics(cell):
    out = {}
    for entry in json.loads(cell):
        key = (entry["ad_variant_id"], entry["scope"]["scope_id"])
        primary = entry.get("primary") or {}
        secondary = entry.get("secondary") or {}
        out[key] = {
            "primary_value": _num(primary.get("value")),
            "primary_status": primary.get("status"),
            "secondary_value": _num(secondary.get("value")),
            "secondary_status": secondary.get("status"),
            "meets_limit": secondary.get("meets_limit"),
        }
    return out


def _creative(cell):
    return {(c.get("ad_variant_id"), c.get("element")) for c in json.loads(cell)}


def _creative_ads(cell):
    return {c.get("ad_variant_id") for c in json.loads(cell)}


def _comparisons(cell):
    return {(c.get("status"), c.get("comparison_id")) for c in json.loads(cell)}


def _sources(cell):
    return {e.get("source_id") for e in json.loads(cell)}


def compare(run_path=DEFAULT_RUN, gold_path=GOLD, verbose=True):
    run, gold = load(run_path), load(gold_path)
    cases = sorted(gold)
    columns = ["allocations_pairs", "allocations_amounts", "unallocated_budget_usd",
               "decision_metrics", "creative_recommendations", "comparisons",
               "evidence_refs", "rationale"]
    hits = {c: 0 for c in columns}
    detail = {c: [] for c in columns}
    strict_rows = 0
    metric_fields = {"primary_value": 0, "primary_status": 0, "secondary_value": 0,
                     "secondary_status": 0, "meets_limit": 0}
    metric_total = 0
    evidence_precision = []
    evidence_recall = []

    for case_id in cases:
        mine, theirs = run.get(case_id), gold[case_id]
        if mine is None:
            for column in columns:
                detail[column].append((case_id, "missing row", ""))
            continue

        # allocations
        if _alloc_pairs(mine["allocations_json"]) == _alloc_pairs(theirs["allocations_json"]):
            hits["allocations_pairs"] += 1
        else:
            detail["allocations_pairs"].append((
                case_id,
                sorted(_alloc_pairs(mine["allocations_json"])),
                sorted(_alloc_pairs(theirs["allocations_json"]))))
        if _alloc_triples(mine["allocations_json"]) == _alloc_triples(theirs["allocations_json"]):
            hits["allocations_amounts"] += 1
        else:
            detail["allocations_amounts"].append((
                case_id,
                sorted(_alloc_triples(mine["allocations_json"])),
                sorted(_alloc_triples(theirs["allocations_json"]))))

        # unallocated
        if _num(mine["unallocated_budget_usd"]) == _num(theirs["unallocated_budget_usd"]):
            hits["unallocated_budget_usd"] += 1
        else:
            detail["unallocated_budget_usd"].append((
                case_id, mine["unallocated_budget_usd"], theirs["unallocated_budget_usd"]))

        # decision metrics
        my_metrics, their_metrics = _metrics(mine["decision_metrics_json"]), _metrics(theirs["decision_metrics_json"])
        if my_metrics == their_metrics:
            hits["decision_metrics"] += 1
        else:
            diffs = []
            for key in sorted(set(my_metrics) | set(their_metrics)):
                mine_entry, theirs_entry = my_metrics.get(key), their_metrics.get(key)
                if mine_entry != theirs_entry:
                    diffs.append((key, mine_entry, theirs_entry))
            detail["decision_metrics"].append((case_id, diffs, ""))
        for key, theirs_entry in their_metrics.items():
            mine_entry = my_metrics.get(key, {})
            metric_total += 1
            for field in metric_fields:
                if mine_entry.get(field) == theirs_entry.get(field):
                    metric_fields[field] += 1

        # creative recommendations
        if _creative_ads(mine["creative_recommendations_json"]) == _creative_ads(theirs["creative_recommendations_json"]):
            hits["creative_recommendations"] += 1
        else:
            detail["creative_recommendations"].append((
                case_id,
                sorted(str(x) for x in _creative_ads(mine["creative_recommendations_json"])),
                sorted(str(x) for x in _creative_ads(theirs["creative_recommendations_json"]))))

        # comparisons
        if _comparisons(mine["comparisons_json"]) == _comparisons(theirs["comparisons_json"]):
            hits["comparisons"] += 1
        else:
            detail["comparisons"].append((
                case_id,
                sorted(str(x) for x in _comparisons(mine["comparisons_json"])),
                sorted(str(x) for x in _comparisons(theirs["comparisons_json"]))))

        # evidence refs
        mine_sources, their_sources = _sources(mine["evidence_refs_json"]), _sources(theirs["evidence_refs_json"])
        if mine_sources == their_sources:
            hits["evidence_refs"] += 1
        else:
            detail["evidence_refs"].append((
                case_id,
                sorted(mine_sources - their_sources)[:6],
                sorted(their_sources - mine_sources)[:6]))
        if mine_sources:
            evidence_precision.append(len(mine_sources & their_sources) / len(mine_sources))
        if their_sources:
            evidence_recall.append(len(mine_sources & their_sources) / len(their_sources))

        # rationale
        if 80 <= len(mine["rationale"]) <= 600:
            hits["rationale"] += 1
        else:
            detail["rationale"].append((case_id, len(mine["rationale"]), len(theirs["rationale"])))

        if (mine["allocations_json"] == theirs["allocations_json"]
                and _num(mine["unallocated_budget_usd"]) == _num(theirs["unallocated_budget_usd"])
                and my_metrics == their_metrics):
            strict_rows += 1

    report = {
        "cases": len(cases),
        "per_column_matches": {c: "%d/%d" % (hits[c], len(cases)) for c in columns},
        "per_column_rate": {c: round(hits[c] / len(cases), 3) for c in columns},
        "decision_metric_fields": {f: "%d/%d" % (v, metric_total) for f, v in metric_fields.items()},
        "evidence_ref_precision": round(sum(evidence_precision) / len(evidence_precision), 3) if evidence_precision else None,
        "evidence_ref_recall": round(sum(evidence_recall) / len(evidence_recall), 3) if evidence_recall else None,
        "rows_matching_on_decision": strict_rows,
    }
    if verbose:
        print(json.dumps(report, indent=2))
        for column in columns:
            if detail[column]:
                print("\n### %s: %d mismatch(es)" % (column, len(detail[column])))
                for item in detail[column]:
                    print("  %s" % (item,))
    return report, detail


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN
    compare(path)
