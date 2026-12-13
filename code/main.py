#!/usr/bin/env python3
"""Orchestrate December 2026 - "Are the Campaigns Working?"

One plan per marketing request: which ad variants to fund, in which placement,
for how much, and the evidence behind it.

Pipeline for each request (all of it deterministic except the two prose
columns, which an optional language model may reword):

    1. cut the evidence at the request's ``as_of`` date
    2. rebuild the qualifying-outcome count and the protected metric for every
       (ad, placement) that had a delivery by then
    3. rank the fundable candidates by the client's objective
    4. roll the budget out greedily inside the placement caps and ad limits
    5. write the metrics, comparisons, creative notes, sources and rationale

Run:
    python3 code/main.py                     # scored set -> output.csv
    python3 code/main.py --sample            # sample set -> samples_out.csv
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from hr_orch import allocate, explain, metrics, writer          # noqa: E402
from hr_orch.vision import Vision                                # noqa: E402
from hr_orch.data import Dataset                                 # noqa: E402
from hr_orch.llm import LLMClient                                # noqa: E402

ROOT = os.path.dirname(HERE)
DEFAULT_DATASET = os.path.join(ROOT, "dataset")


def plan_case(dataset, case, client=None, vision=None):
    """Build one campaign plan for one request.

    ``vision`` is optional and cache-only by default: a description of the creative
    is used when one is already cached against the file's hash, and the plan falls
    back to the copy, CTA and segment evidence in the records when it is not. No
    description is ever invented, and nothing here changes an allocation.
    """
    as_of = case["as_of"]

    # 1-2. evidence at the cutoff, one candidate per (ad, placement)
    candidates = allocate.build_candidates(dataset, case, as_of)

    # 3-4. rank by objective, then commit money greedily inside every cap
    allocations, unallocated = allocate.allocate(case, candidates)
    ranked = allocate.ranking(case["objective"], candidates)
    top = _creative_focus(ranked, allocations)

    # 5. the reporting columns
    comparison_rows = explain.comparisons(case, dataset, candidates, allocations, top)
    description = None
    if vision is not None and top is not None:
        ad = dataset.ad_by_id.get(top.ad_id, {})
        starts = []
        for delivery in getattr(top, "deliveries", []) or []:
            for segment in dataset.segments_by_delivery.get(delivery["delivery_id"], []):
                starts.append(segment.get("segment_start_ms"))
        description = vision.describe(ad, starts)
    creative = explain.creative_recommendations(case, dataset, candidates, top, client,
                                                description=description)
    return {
        "case_id": case["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": explain.decision_metrics(candidates, case["objective"]),
        "creative_recommendations_json": creative,
        "comparisons_json": comparison_rows,
        "evidence_refs_json": explain.evidence_refs(
            case, dataset, candidates, allocations, comparison_rows, creative),
        "rationale": explain.rationale(
            case, candidates, allocations, unallocated, top, comparison_rows, client),
    }


def _creative_focus(ranked, allocations):
    """The candidate a creative change should be tested on.

    That is the funded placement carrying the most money, because a creative
    change is worth most where the plan commits the most; failing that, the
    best-ranked candidate overall.
    """
    if allocations:
        biggest = max(allocations, key=lambda a: a["allocation_usd"])
        for cand in ranked:
            if cand.ad_id == biggest["ad_variant_id"] and cand.scope_id == biggest["scope"]["scope_id"]:
                return cand
    return ranked[0] if ranked else None


def run(requests_path, out_path, dataset_dir, use_llm=True, limit=None, vision=None):
    started = time.time()
    dataset = Dataset(dataset_dir)
    client = LLMClient() if use_llm else None

    import csv
    with open(requests_path, newline="", encoding="utf-8") as fh:
        requests = list(csv.DictReader(fh))
    if limit:
        requests = requests[:limit]

    plans = []
    for index, case in enumerate(requests, start=1):
        plans.append(plan_case(dataset, case, client, vision))
        if index % 50 == 0:
            print("  %d/%d plans" % (index, len(requests)), file=sys.stderr)

    writer.write_output(out_path, plans)
    problems, stats = writer.check_output(out_path, [c["case_id"] for c in requests])

    elapsed = time.time() - started
    summary = {
        "requests": len(requests),
        "out": out_path,
        "seconds": round(elapsed, 1),
        "llm": client.stats() if client else {"available": False},
        "stats": stats,
        "problems": problems,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="dataset directory")
    parser.add_argument("--requests", default=None, help="request CSV (default: scored set)")
    parser.add_argument("--out", default=None, help="output CSV (default: output.csv at repo root)")
    parser.add_argument("--sample", action="store_true", help="run the 37 sample requests")
    parser.add_argument("--no-llm", action="store_true", help="skip the optional language layer")
    parser.add_argument("--limit", type=int, default=None, help="only the first N requests")
    args = parser.parse_args(argv)

    requests_path = args.requests or os.path.join(
        args.dataset, "sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    out_path = args.out or os.path.join(ROOT, "samples_out.csv" if args.sample else "output.csv")

    # Creative descriptions are read from the hash-keyed cache only: a clean run needs
    # no key, and an ad with no cached description falls back to record evidence.
    vision = Vision(model=None, dataset_dir=args.dataset,
                    cache_dir=os.path.join(ROOT, "vision-cache"), cache_only=True)
    summary = run(requests_path, out_path, args.dataset, use_llm=not args.no_llm,
                  limit=args.limit, vision=vision)
    return 0 if not summary["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
