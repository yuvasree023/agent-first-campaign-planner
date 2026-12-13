#!/usr/bin/env python3
"""Agent entry point: deterministic plan, model-driven evidence loop.

    python3 code/agent_main.py --sample --provider scripted   # no key needed
    python3 code/agent_main.py --sample --provider auto       # uses a key if present
    python3 code/agent_main.py --provider none                # baseline templates only

The plan itself (allocation, metrics, comparisons) is computed exactly as in
``code/main.py``.  The agent loop then decides which evidence to inspect, may
look at the creative, and writes the rationale and creative note, which are
checked against the computed facts before they are used.

Every run writes a trace per case under ``agent_traces/`` plus a run summary
with tool calls, model calls and tokens.
"""

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from hr_orch import allocate, explain, metrics, writer            # noqa: E402
from hr_orch.agent import AgentLoop, OpenAICompatModel, ScriptedPlanner  # noqa: E402
from hr_orch.data import Dataset                                   # noqa: E402
from hr_orch.vision import Vision                                  # noqa: E402

ROOT = os.path.dirname(HERE)
DEFAULT_DATASET = os.path.join(ROOT, "dataset")


# ------------------------------------------------------------ deterministic plan
def deterministic_plan(dataset, case):
    """The baseline plan: allocation and metrics decided in code."""
    candidates = allocate.build_candidates(dataset, case, case["as_of"])
    allocations, unallocated = allocate.allocate(case, candidates)
    ranked = allocate.ranking(case["objective"], candidates)
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    top = ranked[0] if ranked else None
    if allocations:
        biggest = max(allocations, key=lambda a: a["allocation_usd"])
        top = next((c for c in ranked if c.ad_id == biggest["ad_variant_id"]
                    and c.scope_id == biggest["scope"]["scope_id"]), top)
    comparisons = explain.comparisons(case, dataset, candidates, allocations, top)
    creative = explain.creative_recommendations(case, dataset, candidates, top, None)
    return {
        "case_id": case["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": explain.decision_metrics(candidates, case["objective"]),
        "creative_recommendations_json": creative,
        "comparisons_json": comparisons,
        "evidence_refs_json": explain.evidence_refs(
            case, dataset, candidates, allocations, comparisons, creative),
        "rationale": explain.rationale(case, candidates, allocations, unallocated, top, comparisons, None),
        "_candidates": candidates,
        "_top": top,
        "_allocations": allocations,
    }


def facts_for(case, plan):
    """The numbers and verdicts a written note is allowed to cite."""
    candidates = plan["_candidates"]
    allocations = plan["_allocations"]
    numbers = {float(case["budget_usd"] or 0)}
    if case.get("secondary_limit_pct"):
        numbers.add(float(case["secondary_limit_pct"]))
    numbers.add(100.0)
    numbers.add(round(sum(a["allocation_usd"] for a in allocations), 2))
    numbers.add(round(float(plan["unallocated_budget_usd"]), 2))

    cand_map = {}
    for cand in candidates:
        cand_map[(cand.ad_id, cand.scope_id)] = {
            "meets_limit": cand.secondary.get("meets_limit"),
            "secondary_status": cand.secondary.get("status"),
            "primary": cand.primary_value,
            "secondary": cand.secondary.get("value"),
            "outcomes": cand.outcomes,
            "spend": cand.spend,
        }
        for value in (cand.primary_value, cand.secondary.get("value"), cand.spend,
                      cand.outcomes, cand.ad_limit["cap"] if cand.ad_limit else None):
            if value is not None:
                numbers.add(float(value))

    funded = {}
    for allocation in allocations:
        key = (allocation["ad_variant_id"], allocation["scope"]["scope_id"])
        funded[key] = allocation["allocation_usd"]
        numbers.add(float(allocation["allocation_usd"]))

    failing = [c for c in candidates if c.secondary.get("meets_limit") is False]
    pending = [c for c in candidates if c.secondary.get("status") == metrics.PENDING
               or c.primary_status == metrics.PENDING]
    fundable = [c for c in candidates if c.fundable]
    for count in (len(candidates), len(funded), len(failing), len(pending), len(fundable)):
        numbers.add(float(count))

    summary_lines = ["- %s in %s: $%s" % (ad, scope, amount) for (ad, scope), amount in funded.items()]
    summary = ("allocated: %s\nunallocated: %s\nfunded placements:\n%s"
               % (sum(funded.values()), plan["unallocated_budget_usd"],
                  "\n".join(summary_lines) or "  none"))
    return {
        "funded": funded,
        "candidates": cand_map,
        "numbers": numbers,
        "ad_ids": {c.ad_id for c in candidates},
        "scope_ids": {c.scope_id for c in candidates},
        "plan_summary": summary,
    }


# ------------------------------------------------------------------- the agent
def agent_plan(dataset, case, model, vision, max_steps, trace_dir):
    plan = deterministic_plan(dataset, case)
    candidates = plan["_candidates"]
    facts = facts_for(case, plan)
    loop = AgentLoop(dataset, case, model, vision=vision, max_steps=max_steps, facts=facts)
    result = loop.run()

    if result.inspected:
        known = {ref["source_id"] for ref in plan["evidence_refs_json"]}
        for source_id in result.inspected:
            if source_id in known:
                continue
            known.add(source_id)
            plan["evidence_refs_json"].append({
                "source_id": source_id,
                "detail": "Inspected by the agent while checking this plan.",
            })

    # The model's note is used only when it survived the check against the
    # computed facts. A note that failed is discarded and the row keeps its
    # deterministic wording, so a live model can change words, never money.
    if result.justification and not result.validation_errors:
        plan["rationale"] = result.justification

    if (result.focus_ad and result.element and result.proposed_change
            and explain.wants_test(case["question"])):
        funded = {a["ad_variant_id"] for a in plan["allocations_json"]}
        if result.focus_ad in funded:
            plan["creative_recommendations_json"] = _creative_entry(
                result, dataset, case, candidates, vision)

    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
        with open(os.path.join(trace_dir, case["case_id"] + ".jsonl"), "w",
                  encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({"case_id": case["case_id"], "as_of": case["as_of"],
                                 "model": getattr(model, "name", None),
                                 "scripted": getattr(model, "is_scripted", False)}) + "\n")
            for step in result.steps:
                fh.write(json.dumps(step) + "\n")
            fh.write(json.dumps({"finish": result.as_dict()}) + "\n")

    for key in ("_candidates", "_top", "_allocations"):
        plan.pop(key, None)
    return plan, result


def _creative_entry(result, dataset, case, candidates, vision):
    """The agent's creative note, with the deterministic evidence attached.

    The agent chooses the ad, the element and the wording.  The timestamp, the
    copy line and the source id come from the dataset, so the note always points
    at a real segment or a real creative row.
    """
    focus = next((c for c in candidates if c.ad_id == result.focus_ad), None)
    evidence = explain.creative_recommendations(case, dataset, candidates, focus, None)
    entry = dict(evidence[0]) if evidence else {"ad_variant_id": result.focus_ad}
    entry["ad_variant_id"] = result.focus_ad
    entry["element"] = result.element
    entry["proposed_change"] = result.proposed_change
    entry["reason"] = entry.get("reason") or ("The agent picked this element after inspecting "
                                              "the creative and the placement results.")

    described = None
    if vision is not None:
        ad = dataset.ad_by_id.get(result.focus_ad)
        if ad is not None and ad.get("media_path"):
            described = vision.describe(ad)
    if described:
        seen = described.get("scene") or ""
        text = described.get("on_screen_text") or ""
        if seen:
            entry["reason"] = ("Seen in the creative: %s" % seen)[:300]
        if text:
            entry["reference"] = text[:120]
        entry["vision_source"] = described.get("media_path")
    return [entry]


# ------------------------------------------------------------------------ run
def build_model(provider):
    """Return (model, vision_model, label)."""
    key = (os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
           or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    base_url = os.environ.get("LLM_BASE_URL")
    model_name = os.environ.get("LLM_MODEL")

    if provider == "none":
        return None, None, "none"
    if provider == "scripted":
        return ScriptedPlanner(), None, "scripted stand-in (no model)"
    if provider == "auto" and not key:
        return ScriptedPlanner(), None, "scripted stand-in (no key found)"
    if not key:
        raise SystemExit("provider %r needs an API key in LLM_API_KEY/GROQ_API_KEY/OPENAI_API_KEY/"
                         "GEMINI_API_KEY" % provider)
    if provider in ("auto", "groq") and not base_url:
        base_url = "https://api.groq.com/openai/v1"
        model_name = model_name or "openai/gpt-oss-120b"
    if provider == "gemini" and not base_url:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
        model_name = model_name or "gemini-2.0-flash"
    if not base_url or not model_name:
        raise SystemExit("set LLM_BASE_URL and LLM_MODEL, or use --provider groq|gemini")
    model = OpenAICompatModel(base_url, model_name, key, max_tokens=700)
    return model, model, "live: %s" % model.name


def run(requests_path, out_path, dataset_dir, provider="auto", max_steps=8,
        vision_enabled=True, trace_dir=None, limit=None, pace_seconds=0.0):
    started = time.time()
    dataset = Dataset(dataset_dir)
    model, vision_model, label = build_model(provider)
    vision = Vision(vision_model, dataset_dir,
                    os.path.join(HERE, ".cache", "vision")) if vision_model else None

    with open(requests_path, newline="", encoding="utf-8") as fh:
        requests = list(csv.DictReader(fh))
    if limit:
        requests = requests[:limit]

    plans, fallbacks, validations = [], 0, 0
    for index, case in enumerate(requests, start=1):
        if pace_seconds and index > 1:
            time.sleep(pace_seconds)      # stay inside a provider's tokens-per-minute budget
        plan, result = agent_plan(dataset, case, model, vision, max_steps, trace_dir)
        plans.append(plan)
        fallbacks += 1 if result.fallback else 0
        validations += len(result.validation_errors)
        if index % 25 == 0:
            print("  %d/%d" % (index, len(requests)), file=sys.stderr)

    writer.write_output(out_path, plans)
    problems, stats = writer.check_output(out_path, [c["case_id"] for c in requests])
    summary = {
        "requests": len(requests),
        "out": out_path,
        "seconds": round(time.time() - started, 1),
        "provider": label,
        "model_calls": getattr(model, "calls", 0) if model else 0,
        "model_failures": getattr(model, "failures", 0) if model else 0,
        "prompt_tokens": getattr(model, "prompt_tokens", 0) if model else 0,
        "completion_tokens": getattr(model, "completion_tokens", 0) if model else 0,
        "vision_calls": vision.calls if vision else 0,
        "vision_cache_hits": vision.cache_hits if vision else 0,
        "vision_failures": vision.failures if vision else 0,
        "cases_with_fallback": fallbacks,
        "validation_errors": validations,
        "stats": stats,
        "problems": problems,
    }
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
        with open(os.path.join(trace_dir, "run_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--requests", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--provider", default="auto",
                        choices=["auto", "groq", "gemini", "openai", "scripted", "none"])
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--trace-dir", default=os.path.join(ROOT, "agent_traces"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pace-seconds", type=float, default=0.0,
                        help="sleep between cases to respect a tokens-per-minute limit")
    args = parser.parse_args(argv)

    requests_path = args.requests or os.path.join(
        args.dataset, "sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    out_path = args.out or os.path.join(ROOT, "samples_out.csv" if args.sample else "output.csv")

    summary = run(requests_path, out_path, args.dataset, provider=args.provider,
                  max_steps=args.max_steps, vision_enabled=not args.no_vision,
                  trace_dir=args.trace_dir, limit=args.limit, pace_seconds=args.pace_seconds)
    return 0 if not summary["problems"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
