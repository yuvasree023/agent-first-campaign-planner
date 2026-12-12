#!/usr/bin/env python3
"""Agent-first runner: the model chooses the campaign path, Python validates it.

    python3 code/agent_first.py --sample --provider scripted   # offline plumbing test
    python3 code/agent_first.py --limit 1 --provider groq  # one live trace

Each run writes ``<trace-dir>/<case>.json`` with the whole trace: every tool
call and why, the proposed split, the validator's verdict, the ranked default it
was compared against, and whether the finished plan matched what was accepted.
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

from hr_orch import allocate                                        # noqa: E402
from hr_orch.agent import OpenAICompatModel, ScriptedPlanner         # noqa: E402
from hr_orch.agent_plan import PlanLoop, ScriptedPlanModel          # noqa: E402
from hr_orch.data import Dataset                                    # noqa: E402
from hr_orch.vision import Vision                                   # noqa: E402

ROOT = os.path.dirname(HERE)
DEFAULT_DATASET = os.path.join(ROOT, "dataset")


def build_model(provider):
    key = (os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
           or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY"))
    base_url = os.environ.get("LLM_BASE_URL")
    model_name = os.environ.get("LLM_MODEL")
    if provider == "scripted":
        return ScriptedPlanModel(), None, "scripted stand-in (no model)"
    if not key:
        raise SystemExit("provider %r needs a key in LLM_API_KEY/GROQ_API_KEY/OPENAI_API_KEY/"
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


def deterministic_reference(dataset, case):
    candidates = allocate.build_candidates(dataset, case, case["as_of"])
    allocations, unallocated = allocate.allocate(case, candidates)
    return [{"ad": a["ad_variant_id"], "scope": a["scope"]["scope_id"],
             "amount_usd": a["allocation_usd"]} for a in allocations], unallocated


def run(cases, dataset_dir, provider="scripted", trace_dir=None, max_steps=10,
        vision_enabled=True, pace_seconds=0.0):
    dataset = Dataset(dataset_dir)
    model, vision_model, label = build_model(provider)
    vision = Vision(vision_model, dataset_dir,
                    os.path.join(HERE, ".cache", "vision")) if vision_model else None
    started = time.time()
    out = []
    for index, case in enumerate(cases, start=1):
        if pace_seconds and index > 1:
            time.sleep(pace_seconds)
        loop = PlanLoop(dataset, case, model, vision=vision if vision_enabled else None,
                        max_steps=max_steps)
        result = loop.run()
        reference, reference_unallocated = deterministic_reference(dataset, case)
        record = {
            "case_id": case["case_id"],
            "budget_usd": case.get("budget_usd"),
            "plan_source": result.plan_source,
            "path": result.path,
            "evidence_informed": result.evidence_informed,
            "plan_calls": result.plan_calls,
            "finished_plan": (result.plan or {}).get("allocations"),
            "unallocated_usd": (result.plan or {}).get("unallocated_usd"),
            "ranked_default": reference,
            "default_unallocated_usd": reference_unallocated,
            "differs_from_default": (result.plan or {}).get("allocations") != reference,
            "inspected": result.inspected,
            "validation_errors": result.validation_errors,
            "finish_reason": result.finish_reason,
            "trace": result.as_dict(),
        }
        out.append(record)
        print("%s  source=%s  differs_from_default=%s  evidence_informed=%s  funded=%d  unallocated=%s  %s"
              % (case["case_id"], result.plan_source, record["differs_from_default"],
                 result.evidence_informed, len(record["finished_plan"] or []),
                 record["unallocated_usd"], result.finish_reason), file=sys.stderr)
    summary = {
        "cases": len(out),
        "provider": label,
        "seconds": round(time.time() - started, 1),
        "model_calls": getattr(model, "calls", 0) if model else 0,
        "model_failures": getattr(model, "failures", 0) if model else 0,
        "prompt_tokens": getattr(model, "prompt_tokens", 0) if model else 0,
        "completion_tokens": getattr(model, "completion_tokens", 0) if model else 0,
        "vision_calls": vision.calls if vision else 0,
        "plans_from_agent": sum(1 for r in out if r["plan_source"] == "agent"),
        "plans_from_fallback": sum(1 for r in out if r["plan_source"] == "fallback"),
        "plans_differing_from_default": sum(1 for r in out if r["differs_from_default"]),
        "evidence_informed": sum(1 for r in out if r["evidence_informed"]),
        "records": out,
    }
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
        for record in out:
            with open(os.path.join(trace_dir, "%s.json" % record["case_id"]), "w",
                      encoding="utf-8") as fh:
                json.dump(record, fh, indent=2)
        with open(os.path.join(trace_dir, "run_summary.json"), "w", encoding="utf-8") as fh:
            json.dump({k: v for k, v in summary.items() if k != "records"}, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--cases", default=None, help="comma separated case ids")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--provider", default="scripted",
                        choices=["scripted", "auto", "groq", "gemini", "openai"])
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--pace-seconds", type=float, default=0.0)
    parser.add_argument("--trace-dir", default=os.path.join(ROOT, "agent_first_traces"))
    args = parser.parse_args(argv)

    path = os.path.join(args.dataset, "sample_marketing_requests.csv" if args.sample
                        else "marketing_requests.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        requests = list(csv.DictReader(fh))
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",")}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit:
        requests = requests[:args.limit]

    run(requests, args.dataset, provider=args.provider, trace_dir=args.trace_dir,
        max_steps=args.max_steps, vision_enabled=not args.no_vision,
        pace_seconds=args.pace_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
