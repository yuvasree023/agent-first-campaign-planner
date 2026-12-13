#!/usr/bin/env python3
"""Agent-first runner: the model chooses the campaign path, Python validates it.

    python3 code/agent_first.py --sample --provider scripted   # offline plumbing test
    python3 code/agent_first.py --cases case_01 --provider groq  # one live trace

Each run writes ``<trace-dir>/<case>.json`` with the whole trace: every tool
call and why, the proposed split, the validator's verdict, the ranked default it
was compared against, and whether the finished plan matched what was accepted.
"""

import argparse
import csv
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from hr_orch import allocate, explain, writer                        # noqa: E402
from hr_orch.agent import OpenAICompatModel, QuotaExhausted, ScriptedPlanner         # noqa: E402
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
    model = OpenAICompatModel(base_url, model_name, key, max_tokens=700,
                              min_interval=float(os.environ.get("LLM_MIN_INTERVAL") or 0))
    return model, model, "live: %s" % model.name


def deterministic_reference(dataset, case):
    candidates = allocate.build_candidates(dataset, case, case["as_of"])
    allocations, unallocated = allocate.allocate(case, candidates)
    return [{"ad": a["ad_variant_id"], "scope": a["scope"]["scope_id"],
             "amount_usd": a["allocation_usd"]} for a in allocations], unallocated


def _rationale_for(case, candidates, allocations, unallocated, top, comparisons, justification):
    """The agent's own words when they are specific enough, otherwise the row's.

    A rationale has to name what was funded and for how much, and a row that
    funds nothing has to say that. The agent's sentence is used only when it
    passes those checks; otherwise the deterministic wording is used, so a vague
    or generic sentence never becomes the reason on a row.
    """
    template = explain.rationale(case, candidates, allocations, unallocated, top, comparisons, None)
    if not justification:
        return template
    text = justification.strip()
    if not allocations:
        return text if re.search(r"nothing|no eligible|unallocated|hold", text, re.I) else template
    funded = [row["ad_variant_id"] for row in allocations]
    names_every_ad = all(ad in text for ad in funded)
    quoted = {round(float(m), 2) for m in re.findall(r"\$([0-9]+(?:\.[0-9]+)?)", text)}
    quotes_every_amount = all(
        round(float(row["allocation_usd"]), 2) in quoted
        or round(float(row["allocation_usd"]) + 0.01, 2) in quoted
        or round(float(row["allocation_usd"]) - 0.01, 2) in quoted
        for row in allocations)
    return text if (names_every_ad and quotes_every_amount) else template


def row_from_agent(dataset, case, result):
    """One output row built from the plan the agent committed and the validator accepted."""
    candidates = allocate.build_candidates(dataset, case, case["as_of"])
    accepted = (result.plan or {}).get("allocations") or []
    allocations = [{"ad_variant_id": row["ad"], "scope": {"scope_id": row["scope"]},
                    "allocation_usd": row["amount_usd"]} for row in accepted]
    unallocated = (result.plan or {}).get("unallocated_usd")
    funded = {(row["ad"], row["scope"]) for row in accepted}
    ranked = allocate.ranking(case["objective"], candidates)
    top = next((c for c in ranked if (c.ad_id, c.scope_id) in funded),
               ranked[0] if ranked else None)
    comparisons = explain.comparisons(case, dataset, candidates, allocations, top)
    creative = explain.creative_recommendations(case, dataset, candidates, top, None)
    return {
        "case_id": case["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": explain.decision_metrics(candidates, case["objective"]),
        "creative_recommendations_json": creative,
        "comparisons_json": comparisons,
        "evidence_refs_json": explain.evidence_refs(case, dataset, candidates, allocations,
                                                    comparisons, creative),
        "rationale": _rationale_for(case, candidates, allocations, unallocated, top,
                                    comparisons, result.justification),
    }


def _provenance_line(out_path, record):
    """Write who chose this row and why it fell back, next to the output.

    The per-case stderr line is the only place this used to live, and a live
    pass is often read from a file later, when the terminal output is gone. This
    keeps the same facts in a sidecar that travels with the CSV: who chose the
    row, how the case finished, and the exact reason a proposal was refused.
    """
    if not out_path:
        return
    calls = record.get("plan_calls") or []
    line = {
        "case_id": record["case_id"],
        "plan_source": record.get("plan_source"),
        "finish_reason": record.get("finish_reason"),
        "differs_from_default": record.get("differs_from_default"),
        "evidence_informed": record.get("evidence_informed"),
        "plan_calls": len(calls),
        "violations": [c.get("violation") for c in calls if c.get("violation")],
        "steps": len((record.get("trace") or {}).get("steps") or []),
    }
    path = out_path + ".provenance.jsonl"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


def _merge_csv(path, part_path):
    """Fold a part file into the output, keeping every field's text as written.

    The rows carry JSON in a column, so they must be copied as text: rebuilding
    them through the writer would quote the JSON a second time.
    """
    with open(part_path, newline="", encoding="utf-8") as fh:
        part_reader = csv.DictReader(fh)
        part_fields = part_reader.fieldnames
        part = list(part_reader)
    rows, fields = [], part_fields
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames or part_fields
            rows = list(reader)
    seen = {r["case_id"] for r in rows}
    rows.extend(r for r in part if r["case_id"] not in seen)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.DictWriter(fh, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)
    os.remove(part_path)


def _ledger_path(out_path, suffix):
    """The ledger belongs to the final output file, not to a chunk's part file."""
    base = out_path[:-len(".part")] if out_path.endswith(".part") else out_path
    return base + suffix


def _usage_ledger(out_path, case_id, model, seconds, before=None):
    """One line per case, holding that case's own calls, tokens and time.

    The model counters are cumulative for the process, so the line stores the
    difference from where the case started.
    """
    if not out_path:
        return
    before = before or {}
    entry = {"case_id": case_id, "seconds": round(seconds, 1),
             "model_calls": getattr(model, "calls", 0) - before.get("calls", 0),
             "prompt_tokens": getattr(model, "prompt_tokens", 0) - before.get("prompt", 0),
             "completion_tokens": getattr(model, "completion_tokens", 0) - before.get("completion", 0)}
    with open(_ledger_path(out_path, ".usage.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def cumulative_usage(out_path):
    """Totals over every chunk written for this output file."""
    path = _ledger_path(out_path or "", ".usage.jsonl")
    totals = {"cases": 0, "seconds": 0.0, "model_calls": 0,
              "prompt_tokens": 0, "completion_tokens": 0}
    if not out_path or not os.path.exists(path):
        return totals
    seen = set()
    for line in open(path, encoding="utf-8"):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("case_id") in seen:
            continue
        seen.add(entry.get("case_id"))
        totals["cases"] += 1
        for key in ("seconds", "model_calls", "prompt_tokens", "completion_tokens"):
            totals[key] += entry.get(key) or 0
    return totals


def run(cases, dataset_dir, provider="scripted", trace_dir=None, max_steps=10,
        vision_enabled=True, pace_seconds=0.0, out_path=None, case_timeout=0.0,
        request_budget=0):
    dataset = Dataset(dataset_dir)
    model, vision_model, label = build_model(provider)
    vision = Vision(vision_model, dataset_dir,
                    os.path.join(HERE, ".cache", "vision")) if vision_model else None
    started = time.time()
    out = []
    rows = []
    for index, case in enumerate(cases, start=1):
        if pace_seconds and index > 1:
            time.sleep(pace_seconds)
        if request_budget and getattr(model, "calls", 0) >= request_budget:
            print("request budget %d reached; stopping before %s"
                  % (request_budget, case["case_id"]), file=sys.stderr)
            break
        case_started = time.time()
        case_before = {"calls": getattr(model, "calls", 0) if model else 0,
                       "prompt": getattr(model, "prompt_tokens", 0) if model else 0,
                       "completion": getattr(model, "completion_tokens", 0) if model else 0}
        loop = PlanLoop(dataset, case, model, vision=vision if vision_enabled else None,
                        max_steps=max_steps,
                        deadline=(case_started + case_timeout) if case_timeout else None)
        try:
            result = loop.run()
        except QuotaExhausted as exc:
            # Stop the whole pass: the daily allowance is gone, so later cases
            # would fail the same way and only waste the clock.
            print("%s  quota exhausted: %s" % (case["case_id"], exc), file=sys.stderr)
            summary_quota = {"cases": len(out), "quota_exhausted": str(exc),
                             "stopped_at": case["case_id"]}
            if out_path:
                summary_quota["cumulative"] = cumulative_usage(out_path)
            print(json.dumps(summary_quota, indent=2))
            return summary_quota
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
        timed_out = result.finish_reason == "case timeout"
        if timed_out:
            record["plan_source"] = "timeout"
        out.append(record)
        if out_path and not timed_out:
            # A timeout emits no row at all: a deterministic fallback is only
            # counted when the run actually produced one.
            rows.append(row_from_agent(dataset, case, result))
            # Write after every case: a long live pass is often stopped by the
            # clock or by quota, and the cases already done have to survive.
            writer.write_output(out_path, rows)
        _usage_ledger(out_path, case["case_id"], model, time.time() - case_started,
                      before=case_before)
        _provenance_line(out_path, record)
        if timed_out:
            with open(_ledger_path(out_path or "agent", ".timeouts.jsonl"), "a",
                      encoding="utf-8") as fh:
                fh.write(json.dumps({"case_id": case["case_id"],
                                     "seconds": round(time.time() - case_started, 1),
                                     "steps": len(record.get("plan_calls") or [])}) + "\n")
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
        "cases_timed_out": sum(1 for r in out if r["plan_source"] == "timeout"),
        "plans_differing_from_default": sum(1 for r in out if r["differs_from_default"]),
        "evidence_informed": sum(1 for r in out if r["evidence_informed"]),
        "records": out,
    }
    if out_path:
        summary["cumulative"] = cumulative_usage(out_path)
    if out_path and rows:
        writer.write_output(out_path, rows)
        problems, stats = writer.check_output(out_path, [c["case_id"] for c in cases])
        summary["out"] = out_path
        summary["out_stats"] = stats
        summary["out_problems"] = problems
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


def probe(provider):
    """One tiny completion: proves the credential and model answer, at near-zero cost."""
    model, _vision, label = build_model(provider)
    if model is None:
        raise SystemExit("provider %r has no model to probe" % provider)
    started = time.time()
    reply = model.chat([{"role": "user", "content": "Reply with the single word: ready"}])
    elapsed = round(time.time() - started, 1)
    ok = reply is not None
    print(json.dumps({"provider": label, "answered": ok, "seconds": elapsed,
                      "error": None if ok else getattr(model, "last_error", "")}, indent=2))
    return 0 if ok else 2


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
    parser.add_argument("--out", default=None,
                        help="write an output.csv from the plans the agent committed")
    parser.add_argument("--trace-dir", default=os.path.join(ROOT, "agent_first_traces"))
    parser.add_argument("--request-budget", type=int, default=0,
                        help="stop the pass once this many model calls were made")
    parser.add_argument("--case-timeout", type=float, default=0.0,
                        help="per-case wall-clock budget in seconds; 0 means none")
    parser.add_argument("--resume", action="store_true",
                        help="skip cases already in --out and append the new rows to it")
    parser.add_argument("--probe", action="store_true",
                        help="one tiny completion to check the credential and model, then stop")
    args = parser.parse_args(argv)

    if args.probe:
        return probe(args.provider)

    path = os.path.join(args.dataset, "sample_marketing_requests.csv" if args.sample
                        else "marketing_requests.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        requests = list(csv.DictReader(fh))
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",")}
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit:
        requests = requests[:args.limit]

    # A live pass is long and quota-limited, so it has to survive being stopped:
    # --resume skips the cases already written and appends the new ones.
    already = []
    target = args.out
    if (args.resume and args.out and os.path.exists(args.out + ".part")
            and os.path.exists(args.out)):
        # A stopped pass left its rows in the part file; fold them in first so the
        # work already done is not repeated.
        _merge_csv(args.out, args.out + ".part")
    if args.resume and args.out and os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8") as fh:
            already = [r["case_id"] for r in csv.DictReader(fh)]
        # A case already recorded as a timeout counts as attempted: retrying it
        # would block the ones after it for the same reason it timed out.
        ledger = args.out + ".timeouts.jsonl"
        if os.path.exists(ledger):
            for line in open(ledger, encoding="utf-8"):
                try:
                    cid = json.loads(line).get("case_id")
                except ValueError:
                    continue
                if cid and cid not in already:
                    already.append(cid)
        requests = [r for r in requests if r["case_id"] not in set(already)]
        target = args.out + ".part"
        print("resuming: %d case(s) already in %s, %d to run"
              % (len(already), args.out, len(requests)))
        if not requests:
            print("nothing left to run")
            return 0

    run(requests, args.dataset, provider=args.provider, trace_dir=args.trace_dir,
        max_steps=args.max_steps, vision_enabled=not args.no_vision,
        pace_seconds=args.pace_seconds, out_path=target, case_timeout=args.case_timeout,
        request_budget=args.request_budget)

    if target != args.out and os.path.exists(target):
        _merge_csv(args.out, target)
        print("merged %s into %s" % (target, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
