# Agent-first campaign planner

A campaign planning agent. A language model reads a client request, chooses which
evidence to inspect, states the terms it read, and commits a budget split through a
`propose_plan` tool. Python holds the client's rules and checks every part of the plan:
the as_of cutoff, eligibility, the protected metric, the placement cap, the ad cap, the
budget, and the client's objective.

## What the model decides, and what code decides

The model decides the path: which evidence matters, which booking or bookings to fund,
how much of the budget to commit, and what to say about the creative. Code decides
whether that path is legal, and replaces it with the deterministic plan, marked as a
fallback, when the model never commits one or commits one that does not match what the
validator accepted.

## Terms from text, checked before use

Three kinds of claim go through `propose_terms`, and each is checked against its own
source: a contribution per qualifying order against the ad-limit row that states it, a
per-unit value against the request text, and a measurement note against the outcome
report that carries it. Reading the request and the notes is free; a claim is only a term
once code has verified it.

## Layout

- `code/hr_orch/agent_plan.py` - the planning loop, the planning tools and the validator
- `code/hr_orch/agent_tools.py` - the read-only evidence tools
- `code/hr_orch/agent.py` - the model client, the message protocol and the tool schema
- `code/hr_orch/terms.py` - signed contribution terms read from the limit rows
- `code/hr_orch/allocate.py`, `metrics.py`, `data.py`, `explain.py`, `writer.py` - the
  deterministic rules
- `code/agent_first.py` - the runner: one case or many, offline stand-in or a live model
- `code/evaluation/main.py` - the evaluator, which re-derives each plan and writes
  `evaluation.md` and `usage_report.md`
- `code/tests/` - 41 tests

## Running it

    python3 code/agent_first.py --sample --provider scripted          # offline, no key
    python3 code/agent_first.py --provider scripted --out out.csv     # full batch, offline
    LLM_API_KEY=... python3 code/agent_first.py --cases case_59 --provider gemini --out out.csv
    python3 code/evaluation/main.py out.csv

The dataset is not included; put it at `dataset/`.

## Status

Verified end to end with a live model on six held-out cases, and offline over the full
batch with the scripted stand-in. Not validated on a live full batch, and not submitted
anywhere.
