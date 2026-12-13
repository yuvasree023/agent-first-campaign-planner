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
- `code/tests/` - the suite, run with `python3 -m unittest discover -s code/tests`.
  With `dataset/` supplied that is 82 tests: 81 pass and 1 skips. In a plain clone of
  this repository, where `dataset/` is not present, the same command runs 26 and
  skips 56 with a clear message. The 26 that run need no client data: 23 of them build
  a small synthetic dataset in a temporary directory and check the rules on it.

## Two-minute demo

    python3 demo/run_demo.py

No API key, no network and no supplied data: it builds a small synthetic dataset,
prints the allocation the rules choose with its explanation and the numbers behind
it, then shows a proposal that breaks a rule and the exact reason it is refused.

## Which path to use

Two paths share the same rules and the same evaluator.

- `code/agent_main.py` is the recommended one. The allocation, metrics,
  comparisons and evidence are computed in code exactly as in `code/main.py`; the
  model reads the terms and writes the rationale and the creative note, and a note
  that fails the check against the computed facts is discarded. A live model can
  change words, never money. `--provider none` writes the same rows from templates
  with no model call.
- `code/agent_first.py` is the experiment: the model chooses the split and the
  validator accepts or refuses it. It is kept because it is measured, not because
  it is better.

The measured comparison over the 37 sample requests, run live on 13 December 2026:
29 rows chosen by the model, 8 deterministic fallbacks, 34 of 37 allocations
identical to `code/main.py`, three different, and one of those three flagged by the
evaluator for funding a worse-ranked ad. The model does not beat the rules on
allocation; its demonstrated value is reading terms and explaining the row.

## Running it

    python3 code/agent_main.py --provider none                        # explanation-only, no key
    python3 code/agent_first.py --sample --provider scripted          # agent-first, offline
    python3 code/agent_first.py --provider scripted --out out.csv     # full batch, offline
    LLM_API_KEY=... python3 code/agent_first.py --cases <case id> --provider gemini --out out.csv
    python3 code/evaluation/main.py out.csv

The dataset is not included; put it at `dataset/`.

## Status

The deterministic path scores 500 of 500 on the scored set and 37 of 37 on the sample
requests, with no rationale flags. The agent-first loop has now been run live on all 37
sample requests: 29 model-chosen plans, 8 fallbacks, 34 of 37 allocations identical to
the deterministic path. Nothing is submitted anywhere.
