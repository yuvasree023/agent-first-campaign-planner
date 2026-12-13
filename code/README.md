# Campaign budget agent

One plan per marketing request: which ad variants to fund, in which placement, for how
much, the metric evidence behind each booking, the completed or proposed comparison, the
creative note when the request asks for one, the source rows, and a short rationale.

This README describes the agent-first entry point, ``code/agent_first.py``, which is the
experimental path: the model chooses the plan. It reads the request, decides which evidence
to inspect, states the terms it read, and commits a budget split through a tool. Python holds the client's
rules and checks every part of that split: the `as_of` cutoff, eligibility, the protected
metric, the placement cap, the ad cap, the budget, and the client's objective. A split the
model never commits, or one that does not match what the validator accepted, is replaced by
the deterministic plan and marked as a fallback.

Measured on 37 live sample requests, that path reproduced the deterministic plan on 34 of
37 rows, needed a fallback on 8, and produced one allocation the evaluator flags as worse
than the rules'. The recommended path is therefore the opposite split of duties: the rules
decide the allocation and the model reads the terms and writes a checked explanation, which
is what ``code/agent_main.py`` does.

## Setup

Python 3.9 or newer, standard library only. No install step, no lockfile. A live model needs
an OpenAI-compatible endpoint and a key; the offline paths need neither.

```bash
python3 code/agent_first.py --sample --provider scripted        # offline, no key
python3 code/agent_first.py --provider scripted --out out.csv   # full batch, offline
LLM_API_KEY=... python3 code/agent_first.py --cases <case id> --provider gemini --out out.csv
```

The run needs the supplied `dataset/` directory in place, unchanged. It is not part of this
repository.

## Where things are

- `hr_orch/agent_plan.py` - the planning loop, the planning tools, the validator
- `hr_orch/agent_tools.py` - the read-only evidence tools
- `hr_orch/terms.py` - signed contribution terms read from the ad limit rows
- `hr_orch/allocate.py` - eligibility, ranking, caps, the deterministic split
- `hr_orch/metrics.py`, `hr_orch/data.py` - the cutoff and the metric arithmetic
- `hr_orch/explain.py`, `hr_orch/writer.py` - the row's prose and its format
- `agent_first.py` - the runner, with per-case traces
- `evaluation/main.py` - the evaluator: it re-derives each plan and writes
  `evaluation.md` and `usage_report.md`
- `tests/` - the suite: `python3 -m unittest discover -s code/tests`. 82 tests with
  `dataset/` supplied (81 pass, 1 skip); 26 run and 56 skip without it, and
  `tests/fixtures.py` builds the synthetic dataset the 23 fixture tests use.

## Evidence status

Offline on the final revision: both paths pass 500 of 500 rows under the evaluator, and the
37 worked samples match on allocations and unallocated amounts. Live: six held-out cases
closed on an earlier revision of this work, with no fallbacks; the final validator change is
covered by offline regressions rather than by a new live run. Nothing here has been
submitted to anything.
