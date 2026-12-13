# The agent path: what it does, and what has actually been run

Written 13 December 2026. This describes the agent-first build in this directory. It is not
a submission, and nothing has been uploaded to a contest.

## The short version

Earlier, the money was decided by Python before the model ran, and the model could only
reword a sentence. That is no longer the case. For each request the model reads the brief,
chooses which evidence to inspect, states the terms it read, and commits a budget split
through a `propose_plan` tool. Code then checks that split against the client's rules and
either accepts it or refuses the rows with reasons. The model can also look at a creative:
an image, or four frames of a video (the opening frame, then 15, 50 and 90 percent),
described by a multimodal model and cached per ad.

## What the model decides, and what code decides

This is the experimental agent-first path (``code/agent_first.py``). Here the model decides
the path: which evidence matters, which booking or bookings to fund, how
much of the budget to commit, whether to hold the budget, and what to say about the
creative. Code decides whether that path is legal. It applies the `as_of` cutoff,
eligibility, the protected metric, the placement cap, the ad cap and the budget, and it
refuses a row that contradicts the client's objective. If the model never commits a split,
or commits one that does not match what the validator accepted, the deterministic plan is
used and the run is marked as a fallback.

Measured over 37 live sample requests, this path matched the deterministic plan on 34 of
them, fell back on 8, and produced one allocation the evaluator flags. The recommended
configuration keeps allocation in code and uses the model only to read terms and explain;
see ``code/agent_main.py`` and the top-level README.

## Terms from text, checked before they are used

Three kinds of claim go through `propose_terms`, and each is checked against its own source
before it can influence a plan:

- a contribution per qualifying order, against the ad-limit row that states it and is in
  force at the cutoff;
- a per-unit value, against the request text for that ad;
- a measurement note, against the outcome report that carries it, by quote.

Reading is free: `overview`, `outcomes` and `measurement_notes` let the model read the
request and the notes. Only claims it states are checked, and only verified claims count as
terms. A refused claim comes back with the reason and changes nothing.

## What has actually been run

- Offline, final revision: the deterministic path and the agent path both pass 500 of 500
  rows under the evaluator; the agent path writes its own `output.csv`. The suite is
  `python3 -m unittest discover -s code/tests`: 82 tests with `dataset/` supplied (81
  pass, 1 skip), and 26 run and 56 skip in a clone without it. The 37 worked samples
  match on allocations and unallocated amounts.
- Live, in two passes, with the plan fixed to the rules' plan unless one cited change beats
  it: on the 37 sample requests, both passes produced allocations identical to the rules'
  plan in 37 of 37 rows. Pass one passed the evaluator 37 of 37. Pass two passed 36 of 37:
  the one failure was the model's sentence, which named an ad the row does not fund, and the
  pre-write check now refuses exactly that. The model wrote the note on 21 rows and the rules' template on 16; every
  fallback keeps the rules' allocation. That pass cost 163 model calls and 550,165
  prompt tokens, against 276 calls and 1,050,562 prompt tokens for the earlier revision
  on the same requests.
- Live, earlier revision: six held-out cases with a free-tier model, five in one run and case 59 in another,
  all six plans from the model with no fallback. Those closed on an earlier revision than
  the final validator change, which is covered by offline regressions instead.
- Vision: exercised directly against a video creative - four frames, product and on-screen
  text extracted, cached on the second call. That was not an end-to-end agent case that
  needed a creative note.

## How to run it

```bash
python3 agent_first.py --sample --provider scripted              # offline, no key
python3 agent_first.py --provider scripted --out out.csv         # full batch, offline
LLM_API_KEY=... python3 agent_first.py --cases <case id> --provider gemini --out out.csv
python3 evaluation/main.py out.csv                               # writes evaluation.md
                                                                 # and usage_report.md
```

Traces land in `agent_first_traces/`. The dataset is not part of this repository.
