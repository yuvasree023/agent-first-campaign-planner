# Agent-first campaign planner

Work in progress. End-to-end planning with a live model is not yet validated for this snapshot. The model chooses what evidence to inspect and proposes a campaign budget split. Python validates the proposed split against cutoff, eligibility, metric and spending rules. If the loop does not finish with an accepted proposal, it falls back to a deterministic plan.

The runner needs compatible inputs supplied separately. This repository does not include the challenge data, media, statements, results, fixture-dependent tests, or run traces. Python 3 is required; visual analysis of video uses ffmpeg.

Inspect the runner options:

```sh
python3 code/agent_first.py --help
```

With compatible input files available locally:

```sh
python3 code/agent_first.py --dataset /path/to/inputs --sample --provider scripted
```

The scripted provider does not call an external model. Configure model credentials in your environment for a live run. Do not commit credentials, input files, or generated traces.
