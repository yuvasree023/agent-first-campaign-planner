# How to run this code

Python 3.10 or newer, standard library only. No third-party packages, no network access,
no model API key needed for the plan itself.

    unzip orchestrate-december-code.zip
    cd <unzipped directory>
    python3 code/main.py            # writes output.csv at the repo root

The program reads the supplied `dataset/` directory from the repository root: the CSVs
(marketing_requests.csv, sample_marketing_requests.csv, sample_output.csv) and the eight
SQLite tables. The dataset is provided by the challenge and is not part of this archive.

Reproduce the improved file:

    python3 code/main.py
    # output.csv is byte-identical to orchestrate-december-output-improved.csv

That improved CSV is not the same file as the earlier orchestrate-december-output.csv: the
creative suggestion column changed, which is the point of this revision. Allocations,
unallocated budget and every deciding metric value are unchanged on all 500 rows, so the
decision columns of the two files agree row for row.

Check it with the separate evaluator, which re-reads every row against the raw records
and shares only the dataset loader with the planner:

    python3 code/evaluation/main.py
    # writes evaluation/evaluation.md: 500 of 500 rows PASS

Run the tests (dataset-dependent ones skip when dataset/ is absent). This copy ships the
tests it runs; the public branch does not, and says so:

    python3 -m unittest discover -s code/tests

Other entry points:

    python3 code/agent_main.py --sample --provider scripted   # agent path, no key needed
    python3 code/agent_first.py --sample --provider scripted  # experimental: model chooses

The delivered output.csv comes from code/main.py, the deterministic path. The experimental
agent path is included for completeness and is not what produced it.

## What this code is, and what it is not

This is source. It is not evidence that anything was submitted: the challenge upload is
a separate step only the account holder can take, and whether that happened is not
recorded here. This archive pairs with orchestrate-december-output-improved.csv. The
earlier pair, orchestrate-december-code.zip and orchestrate-december-output.csv, is kept
unchanged as the backup, and the public branch submission-verified-13dec carries that
earlier source, not this one.
