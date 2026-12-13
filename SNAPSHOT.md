# Source snapshot: improved December build

This branch is the improved source for the Orchestrate December challenge entry, published as
source only. It corresponds to the private archive `orchestrate-december-improved-code.zip`
and the CSV that archive produces, `orchestrate-december-output-improved.csv`.

What is here: `code/` (the planner, the creative reader, the fact checker, the allocator, the
separate evaluator), `compare_samples.py`, `verify.py`, `README-run.md` and `NEXT-VERSION.md`.

What is deliberately not here:

* the supplied dataset, media and SQLite tables, which the challenge provides and this branch
  does not redistribute;
* every CSV, including the output CSV and the worked sample plans;
* `code/tests/`, because its fixtures quote supplied records and case identifiers;
* the check scripts under `benchmark/` and `handcheck_suggestions.py`, for the same reason;
* generated reports, traces, logs, caches and any credential.

The source matches the private archive file for file except one docstring in
`code/hr_orch/explain.py`, where a quoted line of supplied ad copy is described rather than
reproduced. Behaviour is unchanged: with the supplied dataset in place, `python3 code/main.py`
writes a CSV whose sha256 is
`90a2fd2071e465f8faac4ec6b0e4341b3360e7afb502d3c6673bab8f62ff20b9`, the same file the private
archive produces.

This is source. It is not evidence that anything was submitted: the challenge upload is a
separate step only the account holder can take, and whether it happened is not recorded here.
