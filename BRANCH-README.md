# This branch: the exact code behind the submitted output

This branch carries the source of the frozen submission package, byte for byte, so the
code that produced the delivered `output.csv` can be read here. It is not `main`: `main`
carries a later public version with a no-key demo and more tests. This branch is the
submission version and is not developed further.

| item | value |
| --- | --- |
| submission code ZIP | `orchestrate-december-code.zip`, sha256 `8469f89d7a795b7f79c4bbef04d0d6405bf1ba397fe0062ae7629e379ca387e0` |
| delivered CSV | `orchestrate-december-output.csv`, sha256 `66e37f202617ed51e72406acbdc7eff4654e4b911e053e537eda7be12bf31de2` |
| files here | 21, every one byte-identical to its entry in the ZIP above |

## What is here, and what was left out

Kept: `code/main.py` (the deterministic path that produced the delivered CSV), the
`code/hr_orch` package, the evaluator in `code/evaluation`, the experimental agent entry
points, `compare_samples.py`, and the two READMEs from the archive.

Left out, on purpose:

- `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`: generated reports.
  The first lists a verdict for every scored request, which is supplied-case material.
- `code/tests/`: the tests quote identifiers and a few values from the supplied dataset.
  They ship in the ZIP; they are not needed to run the plan.
- the supplied dataset, the delivered CSV, transcripts, traces and logs: never in this
  branch.
- no credentials of any kind.

None of the removals touches the run. `python3 code/main.py` reads only `dataset/` from
the repository root, which the challenge supplies; nothing under `code/evaluation` or
`code/tests` is imported by it.

## How it was verified

- Every one of the 21 files was compared by sha256 against its entry in the delivered
  ZIP: 21 of 21 identical.
- Every Python file compiles under Python 3.10.
- The delivered CSV is the output of `code/main.py` on the supplied dataset, and the
  independent evaluator passes all 500 rows; that check was run against the full archive
  before it was delivered, and the archive itself is unchanged.

## Running it

    python3 code/main.py                    # writes output.csv from the supplied dataset/
    python3 code/evaluation/main.py         # independent evaluator over that output.csv

Python 3.10 or newer, standard library only, no network, no API key.
