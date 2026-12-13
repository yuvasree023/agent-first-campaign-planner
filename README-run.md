# How to run this code

Python 3.10 or newer, standard library only. No third-party packages, no network access,
no model API key needed for the plan itself.

    unzip orchestrate-december-code.zip
    cd <unzipped directory>
    python3 code/main.py            # writes output.csv at the repo root

The program reads the supplied `dataset/` directory from the repository root: the CSVs
(marketing_requests.csv, sample_marketing_requests.csv, sample_output.csv) and the eight
SQLite tables. The dataset is provided by the challenge and is not part of this archive.

Reproduce the delivered file:

    python3 code/main.py
    # output.csv is byte-identical to orchestrate-december-output.csv

Check it with the independent evaluator:

    python3 code/evaluation/main.py
    # writes evaluation/evaluation.md: 500 of 500 rows PASS

Run the tests (dataset-dependent ones skip when dataset/ is absent):

    python3 -m unittest discover -s code/tests

Other entry points:

    python3 code/agent_main.py --sample --provider scripted   # agent path, no key needed
    python3 code/agent_first.py --sample --provider scripted  # experimental: model chooses

The delivered output.csv comes from code/main.py, the deterministic path. The experimental
agent path is included for completeness and is not what produced it.
