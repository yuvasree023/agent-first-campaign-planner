"""Shared test helpers.

A clone of this repository does not include the dataset, and it does not include
generated outputs. Tests that need either skip with a clear message instead of
failing, and any row a test needs is built in process rather than read from a
CSV that a previous run happened to leave behind.
"""

import csv
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
DATASET = os.path.join(ROOT, "dataset")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

REQUESTS = os.path.join(DATASET, "marketing_requests.csv")
SAMPLES = os.path.join(DATASET, "sample_marketing_requests.csv")


def dataset_available():
    return os.path.exists(REQUESTS) and os.path.exists(SAMPLES)


def require_dataset(testcase):
    """Skip the whole class when the dataset is not present."""
    if not dataset_available():
        raise unittest.SkipTest("dataset/ is not present; see the README")


def needs_dataset(cls):
    """Mark each test in the class skipped when the dataset is absent.

    A skip raised from ``setUpClass`` is reported once for the whole class, so
    a run without the dataset says "3 tests, 18 skipped" for a suite of 59.
    Skipping per test keeps the number the runner reports equal to the number
    it discovered, which is the number the READMEs quote.
    """
    if dataset_available():
        return cls
    return unittest.skip("dataset/ is not present; see the README")(cls)


def case_rows(path=SAMPLES):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def find_case(case_id, path=SAMPLES):
    for case in case_rows(path):
        if case["case_id"] == case_id:
            return case
    raise unittest.SkipTest("case %s is not in the dataset" % case_id)


def plan_row(case):
    """One output row for a case, built in process from the deterministic path."""
    import agent_main
    from hr_orch.data import Dataset
    dataset = Dataset(DATASET)
    plan = agent_main.deterministic_plan(dataset, case)
    row = {"case_id": plan["case_id"],
           "unallocated_budget_usd": plan["unallocated_budget_usd"],
           "rationale": plan["rationale"]}
    for key in ("allocations_json", "decision_metrics_json", "comparisons_json",
                "creative_recommendations_json", "evidence_refs_json"):
        row[key] = json.dumps(plan[key])
    return row
