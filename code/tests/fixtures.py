"""The synthetic dataset the fixture tests use.

The data itself lives in ``code/demo_dataset.py``, because the demo builds the
same dataset and one copy of it is enough. This module keeps the names the tests
already import.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from demo_dataset import (AS_OF, CASE, FIELDS, ADS, SCOPES, DELIVERIES,  # noqa: E402,F401
                          OUTCOMES, SECONDARY, LIMITS, DDL, ROWS, build)


def plan_row(dataset, case):
    """One output row, built in process from the deterministic plan."""
    import agent_main
    plan = agent_main.deterministic_plan(dataset, case)
    row = {"case_id": plan["case_id"],
           "unallocated_budget_usd": plan["unallocated_budget_usd"],
           "rationale": plan["rationale"]}
    for key in ("allocations_json", "decision_metrics_json", "comparisons_json",
                "creative_recommendations_json", "evidence_refs_json"):
        row[key] = json.dumps(plan[key])
    return row, plan
