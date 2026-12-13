#!/usr/bin/env python3
"""A two-minute demo that needs no API key and no private dataset.

It builds a tiny synthetic dataset in a temporary directory, then shows the three
things the system does:

    1. the input it was given,
    2. the allocation the rules choose, with the explanation they write,
    3. a proposal that breaks a rule, refused with the exact reason.

Run it:

    python3 demo/run_demo.py

Nothing here touches the network, the supplied dataset or any credential.
"""

import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import agent_main                                            # noqa: E402
import demo_dataset                                          # noqa: E402
from hr_orch.agent_plan import PlanTools                     # noqa: E402
from hr_orch.data import Dataset                             # noqa: E402


def rule(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    workdir = tempfile.mkdtemp(prefix="campaign-demo-")
    try:
        dataset_dir = demo_dataset.build(os.path.join(workdir, "dataset"))
        dataset = Dataset(dataset_dir)
        case = dataset.case("case_pub_01")

        rule("1. THE INPUT")
        print("request:  %s" % case["case_id"])
        print("budget:   $%s" % case["budget_usd"])
        print("objective: %s" % case["objective"])
        print("cutoff:   %s (nothing reported after this date is visible)" % case["as_of"])
        print("protected: %s %s %s%%" % (case["secondary_metric"],
                                         case["secondary_operator"],
                                         case["secondary_limit_pct"]))
        print("\nquestion:")
        for line in _wrap(case["question"]):
            print("  " + line)

        rule("2. THE ALLOCATION THE RULES CHOOSE")
        plan = agent_main.deterministic_plan(dataset, case)
        for row in plan["allocations_json"]:
            print("  fund %s in %s: $%.2f"
                  % (row["ad_variant_id"], row["scope"]["scope_id"],
                     row["allocation_usd"]))
        print("  unallocated: $%.2f" % plan["unallocated_budget_usd"])

        print("\nwhy, in the row's own words:")
        for line in _wrap(plan["rationale"]):
            print("  " + line)

        print("\nthe numbers behind the choice:")
        for entry in plan["decision_metrics_json"]:
            primary = entry["primary"]
            term = primary.get("term")
            extra = ""
            if term:
                extra = (" (contribution term %.2f/order from %s, %s projected orders)"
                         % (term["contribution_per_order"], term["limit_id"],
                            primary.get("projected_outcomes")))
            print("  %s in %s: %s = %s%s"
                  % (entry["ad_variant_id"], entry["scope"]["scope_id"],
                     primary["name"], primary["value"], extra))

        rule("3. A PROPOSAL THAT BREAKS A RULE, AND WHY IT IS REFUSED")
        tools = PlanTools(dataset, case)
        tools.call("overview", {"why": "see the eligible placements"})
        proposal = [{"ad": "ad_901", "scope": "scope_p1", "amount_usd": 50},
                    {"ad": "ad_903", "scope": "scope_p2", "amount_usd": 30}]
        print("proposed: " + ", ".join("%s in %s for $%.2f"
                                       % (r["ad"], r["scope"], r["amount_usd"])
                                       for r in proposal))
        answer = tools._tool_propose_plan(plan=proposal, why="trim both bookings")
        if answer["accepted"]:
            print("accepted: %s" % json.dumps(answer["accepted"]))
        for row in answer["rejected"]:
            print("  refused: %s" % row.get("reason"))
        print("\nnothing is written and no money moves: a refused proposal leaves the"
              "\nrules' plan in place.")

        rule("DONE")
        print("No API key was used, no network was touched, and the dataset is synthetic.")
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _wrap(text, width=68):
    words, line, out = text.split(), "", []
    for word in words:
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out


if __name__ == "__main__":
    sys.exit(main())
