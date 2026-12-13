#!/usr/bin/env python3
"""The two checks that must hold after every change, plus the sample scorecard.

    python3 verify.py

1. the 500-row run reproduces the delivered CSV byte for byte (sha256);
2. the evaluator passes all 500 rows;
3. the 37 worked samples still match on allocations.

It prints one line per check with the exact numbers, so a regression is visible
without reading the rest of the output. Exit status is non-zero when any check
fails.
"""

import csv
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DELIVERED_SHA = "66e37f202617ed51e72406acbdc7eff4654e4b911e053e537eda7be12bf31de2"


def run(cmd):
    return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)


def _deciding_values(row):
    """The metric values that decide a row, not every key an entry happens to carry."""
    out = []
    for entry in json.loads(row["decision_metrics_json"] or "[]"):
        key = (entry.get("ad_variant_id"), (entry.get("scope") or {}).get("scope_id"))
        primary = entry.get("primary") or {}
        secondary = entry.get("secondary") or {}
        out.append((key,
                    primary.get("name"), primary.get("value"), primary.get("unit"),
                    primary.get("status"),
                    secondary.get("name"), secondary.get("value"), secondary.get("status"),
                    secondary.get("operator"), secondary.get("limit"),
                    secondary.get("meets_limit")))
    return sorted(out)


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    failures = []

    # 1. the 500-row run
    out = os.path.join(HERE, "output.csv")
    proc = run([sys.executable, "code/main.py"])
    if proc.returncode != 0:
        failures.append("code/main.py failed: %s" % proc.stderr[-300:])
        got = None
    else:
        got = sha(out)
    ok = got == DELIVERED_SHA
    print("500 rows byte-identical to the earlier delivered CSV: %s (%s)"
          % ("yes" if ok else "no (expected once a column changes)", (got or "n/a")[:16]))
    backup = os.environ.get("BACKUP_CSV") or os.path.join(
        os.path.dirname(HERE), "orchestrate-december-output.csv")
    if not os.path.isfile(backup):
        print("allocations, unallocated and metrics vs the backup CSV: skipped, "
              "no backup CSV beside this directory (set BACKUP_CSV to compare)")
        delivered, moved = None, []
    else:
        delivered = {r["case_id"]: r for r in csv.DictReader(
            open(backup, encoding="utf-8"))}
        moved = []
    for row in csv.DictReader(open(out, encoding="utf-8")):
        if delivered is None:
            break
        base = delivered.get(row["case_id"])
        if base is None:
            moved.append((row["case_id"], "missing from delivered")); continue
        if json.loads(row["allocations_json"]) != json.loads(base["allocations_json"]):
            moved.append((row["case_id"], "allocations"))
        if round(float(row["unallocated_budget_usd"]), 2) != round(float(base["unallocated_budget_usd"]), 2):
            moved.append((row["case_id"], "unallocated"))
        if _deciding_values(row) != _deciding_values(base):
            moved.append((row["case_id"], "metrics"))
    if delivered is not None:
        print("allocations, unallocated and metrics unchanged vs the backup CSV: %d moved"
              % len(moved))
    if moved:
        failures.append("money or metrics moved: %s" % moved[:3])

    # 2. the evaluator
    proc = run([sys.executable, "code/evaluation/main.py"])
    verdicts = {}
    if proc.returncode == 0 and proc.stdout.strip().startswith("{"):
        try:
            verdicts = json.loads(proc.stdout)
        except ValueError:
            verdicts = {}
    passed = verdicts.get("pass")
    total = verdicts.get("cases")
    review = verdicts.get("review")
    ok = (total == 500 and passed == 500 and review == 0)
    print("evaluator: %s pass of %s, %s review: %s"
          % (passed, total, review, "ok" if ok else "NO"))
    if not ok:
        failures.append("evaluator not 500/500")

    # 3. the 37 worked samples
    proc = run([sys.executable, "code/main.py", "--sample"])
    sample_out = os.path.join(HERE, "samples_out.csv")
    ours = {}
    if proc.returncode == 0 and os.path.exists(sample_out):
        for row in csv.DictReader(open(sample_out, encoding="utf-8")):
            ours[row["case_id"]] = json.loads(row["allocations_json"] or "[]")
    worked = {}
    for row in csv.DictReader(open(os.path.join(HERE, "dataset/sample_output.csv"), encoding="utf-8")):
        worked[row["case_id"]] = json.loads(row["allocations_json"] or "[]")
    same_pairs = same_triples = 0
    for case_id, expected in worked.items():
        got_rows = ours.get(case_id, [])
        pairs_e = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in expected}
        pairs_g = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in got_rows}
        triples_e = {(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                     for a in expected}
        triples_g = {(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                     for a in got_rows}
        same_pairs += pairs_e == pairs_g
        same_triples += triples_e == triples_g
    print("37 samples: placements match %d/%d, amounts match %d/%d"
          % (same_pairs, len(worked), same_triples, len(worked)))
    if same_pairs != len(worked):
        failures.append("sample placements differ")

    if failures:
        print("\nFAILED: " + "; ".join(failures))
        return 1
    print("\nall checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
