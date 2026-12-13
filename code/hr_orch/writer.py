"""Writing and checking output.csv against the published contract."""

import csv
import json
import os

HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [c for c in HEADER if c.endswith("_json")]


def write_output(path, plans):
    """Write one row per plan, with compact single-line JSON cells."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(HEADER)
        for plan in plans:
            writer.writerow([
                plan["case_id"],
                _dumps(plan["allocations_json"]),
                plan["unallocated_budget_usd"],
                _dumps(plan["decision_metrics_json"]),
                _dumps(plan["creative_recommendations_json"]),
                _dumps(plan["comparisons_json"]),
                _dumps(plan["evidence_refs_json"]),
                plan["rationale"],
            ])


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def check_output(path, expected_case_ids):
    """Validate the generated file.  Returns (problems, stats)."""
    problems = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)

    if header != HEADER:
        problems.append("header mismatch: %s" % header)
    if len(rows) != len(expected_case_ids):
        problems.append("row count %d, expected %d" % (len(rows), len(expected_case_ids)))

    seen = set()
    for row in rows:
        if len(row) != len(HEADER):
            problems.append("row %s has %d fields" % (row[0] if row else "?", len(row)))
            continue
        case_id = row[0]
        if case_id in seen:
            problems.append("duplicate case_id %s" % case_id)
        seen.add(case_id)
        for column, value in zip(HEADER[1:], row[1:]):
            if column in JSON_COLUMNS:
                if "\n" in value:
                    problems.append("%s %s JSON is not single-line" % (case_id, column))
                try:
                    parsed = json.loads(value)
                except ValueError as exc:
                    problems.append("%s %s is not valid JSON (%s)" % (case_id, column, exc))
                    continue
                if not isinstance(parsed, list):
                    problems.append("%s %s is not an array" % (case_id, column))
            elif not value.strip():
                problems.append("%s %s is empty" % (case_id, column))

    missing = set(expected_case_ids) - seen
    extra = seen - set(expected_case_ids)
    if missing:
        problems.append("missing case ids: %s" % ", ".join(sorted(missing)[:5]))
    if extra:
        problems.append("unexpected case ids: %s" % ", ".join(sorted(extra)[:5]))

    stats = {
        "rows": len(rows),
        "distinct_case_ids": len(seen),
        "allocations": sum(len(json.loads(r[1])) for r in rows),
        "with_allocations": sum(1 for r in rows if json.loads(r[1])),
        "comparisons": sum(len(json.loads(r[5])) for r in rows),
        "creative_recommendations": sum(len(json.loads(r[4])) for r in rows),
    }
    return problems, stats
