#!/usr/bin/env python3
"""Check that a row's rationale agrees with that row, without trusting the writer.

The rationale is prose, so this reads it the way a reviewer would: the ad ids it
names, the dollars it quotes, and the claim it makes about the protected metric.
Then it holds each of those against the row's own allocations, unallocated
amount, budget and decision metrics. It imports nothing from the allocator or the
rationale writer, so a shared mistake in those cannot hide here.

    python3 code/evaluation/rationale_check.py output.csv
"""

import csv
import json
import os
import re
import sys

AD_RE = re.compile(r"\b(ad_[0-9]+)\b")
MONEY_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)")
NUMBER_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
CLEARS_RE = re.compile(r"clears the (?:client's )?protected limit|meets the protected limit", re.I)
NOTHING_RE = re.compile(r"\bcommit nothing\b|\bnothing is fundable\b|\bno eligible placement\b", re.I)


def check_row(row):
    problems = []
    allocations = json.loads(row.get("allocations_json") or "[]")
    metrics = json.loads(row.get("decision_metrics_json") or "[]")
    rationale = row.get("rationale") or ""
    funded = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    funded_ads = {a["ad_variant_id"] for a in allocations}
    amounts = {round(float(a["allocation_usd"]), 2) for a in allocations}
    try:
        unallocated = round(float(row.get("unallocated_budget_usd") or 0), 2)
    except (TypeError, ValueError):
        unallocated = None
        problems.append("unallocated_budget_usd is not a number")

    allowed_money = set(amounts)
    if unallocated is not None:
        allowed_money.add(unallocated)
        allowed_money.add(round(sum(amounts) + unallocated, 2))
    for entry in metrics:
        primary = (entry.get("primary") or {}).get("value")
        secondary = (entry.get("secondary") or {}).get("value")
        spend = entry.get("spend_usd")
        outcomes = entry.get("qualifying_outcomes")
        for value in (primary, secondary, spend):
            if isinstance(value, (int, float)):
                allowed_money.add(round(abs(float(value)), 2))
        # ratios the rationale legitimately quotes: value per dollar of spend,
        # and cost per qualifying outcome
        if isinstance(primary, (int, float)) and isinstance(spend, (int, float)) and spend:
            allowed_money.add(round(abs(float(primary) / float(spend)), 2))
        if isinstance(spend, (int, float)) and isinstance(outcomes, (int, float)) and outcomes:
            allowed_money.add(round(float(spend) / float(outcomes), 2))

    named = set(AD_RE.findall(rationale))
    for ad in named:
        if allocations and ad not in funded_ads:
            problems.append("names %s, which this row does not fund" % ad)
    for amount in MONEY_RE.findall(rationale):
        value = round(float(amount), 2)
        near = {value, round(value - 0.01, 2), round(value + 0.01, 2)}
        if allowed_money and not (near & allowed_money):
            problems.append("quotes $%.2f, which is not an amount in this row" % value)

    if not allocations:
        if CLEARS_RE.search(rationale):
            problems.append("claims a funded ad clears the protected limit, but nothing is funded")
        if not NOTHING_RE.search(rationale):
            problems.append("funds nothing but does not say so")
    else:
        if not named:
            problems.append("funds %d placement(s) but names no ad" % len(allocations))
        else:
            missing = sorted(funded_ads - named)
            if missing:
                problems.append("funds %s but the rationale names only %s"
                                % (", ".join(sorted(funded_ads)), ", ".join(sorted(named))))
        if not amounts:
            problems.append("funds placements but quotes no amount")
        # The deciding numbers have to be there too: the metric that decided the
        # row, and the protected limit the ad had to clear.
        by_key = {(m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id")): m
                  for m in metrics}
        for allocation in allocations:
            key = (allocation["ad_variant_id"], (allocation.get("scope") or {}).get("scope_id"))
            entry = by_key.get(key)
            if not entry:
                continue
            primary = (entry.get("primary") or {}).get("value")
            secondary = entry.get("secondary") or {}
            # Numbers as written, with or without a dollar sign and with a
            # percent sign allowed, since a limit is usually stated as a rate.
            stated = {round(float(n), 2) for n in NUMBER_RE.findall(rationale)}

            def says(value):
                if not isinstance(value, (int, float)):
                    return True
                v = round(abs(float(value)), 2)
                return bool({v, round(v - 0.01, 2), round(v + 0.01, 2)} & stated)

            if not (says(primary) or says(secondary.get("value"))):
                problems.append("funds %s/%s but quotes none of its deciding numbers"
                                % key)
            if not says(secondary.get("limit")):
                problems.append("funds %s/%s but does not quote the protected limit it had to clear"
                                % (key[0], key[1]))
    return problems


def main(argv):
    path = argv[1] if len(argv) > 1 else os.path.join("output.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    flagged = []
    texts = {}
    for row in rows:
        texts.setdefault(row.get("rationale") or "", 0)
        texts[row.get("rationale") or ""] += 1
        problems = check_row(row)
        if problems:
            flagged.append((row.get("case_id"), problems))
    repeated = max(texts.values()) if texts else 0
    print(json.dumps({
        "rows": len(rows),
        "flagged": len(flagged),
        "distinct_rationales": len(texts),
        "most_repeated_rationale_rows": repeated,
        "examples": [{"case_id": c, "problems": p[:3]} for c, p in flagged[:8]],
    }, indent=2))
    return 0 if not flagged else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
