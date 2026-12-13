"""Dataset access for the campaign agent.

Every accessor here takes the case's ``as_of`` date and refuses rows the
client could not have seen on that date.  That single rule is what keeps the
plan honest: a report published after the cutoff, or an ad limit that only
became effective later, never reaches the decision.

Tables (dataset/*.sqlite):
    ads                  creative catalog, client + peer ads
    case_scopes          markets / audiences / placements, eligibility, caps
    delivery_report      one row per ad-scope-day of delivery
    outcome_reports      funnel and qualifying-outcome counts by report date
    secondary_reports    the protected metric: numerator / denominator
    ad_limits            ad-specific spend or fulfillment limits
    ab_tests             completed comparisons and their arm deliveries
    video_segment_metrics  playback and CTA counts by timestamp window
"""

import csv
import os
import sqlite3
from collections import defaultdict

from . import terms

TABLES = [
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "ad_limits",
    "ab_tests",
    "video_segment_metrics",
]

# Columns that hold ISO dates.  Comparing them as strings is safe because the
# dataset stores plain ``YYYY-MM-DD``.
DATE_FIELDS = ("reported_on", "settles_on", "effective_on", "delivery_date", "as_of")


class Dataset:
    """Loads the supplied files once and indexes them for per-case lookups."""

    def __init__(self, dataset_dir):
        self.dir = dataset_dir
        self.requests = _read_csv(os.path.join(dataset_dir, "marketing_requests.csv"))
        self.sample_requests = _read_csv(os.path.join(dataset_dir, "sample_marketing_requests.csv"))
        self.sample_output = {
            r["case_id"]: r
            for r in _read_csv(os.path.join(dataset_dir, "sample_output.csv"))
        }
        self.tables = {name: _read_sqlite(os.path.join(dataset_dir, name + ".sqlite"), name)
                       for name in TABLES}
        self._index()
        self._briefs = _load_briefs(os.path.join(dataset_dir, "campaign_briefs"))

    # ------------------------------------------------------------------ load
    def _index(self):
        t = self.tables
        self.scopes_by_case = defaultdict(list)
        self.scope_by_id = {}
        for row in t["case_scopes"]:
            self.scope_by_id[row["scope_id"]] = row
            if row["case_id"]:
                self.scopes_by_case[row["case_id"]].append(row)

        self.deliveries_by_scope = defaultdict(list)
        self.delivery_by_id = {}
        for row in t["delivery_report"]:
            self.deliveries_by_scope[row["scope_id"]].append(row)
            self.delivery_by_id[row["delivery_id"]] = row

        self.outcomes_by_delivery = defaultdict(list)
        for row in t["outcome_reports"]:
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

        self.secondary_by_delivery = defaultdict(list)
        for row in t["secondary_reports"]:
            self.secondary_by_delivery[row["delivery_id"]].append(row)

        self.limits_by_scope = defaultdict(list)
        for row in t["ad_limits"]:
            self.limits_by_scope[row["scope_id"]].append(row)

        self.ab_by_delivery = defaultdict(list)
        self.ab_by_comparison = defaultdict(list)
        for row in t["ab_tests"]:
            self.ab_by_delivery[row["delivery_id"]].append(row)
            self.ab_by_comparison[row["comparison_id"]].append(row)

        self.segments_by_delivery = defaultdict(list)
        for row in t["video_segment_metrics"]:
            self.segments_by_delivery[row["delivery_id"]].append(row)

        self.ad_by_id = {row["ad_id"]: row for row in t["ads"]}
        self.ads_by_campaign = defaultdict(list)
        for row in t["ads"]:
            self.ads_by_campaign[row["campaign_id"]].append(row)

    # ------------------------------------------------------------- accessors
    def case(self, case_id):
        """The scored request row for a case id (full 500-row set)."""
        for row in self.requests:
            if row["case_id"] == case_id:
                return row
        raise KeyError(case_id)

    def brief(self, campaign_id):
        """Campaign brief markdown, or an empty string when absent."""
        return self._briefs.get(campaign_id, "")

    def eligible_scopes(self, case_id):
        """Client scopes the client can still book.

        ``eligible`` is 1 for bookable client scopes, 0 for excluded client
        scopes, and NULL on peer-market scopes that belong to no case.  Testing
        ``eligible == 1`` (rather than ``eligible != 0``) keeps those NULL peer
        scopes out, which is the leak this dataset invites.
        """
        return [s for s in self.scopes_by_case.get(case_id, []) if s["eligible"] == 1]

    def all_scopes(self, case_id):
        return list(self.scopes_by_case.get(case_id, []))

    def deliveries(self, scopes, as_of):
        """Deliveries in these scopes that had run by the cutoff."""
        out = []
        for scope in scopes:
            for row in self.deliveries_by_scope.get(scope["scope_id"], []):
                if row["delivery_date"] <= as_of:
                    out.append(row)
        return out

    def ad_limit_cap(self, ad_id, scope_id, as_of):
        """Spend cap in force for one ad in one scope at the cutoff.

        A limit is visible only when both its report date and its effective
        date are on or before the cutoff.  When several qualify, the latest one
        wins: the dataset marks earlier rows as provisional or superseded.
        """
        rows = [
            r for r in self.limits_by_scope.get(scope_id, [])
            if r["ad_id"] == ad_id
            and r["reported_on"] <= as_of
            and r["effective_on"] <= as_of
        ]
        if not rows:
            return None
        rows.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
        limit = rows[-1]
        cap = limit["max_spend_usd"]
        if cap is None:
            cap = float(limit["remaining_capacity"])
        # A later row can revise the cap without restating the economics. When it
        # does, the signed contribution from the most recent row that states one
        # still governs: cutting a cap does not retract the term behind it.
        term_limit = limit
        if terms.contribution_from_reason(limit.get("reason")) is None:
            for row in reversed(rows[:-1]):
                if terms.contribution_from_reason(row.get("reason")) is not None:
                    term_limit = row
                    break
        return {"cap": float(cap), "limit": limit, "term_limit": term_limit}


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _read_sqlite(path, table):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("select * from " + table)]
    finally:
        conn.close()


def _load_briefs(brief_dir):
    """Map campaign id -> brief text by reading the campaign id line."""
    briefs = {}
    if not os.path.isdir(brief_dir):
        return briefs
    for name in sorted(os.listdir(brief_dir)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(brief_dir, name), encoding="utf-8") as fh:
            text = fh.read()
        for line in text.splitlines():
            marker = line.find("campaign_")
            if marker >= 0 and "`" in line:
                cid = line[marker:].split("`")[0].strip()
                briefs[cid] = text
                break
    return briefs
