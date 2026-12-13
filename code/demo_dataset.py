"""A tiny synthetic dataset: the demo and the tests both build from this.

The supplied dataset is not part of this repository: no client rows, no ad
catalog, no reports. Everything here is written by hand for these tests, with
numbers chosen to make one rule visible at a time. Nothing in this file is
copied from the supplied data. `demo/run_demo.py` builds it into a temporary
directory, so the demo runs with no dataset and no API key.

The fixture is deliberately small:

    ad_901 in scope_p1   $40 spend, 10 settled outcomes, $60 cap at the cutoff,
                        a signed contribution of $12 per qualifying order
    ad_902 in scope_p2   $50 spend, 5 settled outcomes, a $8 contribution term,
                        which projects a negative net value
    ad_903 in scope_p2   $40 spend, 10 settled outcomes, a $12 contribution term,
                        so the rules fund it too and the $100 block is fully used
    ad_905 in scope_p1   $50 spend, 5 settled outcomes, a $12 term: fundable, but a
                        much worse booking than ad_901 in the same placement
    ad_901 in scope_p3   cheap, but the placement is not eligible, so it is not
                        a candidate at all
    ad_901 in scope_p1   a second limit row that only becomes effective after
                        the cutoff, and so must be ignored
"""

import json
import os
import sqlite3

AS_OF = "2026-03-20"

CASE = {
    "case_id": "case_pub_01",
    "campaign_id": "campaign_pub",
    "question": (
        "A $100 block is available for the sample market. This request is to maximize "
        "the contribution from fulfilled sample units. The signed contribution terms "
        "published and effective on 2026-03-10 are $12 per qualifying unit for ad_901 "
        "and $8 for ad_902. Book only where the projected net value is positive."
    ),
    "as_of": AS_OF,
    "decision_deadline": "2026-03-25",
    "budget_usd": "100",
    "objective": "net_value",
    "success_event": "fulfilled_sample_unit",
    "outcome_value_usd": "",
    "incentive_cost_usd": "",
    "secondary_metric": "sample_rejection_rate",
    "secondary_operator": "<=",
    "secondary_limit_pct": "10",
}

FIELDS = ["case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
          "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
          "secondary_metric", "secondary_operator", "secondary_limit_pct"]

ADS = [
    {"ad_id": "ad_901", "campaign_id": "campaign_pub", "ad_copy": "Sample copy one",
     "cta": "Shop", "media_path": "", "ad_source": "campaign", "brand": "Sample Brand"},
    {"ad_id": "ad_902", "campaign_id": "campaign_pub", "ad_copy": "Sample copy two",
     "cta": "Shop", "media_path": "", "ad_source": "campaign", "brand": "Sample Brand"},
    {"ad_id": "ad_903", "campaign_id": "campaign_pub", "ad_copy": "Sample copy three",
     "cta": "Shop", "media_path": "", "ad_source": "campaign", "brand": "Sample Brand"},
    {"ad_id": "ad_905", "campaign_id": "campaign_pub", "ad_copy": "Sample copy five",
     "cta": "Shop", "media_path": "", "ad_source": "campaign", "brand": "Sample Brand"},
]

SCOPES = [
    {"scope_id": "scope_p1", "case_id": "case_pub_01", "country": "US", "region": "North",
     "audience": "sample_audience", "platform": "web", "channel": "display", "device": None,
     "os": None, "language": None, "age_band": None, "eligible": 1, "max_spend_usd": 100.0},
    {"scope_id": "scope_p2", "case_id": "case_pub_01", "country": "US", "region": "South",
     "audience": "sample_audience", "platform": "web", "channel": "display", "device": None,
     "os": None, "language": None, "age_band": None, "eligible": 1, "max_spend_usd": 100.0},
    {"scope_id": "scope_p3", "case_id": "case_pub_01", "country": "US", "region": "West",
     "audience": "other_audience", "platform": "web", "channel": "display", "device": None,
     "os": None, "language": None, "age_band": None, "eligible": 0, "max_spend_usd": 100.0},
]

DELIVERIES = [
    {"delivery_id": "del_p1", "scope_id": "scope_p1", "delivery_date": "2026-03-15",
     "impressions": 1000, "clicks": 20, "interactions": 25, "video_starts": None,
     "spend_usd": 40.0, "ad_id": "ad_901"},
    {"delivery_id": "del_p2", "scope_id": "scope_p2", "delivery_date": "2026-03-15",
     "impressions": 900, "clicks": 10, "interactions": 12, "video_starts": None,
     "spend_usd": 50.0, "ad_id": "ad_902"},
    {"delivery_id": "del_p5", "scope_id": "scope_p1", "delivery_date": "2026-03-15",
     "impressions": 700, "clicks": 9, "interactions": 10, "video_starts": None,
     "spend_usd": 50.0, "ad_id": "ad_905"},
    {"delivery_id": "del_p4", "scope_id": "scope_p2", "delivery_date": "2026-03-15",
     "impressions": 800, "clicks": 18, "interactions": 20, "video_starts": None,
     "spend_usd": 40.0, "ad_id": "ad_903"},
    {"delivery_id": "del_p3", "scope_id": "scope_p3", "delivery_date": "2026-03-14",
     "impressions": 100, "clicks": 5, "interactions": 6, "video_starts": None,
     "spend_usd": 10.0, "ad_id": "ad_901"},
]

OUTCOMES = [
    {"report_id": "outcome-report_p1", "delivery_id": "del_p1",
     "event": "fulfilled_sample_unit", "stage": "outcome", "count": 10,
     "reported_on": "2026-03-16", "settles_on": None, "measurement_definition": "synthetic"},
    {"report_id": "outcome-report_p2", "delivery_id": "del_p2",
     "event": "fulfilled_sample_unit", "stage": "outcome", "count": 5,
     "reported_on": "2026-03-16", "settles_on": None, "measurement_definition": "synthetic"},
    {"report_id": "outcome-report_p5", "delivery_id": "del_p5",
     "event": "fulfilled_sample_unit", "stage": "outcome", "count": 5,
     "reported_on": "2026-03-16", "settles_on": None, "measurement_definition": "synthetic"},
    {"report_id": "outcome-report_p4", "delivery_id": "del_p4",
     "event": "fulfilled_sample_unit", "stage": "outcome", "count": 10,
     "reported_on": "2026-03-16", "settles_on": None, "measurement_definition": "synthetic"},
    {"report_id": "outcome-report_p3", "delivery_id": "del_p3",
     "event": "fulfilled_sample_unit", "stage": "outcome", "count": 9,
     "reported_on": "2026-03-16", "settles_on": None, "measurement_definition": "synthetic"},
]

SECONDARY = [
    {"report_id": "secondary-report_p1", "delivery_id": "del_p1",
     "metric": "sample_rejection_rate", "numerator": 1, "denominator": 20,
     "window_days": 3, "reported_on": "2026-03-16", "settles_on": None},
    {"report_id": "secondary-report_p2", "delivery_id": "del_p2",
     "metric": "sample_rejection_rate", "numerator": 1, "denominator": 20,
     "window_days": 3, "reported_on": "2026-03-16", "settles_on": None},
    {"report_id": "secondary-report_p5", "delivery_id": "del_p5",
     "metric": "sample_rejection_rate", "numerator": 1, "denominator": 20,
     "window_days": 3, "reported_on": "2026-03-16", "settles_on": None},
    {"report_id": "secondary-report_p4", "delivery_id": "del_p4",
     "metric": "sample_rejection_rate", "numerator": 1, "denominator": 20,
     "window_days": 3, "reported_on": "2026-03-16", "settles_on": None},
    {"report_id": "secondary-report_p3", "delivery_id": "del_p3",
     "metric": "sample_rejection_rate", "numerator": 1, "denominator": 20,
     "window_days": 3, "reported_on": "2026-03-16", "settles_on": None},
]

LIMITS = [
    {"limit_id": "ad-limit_p1", "scope_id": "scope_p1", "ad_id": "ad_901",
     "max_spend_usd": 60.0, "remaining_capacity": None, "effective_on": "2026-03-10",
     "reported_on": "2026-03-10",
     "reason": "Signed contribution is $12 per qualifying order for this placement."},
    {"limit_id": "ad-limit_p2", "scope_id": "scope_p2", "ad_id": "ad_902",
     "max_spend_usd": 100.0, "remaining_capacity": None, "effective_on": "2026-03-10",
     "reported_on": "2026-03-10",
     "reason": "Signed contribution is $8 per qualifying order for this placement."},
    {"limit_id": "ad-limit_p5", "scope_id": "scope_p1", "ad_id": "ad_905",
     "max_spend_usd": 60.0, "remaining_capacity": None, "effective_on": "2026-03-10",
     "reported_on": "2026-03-10",
     "reason": "Signed contribution is $12 per qualifying order for this placement."},
    {"limit_id": "ad-limit_p4", "scope_id": "scope_p2", "ad_id": "ad_903",
     "max_spend_usd": 60.0, "remaining_capacity": None, "effective_on": "2026-03-10",
     "reported_on": "2026-03-10",
     "reason": "Signed contribution is $12 per qualifying order for this placement."},
    {"limit_id": "ad-limit_p3", "scope_id": "scope_p1", "ad_id": "ad_901",
     "max_spend_usd": 500.0, "remaining_capacity": None, "effective_on": "2026-04-01",
     "reported_on": "2026-03-18",
     "reason": "Provisional cap of $500 per qualifying order basis, effective next month."},
]

DDL = {
    "ads": """CREATE TABLE ads (
        ad_id TEXT PRIMARY KEY NOT NULL, campaign_id TEXT NOT NULL, ad_copy TEXT, cta TEXT,
        media_path TEXT NOT NULL DEFAULT '',
        ad_source TEXT NOT NULL CHECK (ad_source IN ('campaign','peer')),
        brand TEXT NOT NULL, UNIQUE (campaign_id, ad_id))""",
    "case_scopes": """CREATE TABLE case_scopes (
        scope_id TEXT PRIMARY KEY NOT NULL, case_id TEXT, country TEXT NOT NULL, region TEXT,
        audience TEXT NOT NULL, platform TEXT NOT NULL, channel TEXT NOT NULL, device TEXT,
        os TEXT, language TEXT, age_band TEXT,
        eligible INTEGER CHECK (eligible IN (0,1)),
        max_spend_usd REAL CHECK (max_spend_usd >= 0))""",
    "delivery_report": """CREATE TABLE delivery_report (
        delivery_id TEXT PRIMARY KEY NOT NULL, scope_id TEXT NOT NULL,
        delivery_date TEXT NOT NULL,
        impressions INTEGER NOT NULL CHECK (impressions >= 0),
        clicks INTEGER NOT NULL CHECK (clicks >= 0), interactions INTEGER,
        video_starts INTEGER, spend_usd REAL NOT NULL CHECK (spend_usd >= 0),
        ad_id TEXT NOT NULL)""",
    "outcome_reports": """CREATE TABLE outcome_reports (
        report_id TEXT PRIMARY KEY NOT NULL, delivery_id TEXT NOT NULL, event TEXT NOT NULL,
        stage TEXT NOT NULL CHECK (stage IN ('funnel','outcome')), count INTEGER,
        reported_on TEXT NOT NULL, settles_on TEXT, measurement_definition TEXT,
        UNIQUE (delivery_id,event,reported_on))""",
    "secondary_reports": """CREATE TABLE secondary_reports (
        report_id TEXT PRIMARY KEY NOT NULL, delivery_id TEXT NOT NULL, metric TEXT NOT NULL,
        numerator INTEGER, denominator INTEGER, window_days INTEGER NOT NULL,
        reported_on TEXT NOT NULL, settles_on TEXT, UNIQUE (delivery_id,metric,reported_on))""",
    "ad_limits": """CREATE TABLE ad_limits (
        limit_id TEXT PRIMARY KEY NOT NULL, scope_id TEXT NOT NULL, ad_id TEXT NOT NULL,
        max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT NOT NULL,
        reported_on TEXT NOT NULL, reason TEXT NOT NULL)""",
    "ab_tests": """CREATE TABLE ab_tests (
        comparison_id TEXT NOT NULL, arm_id TEXT NOT NULL, delivery_id TEXT NOT NULL,
        assignment_method TEXT NOT NULL, changed_element TEXT NOT NULL,
        held_fixed TEXT NOT NULL, reported_on TEXT NOT NULL,
        PRIMARY KEY (comparison_id,arm_id,delivery_id))""",
    "video_segment_metrics": """CREATE TABLE video_segment_metrics (
        segment_report_id TEXT PRIMARY KEY NOT NULL, delivery_id TEXT NOT NULL,
        segment_start_ms INTEGER NOT NULL CHECK (segment_start_ms >= 0),
        segment_end_ms INTEGER NOT NULL CHECK (segment_end_ms > segment_start_ms),
        playbacks_at_start INTEGER NOT NULL CHECK (playbacks_at_start >= 0),
        playbacks_at_end INTEGER NOT NULL, cta_clicks INTEGER, reported_on TEXT NOT NULL)""",
}

ROWS = {"ads": ADS, "case_scopes": SCOPES, "delivery_report": DELIVERIES,
        "outcome_reports": OUTCOMES, "secondary_reports": SECONDARY,
        "ad_limits": LIMITS, "ab_tests": [], "video_segment_metrics": []}


def build(dataset_dir, rows=None):
    """Write the synthetic dataset into ``dataset_dir`` and return the path.

    ``rows`` replaces any table's rows by name, so a test can state one variation
    of the same dataset without a second copy of the builder.
    """
    rows = dict(ROWS if rows is None else rows)
    os.makedirs(dataset_dir, exist_ok=True)
    header = ",".join(FIELDS)
    line = ",".join('"%s"' % str(CASE[f]).replace('"', "'") for f in FIELDS)
    for name in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        with open(os.path.join(dataset_dir, name), "w", encoding="utf-8") as fh:
            fh.write(header + "\n" + line + "\n")
    with open(os.path.join(dataset_dir, "sample_output.csv"), "w", encoding="utf-8") as fh:
        fh.write("case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,"
                 "creative_recommendations_json,comparisons_json,evidence_refs_json,rationale\n")
    for table, ddl in DDL.items():
        path = os.path.join(dataset_dir, table + ".sqlite")
        if os.path.exists(path):
            os.remove(path)
        conn = sqlite3.connect(path)
        try:
            conn.execute(ddl)
            table_rows = rows.get(table) or []
            if table_rows:
                cols = list(table_rows[0])
                conn.executemany(
                    "insert into %s (%s) values (%s)" % (
                        table, ", ".join(cols), ", ".join("?" for _ in cols)),
                    [[row[c] for c in cols] for row in table_rows])
            conn.commit()
        finally:
            conn.close()
    return dataset_dir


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
