"""Metric reconstruction at the decision cutoff.

Two metrics decide every plan:

* the **primary** metric named by the request's ``objective``
  (cost per qualifying outcome, net value, or confirmed-outcome count), and
* the **secondary** metric the client protects, with its operator and limit.

Both are rebuilt from the delivery-level report rows that were visible on or
before ``as_of``.  A report row whose ``settles_on`` date is still in the
future means the number has not landed yet: that is ``pending``, and it is
written as ``null`` rather than as a zero.
"""

CONFIRMED = "confirmed"
PENDING = "pending"
UNAVAILABLE = "unavailable"
PARTIAL_WINDOW = "partial_window"
PROJECTED = "projected"

# Tokens that mean the same thing in different metric names, e.g. the request
# says "guide_delivery_failure_rate" where the report says
# "failed_guide_delivery_rate".
_SYNONYMS = {
    "failed": "failure",
    "rejected": "rejection",
    "verified": "verification",
    "cancelled": "cancellation",
    "canceled": "cancellation",
    "successful": "success",
}
_STOPWORDS = {"rate", "pct", "percent", "share", "ratio"}


def _tokens(name):
    words = name.lower().replace("-", "_").split("_")
    return {_SYNONYMS.get(w, w) for w in words if w and w not in _STOPWORDS}


def match_metric_name(requested, available):
    """Pick the report metric name that matches the request's wording.

    Exact matches win.  Otherwise score token overlap so a renamed metric
    ("failed_guide_delivery_rate" for "guide_delivery_failure_rate") still
    resolves.  Returns ``None`` when nothing is close enough.
    """
    if not available:
        return None
    if requested in available:
        return requested
    want = _tokens(requested)
    best, best_score = None, 0.0
    for name in available:
        have = _tokens(name)
        union = want | have
        score = len(want & have) / len(union) if union else 0.0
        if score > best_score:
            best, best_score = name, score
    return best if best_score >= 0.6 else None


def latest_report(rows, as_of):
    """Most recent report visible at the cutoff, or ``None``."""
    visible = [r for r in rows if r["reported_on"] <= as_of]
    if not visible:
        return None
    visible.sort(key=lambda r: (r["reported_on"], r["report_id"]))
    return visible[-1]


def outcome_metric(dataset, delivery_id, event, as_of):
    """Qualifying-outcome count for one delivery at the cutoff.

    Returns a dict with ``value``, ``status``, ``report_id`` and ``settles_on``.
    ``value`` is an ``int`` when settled and ``None`` when it is not.
    """
    rows = [r for r in dataset.outcomes_by_delivery.get(delivery_id, []) if r["event"] == event]
    report = latest_report(rows, as_of)
    if report is None:
        return {"value": None, "status": UNAVAILABLE, "report_id": None, "settles_on": None}
    if report["count"] is None:
        settles = report["settles_on"]
        status = PENDING if (settles and settles > as_of) else UNAVAILABLE
        return {"value": None, "status": status, "report_id": report["report_id"], "settles_on": settles}
    return {
        "value": int(report["count"]),
        "status": CONFIRMED,
        "report_id": report["report_id"],
        "settles_on": None,
    }


def secondary_metric(dataset, delivery_id, metric_name, as_of):
    """Protected-metric value for one delivery, as a percentage.

    ``metric_name`` is the request's wording; it is matched against the names
    actually present on that delivery's reports.
    """
    rows = dataset.secondary_by_delivery.get(delivery_id, [])
    names = {r["metric"] for r in rows}
    resolved = match_metric_name(metric_name, names)
    if resolved is None:
        return {"name": metric_name, "value": None, "status": UNAVAILABLE, "report_id": None,
                "numerator": None, "denominator": None, "settles_on": None, "resolved_name": None}

    rows = [r for r in rows if r["metric"] == resolved]
    report = latest_report(rows, as_of)
    if report is None:
        return {"name": metric_name, "value": None, "status": UNAVAILABLE, "report_id": None,
                "numerator": None, "denominator": None, "settles_on": None, "resolved_name": resolved}

    numerator, denominator = report["numerator"], report["denominator"]
    if numerator is None:
        settles = report["settles_on"]
        status = PENDING if (settles and settles > as_of) else UNAVAILABLE
        return {"name": metric_name, "value": None, "status": status, "report_id": report["report_id"],
                "numerator": None, "denominator": denominator, "settles_on": settles,
                "resolved_name": resolved}
    if not denominator:
        return {"name": metric_name, "value": None, "status": UNAVAILABLE, "report_id": report["report_id"],
                "numerator": numerator, "denominator": 0, "settles_on": None, "resolved_name": resolved}
    return {
        "name": metric_name,
        "value": round(100.0 * numerator / denominator, 2),
        "status": CONFIRMED,
        "report_id": report["report_id"],
        "numerator": numerator,
        "denominator": denominator,
        "settles_on": None,
        "resolved_name": resolved,
    }


def meets_limit(value, operator, limit):
    """``True`` / ``False`` against the client's limit, or ``None`` if unknown.

    ``None`` means the evidence cannot establish either outcome, which is what
    the output contract asks for on a pending metric.
    """
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return None


def primary_value(objective, spend, outcomes, outcome_value, incentive_cost):
    """Primary metric value for the objective, with its unit.

    * ``cost_per_outcome``   spend over qualifying outcomes, in USD
    * ``net_value``          signed contribution: outcomes x unit value, less
                             spend and any incentive cost, in USD
    * ``max_confirmed_outcomes``  the qualifying-outcome count itself
    """
    if outcomes is None:
        return None, "USD" if objective == "cost_per_outcome" else ("count" if objective == "max_confirmed_outcomes" else "USD")
    if objective == "max_confirmed_outcomes":
        return float(outcomes), "count"
    if objective == "net_value":
        unit = (outcome_value or 0.0) - (incentive_cost or 0.0)
        return round(outcomes * unit - spend, 2), "USD"
    if not outcomes:
        # A settled zero leaves cost per outcome undefined; the plan reports it
        # as unavailable rather than inventing a cost.
        return None, "USD"
    return round(spend / outcomes, 2), "USD"
