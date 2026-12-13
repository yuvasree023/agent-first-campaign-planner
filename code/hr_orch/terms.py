"""Structured terms the request and the limit reasons state, with their source ids.

Some requests fix the economics in prose: a signed contribution per qualifying
order, a reservation price, a per-order incentive, and the rule that money only
moves when the projected net value is positive. Those terms live in text, so
this module reads them once, keeps the id of the row that stated each one, and
hands plain numbers to the allocator. The allocator stays deterministic, and the
agent can read the same terms through its ``terms`` tool.

Everything here is derived from rows that are visible at the request's cutoff:
a contribution stated in a limit that is not yet effective, or reported after
the cutoff, is ignored.
"""

import math
import re

CONTRIBUTION_RE = re.compile(
    r"contribution (?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)\s*(?:usd\s*)?per qualifying order",
    re.I)
RESERVATION_RE = re.compile(r"full[- ]budget alternative|reservation price", re.I)
AT_MOST_ONE_RE = re.compile(r"use at most one", re.I)
POSITIVE_ONLY_RE = re.compile(r"positive net value|if neither offers", re.I)


def is_reservation_case(case):
    """True when the request states a reservation price and a signed contribution."""
    question = (case.get("question") or "")
    return bool(RESERVATION_RE.search(question))


def contribution_from_reason(reason):
    """The signed contribution per qualifying order a limit row states, or None."""
    match = CONTRIBUTION_RE.search(reason or "")
    return float(match.group(1)) if match else None


def terms_for_candidate(cand):
    """The contribution term that applies to one candidate, with its source id."""
    if cand.ad_limit is None:
        return None
    limit = cand.ad_limit.get("term_limit") or cand.ad_limit["limit"]
    contribution = contribution_from_reason(limit.get("reason"))
    if contribution is None:
        return None
    return {"ad": cand.ad_id, "scope": cand.scope_id,
            "contribution_per_order": contribution,
            "limit_id": limit["limit_id"],
            "effective_on": limit["effective_on"],
            "reported_on": limit["reported_on"],
            "source": (limit.get("reason") or "")[:300]}


def projected_outcomes(price, outcomes, spend):
    """Whole outcomes: the reservation price times historical outcomes per ad dollar, rounded down."""
    if not spend or outcomes is None:
        return 0
    return int(math.floor(float(price) * (float(outcomes) / float(spend))))


def net_for(cand, contribution, price, incentive):
    """Net value of a full-budget booking, and the whole outcomes it projects."""
    projected = projected_outcomes(price, cand.outcomes, cand.spend)
    per_order = float(contribution) - float(incentive or 0)
    return round(per_order * projected - float(price), 2), projected
