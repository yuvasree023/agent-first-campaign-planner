"""Candidate scoring and the greedy budget rollout.

A *candidate* is one (ad variant, placement) pair with delivery before the
cutoff.  When the same pair ran more than once, its deliveries are pooled:
spend and qualifying outcomes are summed, and the protected metric is rebuilt
from the pooled numerator and denominator.  Pooling is what lets a plan talk
about "this ad in this placement" instead of about individual delivery rows.

Only candidates whose qualifying outcome has settled and whose protected metric
is inside the client's limit can be funded.

Ranking follows the client's objective:

* ``cost_per_outcome``        cheapest cost per qualifying outcome first
* ``net_value``               most contribution per dollar of observed spend first
* ``max_confirmed_outcomes``  most settled qualifying outcomes first

The rollout is a single greedy pass in that order.  Each candidate takes the
smallest of: money left in the budget, room left under its placement cap, and
room left under its ad-specific limit.  Whatever the pass cannot place stays
unallocated, because the agent never books spend the evidence does not support.
"""

import re

from . import metrics
from . import terms

# Some requests quote the signed contribution inside the question instead of
# the request row, e.g. "$22 per qualifying unit for ad_09 and $25 for ad_11".
_UNIT_VALUE_RE = re.compile(
    r"\$\s?(\d+(?:\.\d+)?)\s*(?:per\s+[a-z][a-z ]{0,24}?\s+)?(?:for|:)\s*(ad_\d+)", re.I)
# A reservation priced as one whole block: at most one is booked, and only if
# the projected contribution is positive.
_SINGLE_BLOCK_RE = re.compile(r"full-budget alternatives|one more \$", re.I)


class Candidate:
    """One ad variant in one placement, with its pooled cutoff evidence."""

    __slots__ = ("ad_id", "scope_id", "scope", "deliveries", "spend", "outcomes",
                 "outcome_report_ids", "primary_value", "primary_status", "primary_unit",
                 "secondary", "ad_limit", "rank_value", "unit_value", "term",
                 "projected_outcomes", "historical_net", "primary_basis")

    def __init__(self, ad_id, scope_id, scope, deliveries, spend, outcomes,
                 outcome_report_ids, primary_value, primary_status, primary_unit,
                 secondary, ad_limit, unit_value=None):
        self.ad_id = ad_id
        self.scope_id = scope_id
        self.scope = scope
        self.deliveries = deliveries
        self.spend = spend
        self.outcomes = outcomes
        self.outcome_report_ids = outcome_report_ids
        self.primary_value = primary_value
        self.primary_status = primary_status
        self.primary_unit = primary_unit
        self.secondary = secondary
        self.ad_limit = ad_limit
        self.unit_value = unit_value
        self.rank_value = None
        self.term = None                 # the verified contribution term, when one applies
        self.projected_outcomes = None    # whole outcomes the reservation price projects
        self.historical_net = None        # net value on the observed spend, not the price
        self.primary_basis = None         # "observed" or "projected at the reservation price"

    @property
    def fundable(self):
        """Settled primary result and a protected metric that is not failing."""
        if self.primary_status != metrics.CONFIRMED or self.primary_value is None:
            return False
        secondary_status = self.secondary.get("status")
        if self.secondary.get("limit") is not None:
            if self.secondary.get("meets_limit") is not True:
                return False
            if secondary_status != metrics.CONFIRMED:
                return False
        if self.ad_limit is not None and self.ad_limit["cap"] <= 0:
            return False
        return True


def parse_unit_values(question):
    """Signed contribution per qualifying unit, when the request states it."""
    values = {}
    for amount, ad_id in _UNIT_VALUE_RE.findall(question or ""):
        try:
            values.setdefault(ad_id, float(amount))
        except ValueError:
            continue
    return values


def is_single_block(case):
    """True when the request prices one whole block instead of a split."""
    return bool(_SINGLE_BLOCK_RE.search(case.get("question") or ""))


def build_candidates(dataset, case, as_of):
    """Every (ad, placement) with delivery on or before the cutoff, pooled."""
    scopes = dataset.eligible_scopes(case["case_id"])
    secondary_name = (case.get("secondary_metric") or "").strip()
    operator = (case.get("secondary_operator") or "").strip()
    limit = _to_float(case.get("secondary_limit_pct"))
    outcome_value = _to_float(case.get("outcome_value_usd"))
    incentive_cost = _to_float(case.get("incentive_cost_usd"))
    quoted_values = parse_unit_values(case.get("question")) if outcome_value is None else {}
    objective = case["objective"]

    grouped = {}
    for delivery in dataset.deliveries(scopes, as_of):
        grouped.setdefault((delivery["ad_id"], delivery["scope_id"]), []).append(delivery)

    out = []
    for (ad_id, scope_id), group in sorted(grouped.items()):
        group.sort(key=lambda d: d["delivery_id"])
        spend = round(sum(float(d["spend_usd"]) for d in group), 2)
        outcomes, status, report_ids = _pool_outcomes(
            dataset, group, case["success_event"], as_of)
        secondary = _pool_secondary(dataset, group, secondary_name, as_of) if secondary_name else {
            "name": None, "value": None, "status": metrics.UNAVAILABLE, "report_ids": [],
            "numerator": None, "denominator": None, "settles_on": None}
        secondary["operator"] = operator or None
        secondary["limit"] = limit
        secondary["meets_limit"] = metrics.meets_limit(secondary["value"], operator, limit) \
            if secondary_name else None

        unit_value = outcome_value if outcome_value is not None else quoted_values.get(ad_id)
        value, unit = metrics.primary_value(objective, spend, outcomes, unit_value, incentive_cost)
        if status == metrics.CONFIRMED and value is None:
            # The result settled but the objective has no usable value from it,
            # e.g. a zero count behind a cost per outcome.
            status = metrics.UNAVAILABLE

        cand = Candidate(
            ad_id=ad_id,
            scope_id=scope_id,
            scope=dataset.scope_by_id[scope_id],
            deliveries=group,
            spend=spend,
            outcomes=outcomes,
            outcome_report_ids=report_ids,
            primary_value=value,
            primary_status=status,
            primary_unit=unit,
            secondary=secondary,
            ad_limit=dataset.ad_limit_cap(ad_id, scope_id, as_of),
            unit_value=unit_value,
        )
        # A signed contribution term is the number the decision actually uses, so
        # the metric has to use it too. The projected figure is what the
        # reservation price implies; the historical figure is what the observed
        # spend already produced. They are different numbers and both are kept.
        term = terms.terms_for_candidate(cand)
        if objective == "net_value" and term is not None:
            contribution = float(term["contribution_per_order"])
            price = _to_float(case.get("budget_usd")) or 0.0
            net, projected = terms.net_for(cand, contribution, price, incentive_cost)
            cand.term = term
            cand.projected_outcomes = projected
            cand.primary_value = net
            cand.primary_unit = "USD"
            cand.primary_basis = "projected at the reservation price"
            if outcomes is not None:
                cand.historical_net = round(
                    float(outcomes) * (contribution - (incentive_cost or 0.0)) - spend, 2)
            if status == metrics.CONFIRMED and net is None:
                status = metrics.UNAVAILABLE
                cand.primary_status = status
        elif objective == "net_value" and value is not None:
            cand.primary_basis = "observed spend and outcomes"
        out.append(cand)
    _rank(out, objective)
    return out


def _pool_outcomes(dataset, deliveries, event, as_of):
    """Sum the settled qualifying outcomes across a candidate's deliveries."""
    settled = []
    report_ids = []
    pending = unavailable = False
    for delivery in deliveries:
        metric = metrics.outcome_metric(dataset, delivery["delivery_id"], event, as_of)
        if metric["report_id"]:
            report_ids.append(metric["report_id"])
        if metric["status"] == metrics.CONFIRMED:
            settled.append(metric["value"])
        elif metric["status"] == metrics.PENDING:
            pending = True
        else:
            unavailable = True
    if settled and pending:
        return sum(settled), metrics.PARTIAL_WINDOW, report_ids
    if settled:
        return sum(settled), metrics.CONFIRMED, report_ids
    if pending:
        return None, metrics.PENDING, report_ids
    return None, metrics.UNAVAILABLE, report_ids


def _pool_secondary(dataset, deliveries, metric_name, as_of):
    """Pool a protected metric across deliveries: numerator over denominator."""
    numerator = denominator = 0
    report_ids = []
    settled = pending = unavailable = False
    settles_on = None
    for delivery in deliveries:
        metric = metrics.secondary_metric(dataset, delivery["delivery_id"], metric_name, as_of)
        if metric["report_id"]:
            report_ids.append(metric["report_id"])
        if metric["status"] == metrics.CONFIRMED:
            settled = True
            numerator += metric["numerator"] or 0
            denominator += metric["denominator"] or 0
        elif metric["status"] == metrics.PENDING:
            pending = True
            settles_on = settles_on or metric["settles_on"]
        else:
            unavailable = True

    pooled = {"name": metric_name, "report_ids": report_ids, "settles_on": settles_on}
    if settled and denominator:
        pooled["value"] = round(100.0 * numerator / denominator, 2)
        pooled["numerator"] = numerator
        pooled["denominator"] = denominator
        pooled["status"] = metrics.PARTIAL_WINDOW if pending else metrics.CONFIRMED
    elif pending:
        pooled.update(value=None, numerator=None, denominator=None, status=metrics.PENDING)
    else:
        pooled.update(value=None, numerator=None, denominator=None, status=metrics.UNAVAILABLE)
    return pooled


def _rank(candidates, objective):
    """Attach the sort key for the client's objective."""
    for cand in candidates:
        if cand.primary_value is None:
            cand.rank_value = None
        elif objective == "net_value":
            cand.rank_value = (cand.primary_value / cand.spend) if cand.spend else None
        else:
            cand.rank_value = cand.primary_value


def ranking(objective, candidates):
    """Fundable candidates in the order the money should be committed."""
    pool = [c for c in candidates if c.fundable]
    if objective == "max_confirmed_outcomes":
        # Bigger settled counts first; then cheaper per outcome.
        pool.sort(key=lambda c: (-(c.outcomes or 0), c.primary_value, c.scope_id, c.ad_id))
    elif objective == "net_value":
        # Most contribution per dollar of observed spend first.
        pool.sort(key=lambda c: (-(c.rank_value if c.rank_value is not None else float("-inf")),
                                 c.scope_id, c.ad_id))
    else:
        # Lowest cost per qualifying outcome first.
        pool.sort(key=lambda c: (c.rank_value if c.rank_value is not None else float("inf"),
                                 c.scope_id, c.ad_id))
    return pool


def allocate(case, candidates):
    """Greedy rollout.  Returns (allocations, unallocated_usd).

    ``allocations`` is a list of dicts ready for ``allocations_json``, in the
    order the money was committed.

    Two rules sit above the rollout:

    * when the request states a reservation price and a signed contribution per
      qualifying order, the money goes to the booking with the best *projected*
      net value, and only if that value is positive (see ``_allocate_reservation``);
    * on a net_value request, a candidate whose own net value is negative is
      never funded, whatever the ranking says.
    """
    budget = _to_float(case.get("budget_usd")) or 0.0
    if terms.is_reservation_case(case):
        reservation = _allocate_reservation(case, candidates, budget)
        if reservation is not None:
            return reservation
    if is_single_block(case):
        return _allocate_single_block(case, candidates, budget)

    remaining = budget
    scope_left = {}
    ad_left = {}
    allocations = []

    ranked = ranking(case["objective"], candidates)
    if case.get("objective") == "net_value":
        # Never move money into a booking whose own net value is negative.
        ranked = [c for c in ranked if (c.primary_value or 0) > 0]

    for cand in ranked:
        scope_cap = cand.scope.get("max_spend_usd")
        if scope_cap is None:
            scope_room = remaining
        else:
            scope_left.setdefault(cand.scope_id, float(scope_cap))
            scope_room = min(remaining, scope_left[cand.scope_id])

        ad_room = remaining
        if cand.ad_limit is not None:
            ad_left.setdefault((cand.scope_id, cand.ad_id), cand.ad_limit["cap"])
            ad_room = min(ad_room, ad_left[(cand.scope_id, cand.ad_id)])

        amount = round(min(scope_room, ad_room, remaining), 2)
        if amount <= 0:
            continue

        allocations.append({
            "ad_variant_id": cand.ad_id,
            "scope": {"scope_id": cand.scope_id},
            "allocation_usd": _clean_number(amount),
        })
        remaining = round(remaining - amount, 2)
        if scope_cap is not None:
            scope_left[cand.scope_id] = round(scope_left[cand.scope_id] - amount, 2)
        if cand.ad_limit is not None:
            ad_left[(cand.scope_id, cand.ad_id)] = round(
                ad_left[(cand.scope_id, cand.ad_id)] - amount, 2)
        if remaining <= 0:
            break

    return allocations, _clean_number(round(budget - sum(a["allocation_usd"] for a in allocations), 2))


def _allocate_reservation(case, candidates, budget):
    """One full-budget booking, chosen on projected net value.

    The request says how to project: reservation price times historical outcomes
    per historical ad dollar, rounded down; contribution per order minus the
    per-order incentive, times those outcomes, minus the price. A booking that
    projects a negative net value is not funded, and the budget stays unallocated.
    Returns None when no candidate carries a signed contribution term, so the
    ordinary rollout still applies.
    """
    incentive = _to_float(case.get("incentive_cost_usd")) or 0.0
    price = budget
    scored = []
    for cand in candidates:
        term = terms.terms_for_candidate(cand)
        if term is None:
            continue
        if not cand.fundable:
            continue
        net, projected = terms.net_for(cand, term["contribution_per_order"], price, incentive)
        scored.append((net, projected, cand, term))
    if not scored:
        return None
    scored.sort(key=lambda row: (-row[0], row[2].scope_id, row[2].ad_id))
    best_net, projected, cand, term = scored[0]
    if best_net <= 0:
        return [], _clean_number(round(budget, 2))
    amount = round(min(budget, float(cand.ad_limit["cap"]) if cand.ad_limit else budget), 2)
    return ([{"ad_variant_id": cand.ad_id, "scope": {"scope_id": cand.scope_id},
              "allocation_usd": _clean_number(amount)}],
            _clean_number(round(budget - amount, 2)))


def _allocate_single_block(case, candidates, budget):
    """Book one whole block, or nothing when no alternative projects a gain.

    The request prices each candidate as a full-budget reservation, so the
    projected outcome count is the historical outcome rate applied to the
    reservation price, rounded down.  When the request states the signed
    contribution per qualifying unit, the projected contribution is that count
    times the unit value, less any incentive, less the price, and a block that
    projects no gain is left unbooked.  When the supplied data carries no unit
    value, the agent falls back to the projected outcome count.
    """
    incentive = _to_float(case.get("incentive_cost_usd")) or 0.0
    pool = ranking(case["objective"], candidates)
    if not pool:
        return [], _clean_number(budget)
    have_values = any(c.unit_value is not None for c in pool)

    best = None
    for cand in pool:
        if not cand.spend or cand.outcomes is None:
            continue
        if (case.get("objective") == "net_value" and not have_values
                and (cand.primary_value or 0) < 0):
            # No unit value and no signed term: the only evidence on offer is a
            # negative net value, so this block is not funded.
            continue
        projected = int(budget * cand.outcomes / cand.spend)
        if have_values:
            if cand.unit_value is None:
                continue
            contribution = round(projected * (cand.unit_value - incentive) - budget, 2)
            if contribution <= 0:
                continue
            score = contribution
        else:
            score = projected
        if best is None or score > best[1]:
            best = (cand, score)

    if best is None:
        return [], _clean_number(budget)

    cand = best[0]
    cap = budget
    if cand.ad_limit is not None:
        cap = min(cap, cand.ad_limit["cap"])
    if cand.scope.get("max_spend_usd") is not None:
        cap = min(cap, float(cand.scope["max_spend_usd"]))
    amount = _clean_number(min(budget, cap))
    if amount <= 0:
        return [], _clean_number(budget)
    return ([{"ad_variant_id": cand.ad_id,
              "scope": {"scope_id": cand.scope_id},
              "allocation_usd": amount}],
            _clean_number(round(budget - amount, 2)))


def _to_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _clean_number(value):
    """Emit 55 rather than 55.0 for whole dollars, keeping cents when present."""
    value = round(float(value), 2)
    return int(value) if abs(value - round(value)) < 1e-9 else value
