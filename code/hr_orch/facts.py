"""Facts the agent may propose, and the check that each one is really in the source.

The agent's narrow job is extraction, not arithmetic: it reads the request and reports
the facts a plan depends on — a signed contribution term, a price for a test, a deadline
for using a result, a measurement caveat — each with the source id it came from and the
exact words it read. Python then verifies every fact against that source before any of
them can change a plan.

A fact is refused, with a reason, when:

* the quoted text does not appear in the named source (a paraphrase is not a quote);
* the value does not appear in the quote (an invented number);
* the source is not a record for this case, or was published after the cutoff;
* a deadline does not parse as a date.

Nothing here computes a plan. It only decides whether a stated fact is supported, so a
verification failure leaves the rules' plan exactly as it was and records why.
"""

import datetime
import re

KINDS = ("contribution", "price", "deadline", "caveat")

NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
DATE_RE = re.compile(r"\b(20[0-9]{2}-[0-9]{2}-[0-9]{2})\b")


def _norm(text):
    return " ".join((text or "").split()).lower()


def source_text(dataset, case, source_id):
    """The text a fact may quote, or None when the source is not available at the cutoff."""
    if source_id == case.get("case_id"):
        return case.get("question") or ""
    if source_id in (case.get("campaign_id"),):
        return dataset.brief(case["campaign_id"]) if hasattr(dataset, "brief") else ""
    for table in ("ad_limits", "ab_tests", "outcome_reports", "secondary_reports"):
        for row in dataset.tables.get(table, []):
            row_id = row.get("limit_id") or row.get("comparison_id") or row.get("report_id")
            if row_id != source_id:
                continue
            published = row.get("reported_on") or row.get("effective_on") or ""
            if published and published > case["as_of"]:
                return None
            parts = [str(row.get(key) or "") for key in
                     ("reason", "measurement_definition", "changed_element", "held_fixed")]
            parts.append(case.get("question") or "")
            return " ".join(p for p in parts if p)
    return None


def verify(fact, dataset, case):
    """(ok, reason). A fact is used only when ok is True."""
    if not isinstance(fact, dict):
        return False, "not an object"
    kind = (fact.get("kind") or "").strip()
    if kind not in KINDS:
        return False, "unknown fact kind %r" % kind
    quote = (fact.get("quote") or "").strip()
    if not quote:
        return False, "no quoted text"
    source_id = (fact.get("source_id") or "").strip()
    if not source_id:
        return False, "no source id"
    text = source_text(dataset, case, source_id)
    if text is None:
        return False, "source %s is not available at the %s cutoff" % (source_id, case["as_of"])
    if _norm(quote) not in _norm(text):
        return False, "the quoted text is not in %s" % source_id
    # Any fact that carries a number has to carry it in the quote: a caveat such as a
    # minimum count is as checkable as a contribution term, and the controls caught this
    # being skipped for caveats.
    if fact.get("value") is not None and kind != "deadline":
        try:
            value = float(fact["value"])
        except (TypeError, ValueError):
            return False, "value is not a number"
        stated = {round(float(n), 2) for n in NUMBER_RE.findall(quote)}
        if not any(abs(value - candidate) < 0.005 for candidate in stated):
            return False, "the value %.2f does not appear in the quote" % value
    if kind == "deadline":
        if not DATE_RE.search(quote):
            return False, "the quote carries no date"
        stated = fact.get("value")
        if stated:
            try:
                datetime.date.fromisoformat(str(stated))
            except ValueError:
                return False, "deadline %r is not a date" % stated
    return True, "verified"


def verify_all(facts, dataset, case):
    """(verified, rejected). Rejected entries keep the reason, for the run's record."""
    verified, rejected = [], []
    for fact in facts or []:
        ok, reason = verify(fact, dataset, case)
        entry = dict(fact) if isinstance(fact, dict) else {"fact": fact}
        if ok:
            verified.append(entry)
        else:
            entry["rejection"] = reason
            rejected.append(entry)
    return verified, rejected


def contribution_terms(verified):
    """The contribution facts that survived, as the terms module wants them."""
    terms = []
    for fact in verified:
        if fact.get("kind") != "contribution":
            continue
        ad_id = fact.get("ad_id")
        value = fact.get("value")
        if ad_id and value is not None:
            terms.append({"ad": ad_id, "contribution_per_order": float(value),
                          "source_id": fact.get("source_id")})
    return terms


def recompute_with_facts(candidates, rule_terms, verified, rejected, price, incentive):
    """Nets for each candidate, with a verified contribution where the rules have none.

    ``rule_terms`` maps an ad id to the term the rules read from its limit rows. A verified
    contribution fact is used only where that map has nothing for the ad, so a fact can add
    economics the rules missed but can never overwrite what they read. A fact that
    disagrees with a rule term is recorded as a conflict and the rule's number stands.

    Rejected facts are never applied: they are listed with the verifier's reason, and the
    rules' result is returned exactly as it was. Nothing here changes which sources count as
    available at the cutoff either; that check already happened in ``verify``.

    Each decision carries the origin of its contribution, so a reader can tell a number that
    came from a limit row from one a verified fact supplied.
    """
    from hr_orch import terms as terms_mod

    applied, conflicts, refused = [], [], []
    for fact in verified:
        if fact.get("kind") != "contribution":
            continue
        ad_id, value = fact.get("ad_id"), fact.get("value")
        if not ad_id or value is None:
            continue
        if ad_id in rule_terms:
            rules_value = float(rule_terms[ad_id]["contribution_per_order"])
            if abs(rules_value - float(value)) > 1e-9:
                conflicts.append({"ad_id": ad_id, "fact_value": float(value),
                                  "rule_value": rules_value,
                                  "source_id": fact.get("source_id"),
                                  "kept": "rule"})
            continue
        applied.append({"ad_id": ad_id, "contribution_per_order": float(value),
                        "source_id": fact.get("source_id"), "origin": "verified fact"})
    for fact in rejected or []:
        refused.append({"ad_id": fact.get("ad_id"), "kind": fact.get("kind"),
                        "reason": fact.get("rejection") or "rejected"})

    by_ad = {entry["ad_id"]: entry for entry in applied}
    decisions = []
    for cand in candidates:
        ad_id = getattr(cand, "ad_id", None)
        if ad_id in rule_terms:
            contribution = float(rule_terms[ad_id]["contribution_per_order"])
            origin = "rule"
            source_id = rule_terms[ad_id].get("source_id")
        elif ad_id in by_ad:
            contribution = by_ad[ad_id]["contribution_per_order"]
            origin = "verified fact"
            source_id = by_ad[ad_id]["source_id"]
        else:
            decisions.append({"ad_id": ad_id, "net": None, "projected": None,
                              "contribution_per_order": None, "origin": "no term",
                              "source_id": None})
            continue
        net, projected = terms_mod.net_for(cand, contribution, price, incentive)
        decisions.append({"ad_id": ad_id, "net": net, "projected": projected,
                          "contribution_per_order": contribution, "origin": origin,
                          "source_id": source_id})
    return {"decisions": decisions, "applied": applied, "conflicts": conflicts,
            "refused": refused}
