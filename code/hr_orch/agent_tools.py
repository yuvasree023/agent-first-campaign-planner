"""Read-only evidence tools the agent can call.

Every tool answers from the dataset with the case's ``as_of`` cutoff applied, so
the model cannot see a report, a limit or a delivery the client could not have
seen on the decision date.  Tools return small JSON objects: the point is to let
the model choose what to inspect and to see the consequence of that choice, not
to hand it the whole database.

The tool set is the only way the model touches the data.  It has no write tool,
no allocation tool and no way to change a limit.
"""

from . import metrics


class EvidenceTools:
    def __init__(self, dataset, case, vision=None):
        self.dataset = dataset
        self.case = case
        self.vision = vision
        self.as_of = case["as_of"]
        self._scopes = dataset.eligible_scopes(case["case_id"])
        self._calls = 0
        self._sources = []          # source ids the model actually looked at

    # ------------------------------------------------------------------ menu
    def menu(self):
        """Tool descriptions handed to the model."""
        return [
            {"name": "brief", "args": {},
             "description": "The campaign brief: goal, qualifying outcome, budget, deadline."},
            {"name": "scopes", "args": {},
             "description": "Eligible placements for this case with their spend caps."},
            {"name": "candidates", "args": {},
             "description": "Every (ad, placement) with a delivery by the cutoff: spend, "
                            "settled qualifying outcomes, cost per outcome, protected metric "
                            "value and limit verdict, ad-limit cap."},
            {"name": "outcomes", "args": {"ad": "ad id", "scope": "scope id"},
             "description": "The outcome report rows behind one candidate, with report dates."},
            {"name": "secondary", "args": {"ad": "ad id", "scope": "scope id"},
             "description": "The protected-metric report rows for one candidate: numerator, "
                            "denominator, window, report date, settlement date."},
            {"name": "limits", "args": {"ad": "ad id", "scope": "scope id"},
             "description": "Ad-specific spend limits for one candidate with effective dates."},
            {"name": "comparisons", "args": {},
             "description": "Completed A/B comparisons on this case's deliveries, with arms."},
            {"name": "segments", "args": {"ad": "ad id"},
             "description": "Video segment playback and CTA counts for one ad."},
            {"name": "creative", "args": {"ad": "ad id"},
             "description": "Copy, call to action and media path for one ad."},
            {"name": "analyze_image", "args": {"ad": "ad id"},
             "description": "Describe the ad's image, or four frames of its video (the opening frame, then 15, 50 and 90 percent). Cached per ad."},
            {"name": "finish", "args": {"focus_ad": "ad id", "element": "creative element",
                                        "proposed_change": "one sentence", "justification":
                                        "two sentences", "risk": "one line or empty"},
             "description": "Stop inspecting and hand back the plan notes."},
        ]

    @property
    def sources(self):
        """Source ids the model inspected, in the order it inspected them."""
        seen, out = set(), []
        for source_id in self._sources:
            if source_id not in seen:
                seen.add(source_id)
                out.append(source_id)
        return out

    @property
    def calls(self):
        return self._calls

    # ---------------------------------------------------------------- dispatch
    def call(self, name, args=None):
        args = args or {}
        self._calls += 1
        handler = getattr(self, "_tool_" + name, None)
        if handler is None:
            return {"error": "unknown tool %r. Available: %s"
                             % (name, ", ".join(t["name"] for t in self.menu()))}
        if not isinstance(args, dict):
            return {"error": "arguments for %s must be an object" % name}
        # Models sometimes add arguments a tool does not take (or send null for
        # an optional one). Keep the ones the tool declares and drop the rest, so
        # a small formatting slip does not look like a failed investigation.
        import inspect
        signature = inspect.signature(handler)
        accepted = set(signature.parameters)
        cleaned = {k: v for k, v in args.items() if k in accepted and v is not None}
        missing = [k for k, param in signature.parameters.items()
                   if param.default is inspect.Parameter.empty and k not in cleaned]
        if missing:
            return {"error": "%s needs %s" % (name, ", ".join(sorted(missing)))}
        try:
            return handler(**cleaned)
        except TypeError as exc:
            return {"error": "bad arguments for %s: %s" % (name, exc)}

    # ------------------------------------------------------------------- tools
    def _tool_brief(self):
        text = self.dataset.brief(self.case["campaign_id"])
        self._sources.append(self.case["case_id"])
        return {"campaign": self.case["campaign_id"], "brief": text[:1800]}

    def _tool_scopes(self):
        out = []
        for scope in self._scopes:
            self._sources.append(scope["scope_id"])
            out.append({
                "scope_id": scope["scope_id"],
                "country": scope["country"],
                "region": scope["region"],
                "audience": scope["audience"],
                "placement": "%s / %s" % (scope["platform"], scope["channel"]),
                "max_spend_usd": scope["max_spend_usd"],
            })
        return {"as_of": self.as_of, "eligible_scopes": out}

    def _tool_candidates(self):
        from . import allocate
        rows = []
        for cand in allocate.build_candidates(self.dataset, self.case, self.as_of):
            for report_id in cand.outcome_report_ids:
                self._sources.append(report_id)
            for report_id in cand.secondary.get("report_ids", []):
                self._sources.append(report_id)
            if cand.ad_limit is not None:
                self._sources.append(cand.ad_limit["limit"]["limit_id"])
            self._sources.append(cand.ad_id)
            rows.append({
                "ad": cand.ad_id,
                "scope": cand.scope_id,
                "spend_usd": cand.spend,
                "qualifying_outcomes": cand.outcomes,
                "primary": {"name": self.case["objective"], "value": cand.primary_value,
                            "status": cand.primary_status},
                "secondary": {"value": cand.secondary.get("value"),
                              "status": cand.secondary.get("status"),
                              "limit": cand.secondary.get("limit"),
                              "operator": cand.secondary.get("operator"),
                              "meets_limit": cand.secondary.get("meets_limit")},
                "ad_limit_usd": cand.ad_limit["cap"] if cand.ad_limit else None,
                "evidence": {"outcome_reports": list(cand.outcome_report_ids),
                             "secondary_reports": list(cand.secondary.get("report_ids", [])),
                             "ad_limit_id": (cand.ad_limit["limit"]["limit_id"]
                                             if cand.ad_limit else None)},
                "fundable": cand.fundable,
            })
        return {"as_of": self.as_of, "candidates": rows}

    def _tool_outcomes(self, ad, scope):
        out = []
        for delivery in self._deliveries(ad, scope):
            for report in self.dataset.outcomes_by_delivery.get(delivery["delivery_id"], []):
                if report["event"] != self.case["success_event"]:
                    continue
                if report["reported_on"] > self.as_of:
                    continue
                self._sources.append(report["report_id"])
                out.append({"report_id": report["report_id"], "count": report["count"],
                            "reported_on": report["reported_on"], "settles_on": report["settles_on"],
                            "measurement_definition": report.get("measurement_definition"),
                            "visible_at_cutoff": True})
        return {"ad": ad, "scope": scope, "success_event": self.case["success_event"],
                "reports": out}

    def _tool_secondary(self, ad, scope):
        name = (self.case.get("secondary_metric") or "").strip()
        out = []
        for delivery in self._deliveries(ad, scope):
            rows = self.dataset.secondary_by_delivery.get(delivery["delivery_id"], [])
            resolved = metrics.match_metric_name(name, {r["metric"] for r in rows})
            for report in rows:
                if resolved is not None and report["metric"] != resolved:
                    continue
                if report["reported_on"] > self.as_of:
                    continue
                self._sources.append(report["report_id"])
                out.append({"report_id": report["report_id"], "metric": report["metric"],
                            "numerator": report["numerator"],
                            "denominator": report["denominator"],
                            "window_days": report["window_days"],
                            "reported_on": report["reported_on"],
                            "settles_on": report["settles_on"]})
        return {"ad": ad, "scope": scope, "requested_metric": name, "reports": out}

    def _tool_limits(self, ad, scope):
        out = []
        for limit in self.dataset.limits_by_scope.get(scope, []):
            if limit["ad_id"] != ad:
                continue
            visible = limit["reported_on"] <= self.as_of and limit["effective_on"] <= self.as_of
            if not visible:
                continue
            self._sources.append(limit["limit_id"])
            out.append({"limit_id": limit["limit_id"], "max_spend_usd": limit["max_spend_usd"],
                        "remaining_capacity": limit["remaining_capacity"],
                        "effective_on": limit["effective_on"],
                        "reported_on": limit["reported_on"],
                        "reason": limit["reason"]})
        cap = self.dataset.ad_limit_cap(ad, scope, self.as_of)
        return {"ad": ad, "scope": scope, "limits": out,
                "cap_in_force": cap["cap"] if cap else None}

    def _tool_comparisons(self):
        out = []
        scope_ids = {s["scope_id"] for s in self._scopes}
        seen = set()
        for delivery in self.dataset.deliveries(self._scopes, self.as_of):
            for row in self.dataset.ab_by_delivery.get(delivery["delivery_id"], []):
                if row["reported_on"] > self.as_of or row["comparison_id"] in seen:
                    continue
                if self.dataset.delivery_by_id[row["delivery_id"]]["scope_id"] not in scope_ids:
                    continue
                seen.add(row["comparison_id"])
                self._sources.append(row["comparison_id"])
                arms = [{"arm_id": r["arm_id"], "delivery_id": r["delivery_id"]}
                        for r in self.dataset.ab_by_comparison[row["comparison_id"]]
                        if r["reported_on"] <= self.as_of]
                out.append({"comparison_id": row["comparison_id"],
                            "reported_on": row["reported_on"],
                            "arms": arms,
                            "changed_element": row["changed_element"][:400],
                            "held_fixed": row["held_fixed"][:300]})
        return {"comparisons": out}

    def _tool_segments(self, ad):
        out = []
        for delivery in self.dataset.deliveries(self._scopes, self.as_of):
            if delivery["ad_id"] != ad:
                continue
            for segment in self.dataset.segments_by_delivery.get(delivery["delivery_id"], []):
                self._sources.append(segment["segment_report_id"])
                out.append({"segment_report_id": segment["segment_report_id"],
                            "start_ms": segment["segment_start_ms"],
                            "end_ms": segment["segment_end_ms"],
                            "playbacks_at_start": segment["playbacks_at_start"],
                            "playbacks_at_end": segment["playbacks_at_end"],
                            "cta_clicks": segment["cta_clicks"]})
        return {"ad": ad, "segments": out}

    def _tool_creative(self, ad):
        record = self.dataset.ad_by_id.get(ad)
        if record is None:
            return {"error": "no such ad %r" % ad}
        self._sources.append(ad)
        return {"ad": ad, "brand": record["brand"], "copy": record["ad_copy"],
                "cta": record["cta"], "media_path": record["media_path"],
                "has_media": bool(record["media_path"])}

    def _tool_analyze_image(self, ad):
        record = self.dataset.ad_by_id.get(ad)
        if record is None:
            return {"error": "no such ad %r" % ad}
        if not record["media_path"]:
            return {"ad": ad, "error": "this ad has no image or video to inspect"}
        if self.vision is None:
            return {"ad": ad, "error": "image analysis is not configured in this run"}
        described = self.vision.describe(record)
        if described is None:
            return {"ad": ad, "error": "image analysis failed or is unavailable"}
        return {"ad": ad, **described}

    # ----------------------------------------------------------------- helpers
    def _deliveries(self, ad, scope):
        return [d for d in self.dataset.deliveries_by_scope.get(scope, [])
                if d["ad_id"] == ad and d["delivery_date"] <= self.as_of]
