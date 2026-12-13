"""The agent loop: the model chooses evidence, code keeps the decisions.

What the model does
    It reads the request, then decides one step at a time which evidence to pull
    through a fixed tool menu (brief, scopes, candidates, outcome reports,
    protected-metric reports, ad limits, comparisons, video segments, creative,
    image analysis).  After each call it sees the result and picks the next step.
    It finishes by naming the creative element to test and writing the
    justification for the plan.

What the model cannot do
    It cannot allocate money, compute a metric or change a limit.  The
    allocation is computed in code before the loop starts and handed to the
    model as fact.  Its written justification is then checked against those
    facts: every number must exist, every ad and placement it names must belong
    to the case, and every pass/fail claim must match the computed verdict.  A
    failed check is sent back once with the errors; a second failure drops the
    model's text and keeps the deterministic template.

Why the split is defensible
    Money decisions are arithmetic over the supplied tables, so they are made in
    code and are reproducible.  Evidence selection is where judgement helps: a
    pending report, a superseded limit or a video whose product demo lands late
    are all reasons to look somewhere specific, and that is what the loop is for.
"""

import json
import re
import time

MAX_STEPS_DEFAULT = 8
MAX_OBSERVATION_CHARS = 2000

SYSTEM_PROMPT = """You are a campaign analyst agent for a marketing agency.

For each client request you must decide which evidence to inspect, look at it, and then
explain the plan. The budget allocation has already been computed in code from the same
evidence, and it is final: you cannot change an allocation, a metric, a limit or a
comparison. Your job is to inspect the evidence that matters, then write the notes.

Reply with ONE JSON object per turn, nothing else.

To inspect evidence:
{"action": "tool", "tool": "<tool name>", "args": {...}, "why": "why this evidence matters"}

To finish:
{"action": "finish", "focus_ad": "<ad id to change or keep>", "element": "<creative element>",
 "proposed_change": "<one sentence>", "justification": "<two sentences>", "risk": "<one line or empty>"}

Rules for the justification:
- Only cite numbers that appear in the evidence you were given or in the computed plan.
- Only name ads and placements that exist in this case.
- If you say a placement passes the protected limit, its computed verdict must be a pass, and
  the same for a failure. Never describe a pending metric as a pass or a failure.
- Two sentences maximum. No preamble.
"""


# --------------------------------------------------------------------- models
class ModelReply:
    __slots__ = ("text", "usage", "tool_calls")

    def __init__(self, text, usage=None, tool_calls=None):
        self.text = text
        self.usage = usage or {}
        self.tool_calls = tool_calls or []


class QuotaExhausted(RuntimeError):
    """The provider's daily allowance is gone: stop, do not retry."""


class OpenAICompatModel:
    """Chat-completions client for any OpenAI-compatible endpoint."""

    # Some hosted gateways sit behind bot protection that rejects the default
    # Python user agent with a 403. A plain browser string is accepted.
    USER_AGENT = "Mozilla/5.0 (compatible; orchestrate-agent/1.0)"

    def __init__(self, base_url, model, api_key, timeout=45, temperature=0.2, max_tokens=400,
                 min_interval=0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = "openai-compatible:%s" % model
        self.calls = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.last_error = None
        self.rate_limit_waits = 0
        self.quota_exhausted = False
        self.min_interval = float(min_interval or 0.0)
        self._last_call = 0.0

    def chat(self, messages, images=None, tools=None):
        import urllib.error
        import urllib.request

        payload_messages = _with_images(messages, images)
        payload = {
            "model": self.model,
            "messages": payload_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json",
                     "User-Agent": self.USER_AGENT,
                     "Authorization": "Bearer " + self.api_key},
            method="POST")
        for attempt in range(1, 7):
            if self.min_interval:
                wait = self.min_interval - (time.time() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
            self._last_call = time.time()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.calls += 1
                usage = payload.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                message = payload["choices"][0]["message"]
                return ModelReply(message.get("content") or "", usage,
                                  _native_calls(message.get("tool_calls")))
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:400].decode("utf-8", "replace")
                self.last_error = "HTTP %s: %s" % (exc.code, detail[:300])
                lowered = detail.lower()
                # A per-minute cap clears by itself; a per-day cap does not. The
                # message carries the limit, so read it instead of guessing.
                limits = [int(n) for n in re.findall(r"limit:\s*([0-9]+)", detail)]
                per_minute = "per minute" in lowered or any(n <= 60 for n in limits)
                daily = any(marker in lowered for marker in
                            ("per day", "per_day", "tpd")) or (
                                exc.code == 429 and not per_minute and bool(limits))
                if exc.code == 429 and daily:
                    # Retrying a daily cap just burns the clock: fail fast.
                    self.quota_exhausted = True
                    raise QuotaExhausted(self.last_error)
                if exc.code in (429, 503) and attempt < 6:
                    self.rate_limit_waits += 1
                    time.sleep(_retry_delay(detail, attempt))
                    continue
                if attempt == 6:
                    self.failures += 1
                    return None
            except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as exc:
                self.last_error = "%s: %s" % (type(exc).__name__, str(exc)[:200])
                if attempt == 6:
                    self.failures += 1
                    return None
        return None


class ScriptedPlanner:
    """Deterministic stand-in policy for runs with no model configured.

    It follows the same protocol as a model - inspect, observe, decide - so the
    loop, the tools, the trace and the validation are all exercised end to end,
    and it never invents a number: every figure it writes is copied from the
    computed plan or from a tool observation.  This is a test double, not a
    language model, and every trace it writes says so.
    """

    name = "scripted-offline-stand-in"
    is_scripted = True

    def __init__(self):
        self.calls = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(self, messages, images=None, tools=None):
        self.calls += 1
        task = next((m["content"] for m in messages
                     if m["role"] == "user" and str(m["content"]).startswith("REQUEST ")), "")
        observations = [m for m in messages if m["role"] == "user"
                        and str(m.get("content", "")).startswith("OBSERVATION:")]
        asked = [m for m in messages if m["role"] == "assistant"]
        funded = _funded_from_plan(task)

        if not observations:
            return ModelReply(json.dumps({"action": "tool", "tool": "candidates", "args": {},
                                          "why": "start from the full candidate table"}))
        if len(asked) == 1 and funded:
            ad, scope, _ = funded[0]
            return ModelReply(json.dumps({
                "action": "tool", "tool": "secondary", "args": {"ad": ad, "scope": scope},
                "why": "check the protected metric on the placement the plan funds"}))
        if len(asked) == 2:
            return ModelReply(json.dumps({"action": "tool", "tool": "comparisons", "args": {},
                                          "why": "look for a completed comparison"}))
        if len(asked) == 3 and funded:
            ad = funded[0][0]
            return ModelReply(json.dumps({
                "action": "tool", "tool": "creative", "args": {"ad": ad},
                "why": "read the copy of the placement the plan funds"}))
        return ModelReply(json.dumps(self._finish(task, observations[0]["content"], funded)))

    def _finish(self, task, candidates_observation, funded):
        rows = {c["ad"]: c for c in _candidates(candidates_observation)}
        unallocated = _unallocated_from_plan(task)
        if not funded:
            return {"action": "finish", "focus_ad": None, "element": "primary copy",
                    "proposed_change": "",
                    "justification": "Nothing is bookable at this cutoff: no eligible placement "
                                     "has both a settled qualifying result and a protected metric "
                                     "inside the limit.", "risk": "the plan commits nothing today"}
        ad, scope, amount = funded[0]
        row = rows.get(ad) or {}
        primary = (row.get("primary") or {}).get("value")
        text = "%s in %s takes $%s of the budget at %s per qualifying outcome." % (
            ad, scope, amount, _fmt(primary))
        if unallocated:
            text += (" $%s stays unallocated because the caps and the limit leave no supported "
                     "placement." % _fmt(unallocated))
        else:
            text += " The budget is fully placed inside the placement caps and the ad limits."
        question = task.lower()
        element = "video opening" if ("opening" in question or "video" in question) else "primary copy"
        return {
            "action": "finish",
            "focus_ad": ad,
            "element": element,
            "proposed_change": "Keep the offer and the call to action fixed and test one change "
                               "to the opening line of this ad.",
            "justification": text,
            "risk": "",
        }


def _funded_from_plan(task):
    """Funded placements from the computed plan, biggest commitment first."""
    rows = [(ad, scope, amount) for ad, scope, amount
            in re.findall(r"- (ad_\d+) in (scope_\d+): \$([\d.]+)", task)]
    return sorted(rows, key=lambda row: float(row[2]), reverse=True)


def _unallocated_from_plan(task):
    match = re.search(r"unallocated: ([\d.]+)", task)
    if not match:
        return None
    value = float(match.group(1))
    return None if abs(value) < 1e-9 else value


def _candidates(observation_text):
    prefix = "OBSERVATION: "
    body = observation_text[len(prefix):] if observation_text.startswith(prefix) else observation_text
    try:
        payload = json.loads(body)
    except ValueError:
        return []
    return payload.get("candidates") or []


def _fmt(value):
    """Format a number the way a person would write it, keeping the cents."""
    if isinstance(value, float):
        text = "%.2f" % value
        return text.rstrip("0").rstrip(".") if "." in text else text
    return str(value)


def _with_images(messages, images):
    """Attach images to the last user message as content parts."""
    if not images:
        return messages
    out = []
    for message in messages:
        if message["role"] != "user":
            out.append(message)
            continue
        parts = [{"type": "text", "text": message["content"]}]
        for image in images:
            parts.append({"type": "image_url", "image_url": {
                "url": "data:%s;base64,%s" % (image["mime"], image["data"])}})
        out.append({"role": "user", "content": parts})
    return out


def _retry_delay(detail, attempt):
    """Honour a provider's "try again in Ns" hint, else back off gently."""
    match = re.search(r"try again in ([0-9.]+)\s*s", detail or "", re.I)
    if match:
        return min(45.0, max(7.0, float(match.group(1)) + 1.0))
    return min(45.0, 7.0 * attempt)


def _native_calls(tool_calls):
    """Normalise OpenAI-style tool_calls into {name, arguments} dicts."""
    out = []
    for call in tool_calls or []:
        function = (call or {}).get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        out.append({"name": function.get("name"), "arguments": arguments or {}})
    return out


def _action_from_reply(reply):
    """One action per turn, whether the model used a tool call or JSON text."""
    for call in reply.tool_calls:
        name = call.get("name")
        arguments = call.get("arguments") or {}
        if name == "finish":
            return dict({"action": "finish"}, **arguments)
        return {"action": "tool", "tool": name, "args": arguments,
                "why": arguments.get("why", "") if isinstance(arguments, dict) else ""}
    return _extract_json(reply.text)


def _tool_schema(menu):
    """Build the OpenAI function-calling schema from the tool menu."""
    tools = []
    for tool in menu:
        properties = {}
        for arg, description in (tool.get("args") or {}).items():
            if arg in ("plan", "rows"):
                properties[arg] = {"type": "array", "description": description,
                                   "items": {"type": "object"}}
            else:
                properties[arg] = {"type": "string", "description": description}
        tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": {"type": "object", "properties": properties},
            },
        })
    return tools


def _compact(observation):
    """Serialise an observation, keeping valid JSON if it has to be shortened."""
    text = json.dumps(observation)
    if len(text) <= MAX_OBSERVATION_CHARS:
        return text
    cut = text[:MAX_OBSERVATION_CHARS]
    trimmed = cut[:cut.rfind("}") + 1] if "}" in cut else cut
    return trimmed + ' ...(truncated)}'


# ----------------------------------------------------------------------- loop
class AgentResult:
    def __init__(self):
        self.inspected = []
        self.focus_ad = None
        self.element = None
        self.proposed_change = None
        self.justification = None
        self.risk = ""
        self.steps = []
        self.validation_errors = []
        self.fallback = False
        self.finish_reason = "unknown"

    def as_dict(self):
        return {
            "inspected": self.inspected,
            "focus_ad": self.focus_ad,
            "element": self.element,
            "proposed_change": self.proposed_change,
            "justification": self.justification,
            "risk": self.risk,
            "steps": self.steps,
            "validation_errors": self.validation_errors,
            "fallback": self.fallback,
            "finish_reason": self.finish_reason,
        }


class AgentLoop:
    def __init__(self, dataset, case, model, vision=None, max_steps=MAX_STEPS_DEFAULT, facts=None):
        from .agent_tools import EvidenceTools

        self.dataset = dataset
        self.case = case
        self.model = model
        self.tools = EvidenceTools(dataset, case, vision=vision)
        self.max_steps = max_steps
        self.facts = facts or {}

    def run(self):
        result = AgentResult()
        if self.model is None:
            result.finish_reason = "no model configured"
            result.fallback = True
            return result

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._task_message()},
        ]
        final = None
        tool_schema = _tool_schema(self.tools.menu())
        for step in range(1, self.max_steps + 1):
            reply = self.model.chat(messages, tools=tool_schema)
            if reply is None:
                result.finish_reason = "model call failed: %s" % getattr(self.model, "last_error", "")
                result.fallback = True
                break
            action = _action_from_reply(reply)
            if not isinstance(action, dict) or "action" not in action:
                messages.append({"role": "assistant", "content": reply.text or ""})
                messages.append({"role": "user", "content":
                                 "That was not a JSON action. Reply with one JSON object using "
                                 "the protocol in your instructions."})
                result.steps.append({"step": step, "action": "unparsed",
                                     "raw": (reply.text or "")[:200],
                                     "tool_calls": reply.tool_calls})
                continue

            if action.get("action") == "finish":
                final = action
                result.steps.append({"step": step, "action": "finish"})
                break

            tool_name = action.get("tool")
            observation = self.tools.call(tool_name, action.get("args") or {})
            result.steps.append({
                "step": step,
                "action": "tool",
                "tool": tool_name,
                "args": action.get("args") or {},
                "why": (action.get("why") or "")[:200],
                "observation": json.dumps(observation)[:MAX_OBSERVATION_CHARS],
            })
            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": "OBSERVATION: "
                                                        + _compact(observation)})
            if step == self.max_steps - 1:
                messages.append({"role": "user", "content":
                                 "One step left. Call finish now with your notes."})
        else:
            result.finish_reason = "step limit reached"

        if final is None:
            # The step budget ran out. Ask once for the notes without tools, so
            # a chatty model still produces a checked finish instead of nothing.
            messages.append({"role": "user", "content":
                             "Stop inspecting. Reply with the finish JSON object now, using only "
                             "numbers that appear in the evidence above."})
            reply = self.model.chat(messages)
            if reply is not None:
                candidate = _extract_json(reply.text)
                if isinstance(candidate, dict) and candidate.get("action") == "finish":
                    final = candidate
                    result.finish_reason = "forced finish after step limit"

        result.inspected = self.tools.sources
        if final is None:
            result.fallback = True
            result.finish_reason = result.finish_reason or "no finish action"
            return result

        self._accept(result, final)
        if result.validation_errors:
            result.steps.append({"action": "rejected_finish", "text": result.justification,
                                 "errors": list(result.validation_errors)})
            fixed = self._reask(messages, result.validation_errors)
            if fixed is not None:
                previous = (result.focus_ad, result.element, result.proposed_change,
                            result.justification, result.risk)
                self._accept(result, fixed, keep_previous=False)
                if result.validation_errors:
                    result.steps.append({"action": "rejected_finish", "text": result.justification,
                                         "errors": list(result.validation_errors)})
                    # Second failure: drop the model's text, keep the plan.
                    (result.focus_ad, result.element, result.proposed_change,
                     result.justification, result.risk) = previous[:3] + (None, "")
                    result.fallback = True
                    result.finish_reason = "justification rejected twice"
        result.finish_reason = result.finish_reason or "finished"
        # A plan falls back only when it keeps the template text. An earlier
        # throttled call that was recovered must not mark the plan as degraded.
        result.fallback = result.justification is None
        return result

    # ------------------------------------------------------------------ parts
    def _task_message(self):
        case = self.case
        plan = self.facts.get("plan_summary", "")
        menu = "\n".join("- %s(%s): %s" % (t["name"], ", ".join(t["args"]) or "", t["description"])
                         for t in self.tools.menu())
        return (
            "REQUEST %s (campaign %s)\n"
            "as_of: %s\ndecision deadline: %s\nbudget_usd: %s\nobjective: %s\n"
            "qualifying outcome: %s\nprotected metric: %s %s %s%%\n\n"
            "Question to the agency:\n%s\n\n"
            "COMPUTED PLAN (final, do not change):\n%s\n\n"
            "TOOLS:\n%s\n\n"
            "Inspect what you need, then finish."
            % (case["case_id"], case["campaign_id"], case["as_of"], case["decision_deadline"],
               case["budget_usd"], case["objective"], case["success_event"],
               case.get("secondary_metric"), case.get("secondary_operator"),
               case.get("secondary_limit_pct"), case["question"], plan, menu)
        )

    def _accept(self, result, action, keep_previous=True):
        result.focus_ad = action.get("focus_ad") or None
        result.element = (action.get("element") or "").strip()[:80] or None
        result.proposed_change = (action.get("proposed_change") or "").strip()[:400] or None
        result.justification = (action.get("justification") or "").strip()[:600] or None
        result.risk = (action.get("risk") or "").strip()[:200]
        result.validation_errors = validate_notes(result, self.facts)

    def _reask(self, messages, errors):
        messages = list(messages)
        messages.append({"role": "user", "content":
                         "Your notes failed the plan check:\n- " + "\n- ".join(errors)
                         + "\nReply with the corrected finish action only, using numbers that "
                           "appear in the evidence."})
        reply = self.model.chat(messages)
        if reply is None:
            return None
        action = _extract_json(reply.text)
        return action if isinstance(action, dict) else None


# ---------------------------------------------------------------- validation
_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")
_AD_RE = re.compile(r"\bad_\d+\b")
_SCOPE_RE = re.compile(r"\bscope_\d+\b")
# The same ids written loosely ("ad 76", "scope 126") must not read as numbers.
_LOOSE_ID_RE = re.compile(r"\b(?:ad|scope)[ _]?\d+\b", re.I)
_COUNT_LIMIT = 50
_COMPARE_RE = re.compile(r"\b(versus|vs\.?|than|lift|difference|more|less|higher|lower|"
                          r"beats?|instead of|compared|cheaper|dearer|above the|below the)\b", re.I)
_REMAINS_RE = re.compile(r"\b(?:leaves?|leaving|remains?|remaining|left|unallocated|unused|"
                         r"unspent)\b[^.$!?]{0,24}\$\s?([0-9][0-9,]*(?:\.[0-9]+)?)", re.I)
_FAIL_WORDS = ("fail", "breach", "miss", "outside", "over the limit", "exceed", "too high", "too low")
_PASS_WORDS = ("pass", "meets", "meet the", "inside", "within", "under the limit", "clears", "clear the")


def validate_notes(result, facts):
    """Check the model's written notes against the computed facts.

    Returns a list of problems; an empty list means the notes are usable.
    """
    problems = []
    text = result.justification or ""
    if not text.strip():
        problems.append("the justification is empty")

    funded = facts.get("funded") or {}
    candidates = facts.get("candidates") or {}
    allowed_numbers = facts.get("numbers") or set()

    # A figure the note states as a difference of two known figures is only
    # allowed when the sentence actually makes a comparison; otherwise any two
    # numbers in the row could be subtracted into an invented amount.
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        scanned = _LOOSE_ID_RE.sub(" ", sentence)
        comparative = bool(_COMPARE_RE.search(sentence))
        for token in _NUMBER_RE.findall(scanned):
            cleaned = token.replace("$", "").replace(",", "").replace("%", "")
            try:
                value = float(cleaned)
            except ValueError:
                continue
            decimals = len(cleaned.split(".")[1]) if "." in cleaned else 0
            if not token.strip().startswith("$") and 0 <= value <= _COUNT_LIMIT:
                # A bare small integer is a count ("3 placements"), not money. The
                # amounts are what has to come from the evidence.
                continue
            if not _number_allowed(value, allowed_numbers, decimals,
                                   allow_difference=comparative):
                problems.append("%s is not a number from the computed evidence" % token)

    # "leaves $10 remaining" is a claim about the row's own unallocated amount.
    unallocated = facts.get("unallocated")
    if unallocated is not None:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            # One claim per sentence: the figure the cue governs.
            match = _REMAINS_RE.search(sentence)
            if not match:
                continue
            try:
                value = float(match.group(1).replace(",", ""))
            except ValueError:
                continue
            if abs(value - float(unallocated)) > 0.011:
                problems.append(
                    "the note says $%s remains, but the row leaves %.2f unallocated"
                    % (match.group(1), float(unallocated)))

    for ad_id in set(_AD_RE.findall(text)):
        if ad_id not in facts.get("ad_ids", set()):
            problems.append("%s is not an ad in this case" % ad_id)
    for scope_id in set(_SCOPE_RE.findall(text)):
        if scope_id not in facts.get("scope_ids", set()):
            problems.append("%s is not a placement in this case" % scope_id)

    for sentence in re.split(r"(?<=[.!?])\s+", text):
        lowered = sentence.lower()
        mentions = list(set(_AD_RE.findall(sentence)))
        if not mentions:
            continue
        failing = any(word in lowered for word in _FAIL_WORDS)
        passing = any(word in lowered for word in _PASS_WORDS)
        named_scopes = set(_SCOPE_RE.findall(sentence))
        for ad_id in mentions:
            pairs = [(scope, c) for (a, scope), c in candidates.items() if a == ad_id]
            if named_scopes:
                pairs = [(scope, c) for scope, c in pairs if scope in named_scopes]
            verdicts = [c.get("meets_limit") for _, c in pairs]
            if not verdicts:
                continue
            if (failing or passing) and any(v is None for v in verdicts):
                problems.append(
                    "%s has a pending or unavailable limit verdict, so the note cannot call it a "
                    "pass or a failure" % ad_id)
                continue
            if failing and all(v is True for v in verdicts):
                problems.append("the note says %s fails the limit, but it passes" % ad_id)
            if passing and all(v is False for v in verdicts):
                problems.append("the note says %s passes the limit, but it fails" % ad_id)
            if (failing or passing) and len(set(verdicts)) > 1:
                problems.append("name the placement for %s: its placements disagree on the limit"
                                % ad_id)
            if _says_pending(sentence, ad_id):
                statuses = [c.get("secondary_status") for _, c in pairs]
                if statuses and all(s == "confirmed" for s in statuses):
                    problems.append("the note calls %s pending, but its report is settled" % ad_id)

    if result.focus_ad is not None and result.focus_ad not in {ad for ad, _ in funded}:
        problems.append("focus_ad %s is not a funded placement" % result.focus_ad)
    if result.proposed_change is not None and len(result.proposed_change) < 10:
        problems.append("the proposed creative change is too short to act on")
    return problems


def _says_pending(sentence, ad_id, window=45):
    """True when the word "pending" sits next to this ad, not just in the sentence."""
    lowered = sentence.lower()
    for match in re.finditer(re.escape(ad_id), sentence):
        start, end = match.start(), match.end()
        near = lowered[max(0, start - window):end + window]
        if "pending" in near:
            return True
    return False


def _number_allowed(value, allowed, decimals=None, allow_difference=True):
    """A note may round a figure, or state a difference between two figures.

    ``decimals`` is how many decimal places the note used, so a rounded figure
    ("$10023.7" for 10023.72) still checks out while a made-up one does not.
    A comparative note ("18 orders versus 12, a 6-order lift") is arithmetic on
    evidence, so differences of two known figures are allowed too.  Anything
    else is rejected.
    """
    for candidate in allowed:
        if _close(value, candidate, decimals):
            return True
    if not allow_difference:
        return False
    ordered = sorted(allowed)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1:]:
            if _close(value, second - first, decimals):
                return True
    return False


def _close(value, candidate, decimals=None):
    if abs(value - candidate) <= 0.011:
        return True
    if decimals is not None and round(candidate, decimals) == round(value, decimals):
        return True
    return False


def _extract_json(text):
    """Pull the first JSON object out of a model reply."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:index + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None
