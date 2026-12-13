"""Optional language layer, used for wording only.

The agent makes every allocation decision with plain arithmetic.  This module
can reword a rationale sentence or a creative recommendation, and nothing else.
Three rules keep it harmless:

* it is off unless a provider key is configured, so a run without a key still
  produces a complete ``output.csv`` from templates;
* every reply is cached on disk under a key built from the ad and the prompt,
  so a rerun costs nothing and repeats itself exactly;
* callers treat a missing, failed or empty reply as "use the template", which
  is why the deterministic path is always exercised first.

Configuration (all optional):
    LLM_BASE_URL   default https://api.groq.com/openai/v1
    LLM_MODEL      default llama-3.3-70b-versatile
    LLM_API_KEY    or GROQ_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY
"""

import hashlib
import json
import os
import urllib.error
import urllib.request


class LLMClient:
    def __init__(self, cache_dir=None, base_url=None, model=None, api_key=None, timeout=20):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL")
                         or "https://api.groq.com/openai/v1").rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or "llama-3.3-70b-versatile"
        self.api_key = (api_key or os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
                        or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY"))
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "llm")
        self.timeout = timeout
        self.calls = 0
        self.cache_hits = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def available(self):
        return bool(self.api_key)

    def complete(self, prompt, cache_key):
        """Return text for the prompt, or ``None`` so the caller uses a template."""
        digest = hashlib.sha1(("%s|%s|%s" % (self.model, cache_key, prompt)).encode("utf-8")).hexdigest()
        path = os.path.join(self.cache_dir, digest + ".json")
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    self.cache_hits += 1
                    return json.load(fh).get("text")
            except (OSError, ValueError):
                pass
        if not self.available:
            return None
        try:
            text, usage = self._post(prompt)
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            self.failures += 1
            return None
        if not text:
            return None
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"text": text, "usage": usage, "model": self.model, "key": cache_key}, fh)
        return text

    def _post(self, prompt):
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 160,
        }).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.calls += 1
        usage = payload.get("usage") or {}
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        return payload["choices"][0]["message"]["content"], usage

    def stats(self):
        return {
            "model": self.model,
            "available": self.available,
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }
