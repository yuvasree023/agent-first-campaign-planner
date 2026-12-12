"""Creative perception: describe an ad's image, or four frames of its video,
including the opening frame where the hook lives.

The problem statement asks the agent to inspect the creative when a detail could
change the recommendation, so this module turns a media file into a short
structured description: scene, on-screen text, call to action.

Rules that keep it safe to run:

* the result is cached per ad id, so an ad is paid for once and a rerun is free;
* a failure of any kind returns ``None`` and the plan keeps its template text;
* nothing here can change an allocation, a metric or a limit.  A description is
  only ever quoted in a creative recommendation.

Videos are sampled at 10%, 50% and 90% of their duration with ffmpeg, so the
model sees the opening, the middle and the end without shipping the whole file.
"""

import base64
import json
import os
import shutil
import subprocess
import tempfile

PROMPT = (
    "You are looking at advertising creative for a paid social campaign. "
    "Describe only what is visible. Reply with one JSON object and nothing else: "
    '{"scene": "one sentence on what the viewer sees", '
    '"product": "the product, offer or subject being sold, as shown, or empty", '
    '"on_screen_text": "any text burned into the image, or empty", '
    '"call_to_action": "the action the creative pushes, or empty"}'
)

MAX_WIDTH = 512


class Vision:
    def __init__(self, model, dataset_dir, cache_dir, ffmpeg="ffmpeg", ffprobe="ffprobe"):
        self.model = model
        self.dataset_dir = dataset_dir
        self.cache_dir = cache_dir
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.ffprobe = ffprobe or shutil.which("ffprobe")
        self.calls = 0
        self.failures = 0
        self.cache_hits = 0

    @property
    def available(self):
        return self.model is not None

    def describe(self, ad):
        """Cached description of one ad's creative, or ``None``."""
        if self.model is None:
            return None
        path = os.path.join(self.cache_dir, "%s.json" % ad["ad_id"])
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    self.cache_hits += 1
                    return json.load(fh)
            except (OSError, ValueError):
                pass
        images = self._images(ad.get("media_path") or "")
        if not images:
            return None
        try:
            reply = self.model.chat(
                [{"role": "user", "content": PROMPT}], images=images)
        except Exception:                       # noqa: BLE001 - any failure degrades
            self.failures += 1
            return None
        if reply is None:
            self.failures += 1
            return None
        self.calls += 1
        parsed = _extract_json(reply.text)
        if not isinstance(parsed, dict):
            self.failures += 1
            return None
        described = {
            "scene": str(parsed.get("scene") or "").strip()[:300],
            "product": str(parsed.get("product") or "").strip()[:160],
            "on_screen_text": str(parsed.get("on_screen_text") or "").strip()[:200],
            "call_to_action": str(parsed.get("call_to_action") or "").strip()[:120],
            "media_path": ad.get("media_path"),
            "frames": len(images),
            "model": getattr(self.model, "name", "model"),
        }
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(described, fh, indent=1)
        return described

    # ------------------------------------------------------------------ media
    def _images(self, media_path):
        if not media_path:
            return []
        full = os.path.join(self.dataset_dir, media_path)
        if not os.path.exists(full):
            return []
        if full.lower().endswith((".mp4", ".mov", ".webm", ".m4v")):
            return self._video_frames(full)
        try:
            with open(full, "rb") as fh:
                return [{"mime": _mime(full), "data": base64.b64encode(fh.read()).decode("ascii")}]
        except OSError:
            return []

    def _video_frames(self, full):
        if not self.ffmpeg or not self.ffprobe:
            return []
        duration = _duration_seconds(self.ffprobe, full)
        if not duration:
            return []
        frames = []
        with tempfile.TemporaryDirectory() as tmp:
            for index, fraction in enumerate((0.0, 0.15, 0.5, 0.9), start=1):
                stamp = max(0.0, duration * fraction)
                target = os.path.join(tmp, "frame%d.jpg" % index)
                command = [self.ffmpeg, "-loglevel", "error", "-ss", "%.2f" % stamp,
                           "-i", full, "-frames:v", "1",
                           "-vf", "scale=%d:-1" % MAX_WIDTH, "-y", target]
                try:
                    subprocess.run(command, check=True, timeout=60,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except (subprocess.SubprocessError, OSError):
                    continue
                if os.path.exists(target):
                    with open(target, "rb") as fh:
                        frames.append({"mime": "image/jpeg",
                                       "data": base64.b64encode(fh.read()).decode("ascii")})
        return frames


def _duration_seconds(ffprobe, path):
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            check=True, capture_output=True, timeout=60, text=True).stdout.strip()
        return float(out)
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _mime(path):
    lowered = path.lower()
    if lowered.endswith(".png"):
        return "image/png"
    if lowered.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lowered.endswith(".webp"):
        return "image/webp"
    return "image/jpeg"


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
