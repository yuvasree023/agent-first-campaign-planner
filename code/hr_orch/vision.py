"""Creative perception, cached against the file itself.

The previous version cached a description against an ad id, which meant the same
file described twice cost twice, a re-encoded file kept a stale description, and
nothing tied a stored description back to bytes on disk. This version keys the
cache on the file's sha256, records the path, size and hash beside every
description, samples the opening three seconds as well as the timestamps the data
records, and says explicitly when audio was not transcribed.

Rules that keep it honest:

* a description always names the file it came from, and ``verify_entry`` re-hashes
  that file, so a description that no longer matches its bytes can be found;
* a field the model could not establish is null with a readable flag, never a
  guess;
* with no model, the reader serves cache hits only, so a clean run needs no key;
* nothing here can change an allocation, a metric or a limit.
"""

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

PROMPT = (
    "You are auditing advertising creative for a paid social campaign. Report only what is "
    "visible in the frames supplied. Quote on-screen text exactly as it appears, including "
    "punctuation and capitalisation; do not paraphrase or tidy it. If text is present but "
    "illegible, say so and leave the quote null rather than guessing. If there is no call to "
    "action, set cta_present to false and cta_wording to null. Reply with one JSON object and "
    "nothing else:\n"
    '{"first_scene": "what the viewer sees in the first three seconds", '
    '"product": "the product, offer or subject being sold, as shown, or null", '
    '"on_screen_text_readable": true or false, '
    '"on_screen_text": "the text shown, exactly, or null", '
    '"cta_present": true or false, '
    '"cta_wording": "the exact words of the call to action, or null", '
    '"frames": [{"timestamp": "MM:SS", "visible": "what is on screen", '
    '"text_visible": "the text visible in this frame exactly, or null", '
    '"text_readable": true or false}], '
    '"unreadable": ["anything present but illegible, or empty"]}'
)

OPENING_SECONDS = 3.0
MAX_WIDTH = 512
VIDEO_SUFFIXES = (".mp4", ".mov", ".webm", ".m4v")


def fingerprint(path):
    """(sha256, byte size) of a media file, or (None, 0) when it is missing."""
    if not path or not os.path.isfile(path):
        return None, 0
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest(), os.path.getsize(path)


def sample_times(duration, segment_starts_ms=()):
    """The frames to send: the opening three seconds, the data's timestamps, then spread.

    The opening gets its own samples because the hook lives there and the old
    spread of 0/15/50/90% could miss it entirely on a long video.
    """
    if not duration or duration <= 0:
        return []
    seconds = {0.0}
    step = 0.0
    while step <= min(OPENING_SECONDS, duration):
        seconds.add(round(step, 2))
        step += 1.0
    for start_ms in segment_starts_ms or []:
        try:
            value = float(start_ms) / 1000.0
        except (TypeError, ValueError):
            continue
        if 0 <= value <= duration:
            seconds.add(round(value, 2))
    for fraction in (0.5, 0.9):
        seconds.add(round(duration * fraction, 2))
    out = []
    for value in sorted(seconds):
        out.append((value, "%02d:%02d" % (int(value // 60), int(round(value % 60)))))
    return out


class Vision:
    def __init__(self, model, dataset_dir, cache_dir, ffmpeg="ffmpeg", ffprobe="ffprobe",
                 cache_only=False):
        self.model = model
        self.dataset_dir = dataset_dir
        self.cache_dir = cache_dir
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self.ffprobe = ffprobe or shutil.which("ffprobe")
        self.cache_only = cache_only or model is None
        self.calls = 0
        self.failures = 0
        self.cache_hits = 0

    @property
    def available(self):
        return self.model is not None

    # ------------------------------------------------------------------ cache
    def _cache_path(self, digest):
        return os.path.join(self.cache_dir, digest[:2], "%s.json" % digest)

    def cached(self, digest):
        path = self._cache_path(digest)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as fh:
                entry = json.load(fh)
        except (OSError, ValueError):
            return None
        self.cache_hits += 1
        return entry

    def verify_entry(self, entry):
        """True when the stored description still matches the file it names."""
        if not entry or not entry.get("sha256"):
            return False
        path = os.path.join(self.dataset_dir, entry.get("media_path") or "")
        digest, size = fingerprint(path)
        return digest == entry["sha256"] and size == entry.get("byte_size")

    # ------------------------------------------------------------- describe
    def describe(self, ad, segment_starts_ms=()):
        """A cached description of this ad's creative, or ``None``.

        ``None`` means there is nothing trustworthy to say: no media path, no file,
        no cache entry and no model to read it with.
        """
        media_path = ad.get("media_path") or ""
        full = os.path.join(self.dataset_dir, media_path)
        digest, size = fingerprint(full)
        if not digest:
            return None
        entry = self.cached(digest)
        if entry is not None:
            return entry
        if self.cache_only:
            return None
        images, sent = self._images(full, segment_starts_ms)
        if not images:
            return None
        prompt = PROMPT
        if sent:
            prompt += "\nThe frames supplied are at: %s." % ", ".join(label for _s, label in sent)
        try:
            reply = self.model.chat([{"role": "user", "content": prompt}], images=images)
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
        described = self._entry(parsed, media_path, digest, size, sent, ad)
        os.makedirs(os.path.dirname(self._cache_path(digest)), exist_ok=True)
        with open(self._cache_path(digest), "w", encoding="utf-8") as fh:
            json.dump(described, fh, indent=1)
        return described

    def _entry(self, parsed, media_path, digest, size, sent, ad):
        readable = bool(parsed.get("on_screen_text_readable"))
        text = parsed.get("on_screen_text")
        cta_present = bool(parsed.get("cta_present"))
        cta = parsed.get("cta_wording")
        allowed = {label for _s, label in sent}
        frames = []
        for item in parsed.get("frames") or []:
            if not isinstance(item, dict):
                continue
            label = str(item.get("timestamp") or "").strip()
            if allowed and label not in allowed:
                continue
            frame_text = item.get("text_visible")
            frame_readable = bool(item.get("text_readable"))
            frames.append({
                "timestamp": label,
                "visible": str(item.get("visible") or "").strip()[:240],
                "text_visible": (str(frame_text).strip()[:240]
                                 if (frame_text and frame_readable) else None),
                "text_readable": frame_readable,
            })
        frames.sort(key=lambda f: f["timestamp"])
        audio = self._audio(media_path)
        return {
            "media_path": media_path,
            "sha256": digest,
            "byte_size": size,
            "first_scene": str(parsed.get("first_scene") or "").strip()[:300] or None,
            "product": str(parsed.get("product") or "").strip()[:160] or None,
            "on_screen_text_readable": readable,
            "on_screen_text": (str(text).strip()[:300] if (text and readable) else None),
            "cta_present": cta_present,
            "cta_wording": (str(cta).strip()[:160] if (cta and cta_present) else None),
            "frames": frames,
            "unreadable": [str(u).strip()[:200] for u in (parsed.get("unreadable") or [])
                           if str(u).strip()],
            "audio": audio,
            "frames_sent": len(sent),
            "model": getattr(self.model, "name", "model"),
            "ad_id_seen": ad.get("ad_id"),
        }

    def _audio(self, media_path):
        """Whether this file has audio, and a transcript only when one was read."""
        full = os.path.join(self.dataset_dir, media_path)
        if not full.lower().endswith(VIDEO_SUFFIXES):
            return {"status": "absent", "transcript": None}
        if not self.ffprobe or not os.path.exists(full):
            return {"status": "unavailable", "transcript": None}
        try:
            out = subprocess.run(
                [self.ffprobe, "-v", "error", "-select_streams", "a",
                 "-show_entries", "stream=index", "-of", "csv=p=0", full],
                capture_output=True, text=True, timeout=60)
        except (subprocess.SubprocessError, OSError):
            return {"status": "unavailable", "transcript": None}
        if not out.stdout.strip():
            return {"status": "absent", "transcript": None}
        # A transcript needs an audio-capable model; none is wired in this version,
        # so the stream is reported as present but untranscribed rather than guessed.
        return {"status": "present_not_transcribed", "transcript": None}

    # --------------------------------------------------------------- media
    def _images(self, full, segment_starts_ms):
        if full.lower().endswith(VIDEO_SUFFIXES):
            return self._video_frames(full, segment_starts_ms)
        try:
            with open(full, "rb") as fh:
                return ([{"mime": _mime(full), "data": base64.b64encode(fh.read()).decode("ascii")}],
                        [])
        except OSError:
            return [], []

    def _video_frames(self, full, segment_starts_ms):
        if not self.ffmpeg or not self.ffprobe:
            return [], []
        duration = _duration_seconds(self.ffprobe, full)
        if not duration:
            return [], []
        times = sample_times(duration, segment_starts_ms)
        frames, sent = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for index, (stamp, label) in enumerate(times, start=1):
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
                    sent.append((stamp, label))
        return frames, sent


def _duration_seconds(ffprobe, path):
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=60)
        return float(out.stdout.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        return None


def _mime(path):
    lowered = path.lower()
    if lowered.endswith(".png"):
        return "image/png"
    if lowered.endswith(".webp"):
        return "image/webp"
    if lowered.endswith(".gif"):
        return "image/gif"
    return "image/jpeg"


def _extract_json(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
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
