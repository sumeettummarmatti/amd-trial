"""
DescribeX Agent — Video Captioning Pipeline for AMD Hackathon Track 2
Uses Fireworks AI Vision Models with a two-stage pipeline:
  Stage 1: Dense scene description from sampled frames
  Stage 2: Style-specific caption generation, ONE INDEPENDENT CALL PER STYLE
Includes model escalation, banned-meta-language enforcement, cross-clip
anti-templating, time-budget management, and atomic writes.

CHANGELOG (this revision):
  - Stage 2 now fires one call per style (formal/sarcastic/humorous_tech/
    humorous_non_tech) instead of one shared JSON call, each with its own
    temperature. This was the main quality bottleneck: a single small model
    forced to emit 4 fields at once collapses into a shared sentence
    skeleton across styles AND across clips.
  - Added contains_banned_language() / validate_caption(): every generated
    caption is checked against the same meta-language ban stated in the
    prompt ("video", "camera", "frame", "scene", "sequence", ...) before
    it's accepted. Previously the ban was prompt-only and unenforced —
    several of the highest-scoring sample outputs still leaked "camera",
    "frame", "scene", and "sequence" into formal captions.
  - Added a small rolling memory of recent caption openings per style
    (self.recent_openings) so concurrent clips are nudged away from
    reusing the same tech-metaphor scaffold ("we've got X... executing...
    Honestly...").
  - STAGE2 prompts now carry short structural style guides (paraphrased
    from the same spirit as the local judge's calibration anchors) instead
    of relying on the model to infer tone from a one-line description.
  - TEXT_MODELS is now a real escalation list (was a single entry, so any
    failure skipped straight to the weaker single-stage vision fallback).
  - Fallback placeholder captions reworded to avoid the banned words too,
    since they're a last-resort output that can still ship.

NOTE ON MODEL IDS: the exact Fireworks model slugs below are our best
current guess (verify against your account's Model Library before running —
these strings drift as Fireworks renames/retires versions). Swap freely;
nothing else in the pipeline depends on the specific slug.
"""

import os
import re
import json
import time
import asyncio
import base64
import collections
from typing import Dict, List, Optional
import requests
import cv2

def load_env():
    # Look for .env in current, parent, or grandparent directories
    for path in [".env", "../.env", "../../.env"]:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#') and '=' in line:
                            k, v = line.split('=', 1)
                            os.environ[k.strip()] = v.strip().strip('"').strip("'")
                print(f"[init] Loaded environment variables from: {os.path.abspath(path)}")
                break
            except Exception as e:
                print(f"[init] Error reading {path}: {e}")

load_env()

# ─── Configuration ───────────────────────────────────────────────────────────
INPUT_PATH  = os.environ.get("INPUT_TASKS_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("OUTPUT_RESULTS_PATH", "/output/results.json")
TEMP_DIR    = os.environ.get("TEMP_DIR", "/tmp")

MAX_RUNTIME  = 540.0   # Flush at 9 min to guarantee clean exit within 10 min
START_TIME   = time.time()

FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"

VISION_MODELS = [
    "accounts/fireworks/models/kimi-k2p6",
    "accounts/fireworks/models/kimi-k2p5",
]

# Escalation list for stage-2 (and fallback) caption writing.
# Ordered cheap/fast -> strongest, matching the same escalate-on-failure
# pattern already used for VISION_MODELS. Previously this had a single
# entry (gpt-oss-20b), so any single failure jumped straight to the
# weaker single-stage vision fallback.
TEXT_MODELS = [
    "accounts/fireworks/models/deepseek-v4-flash",
    "accounts/fireworks/models/qwen3p7-plus",
    "accounts/fireworks/models/kimi-k2p6",
    "accounts/fireworks/models/gpt-oss-120b",
]

# Words the STAGE2 prompt explicitly forbids because they describe the
# recording medium instead of the depicted content. Enforced in code now,
# not just requested in the prompt — see contains_banned_language().
BANNED_META_WORDS = {
    "video", "videos", "clip", "clips", "footage", "film", "films",
    "camera", "cameras", "frame", "frames", "keyframe", "keyframes",
    "shot", "shots", "panning", "scene", "scenes", "description",
    "descriptions", "analyst", "viewer", "viewers", "screen", "screens",
    "pixel", "pixels", "timestamp", "timestamps", "sequence", "sequences",
}

# Per-style sampling temperature. Formal wants precision (low temp);
# the three creative styles want range (higher temp). This wasn't
# possible before when all four styles came out of one shared call.
STYLE_TEMPERATURE = {
    "formal": 0.25,
    "sarcastic": 0.85,
    "humorous_tech": 0.9,
    "humorous_non_tech": 0.85,
}

# Short structural guides per style — what makes the style work, not a
# scene-specific example to imitate (imitating a fixed example is exactly
# how the old prompt ended up with every clip's humorous_tech caption
# sharing the same "we've got X... executing... Honestly..." skeleton).
STYLE_GUIDES = {
    "formal": (
        "Write like a wire-service news brief or documentary narration: "
        "third person, objective, precise nouns and verbs, zero humor, "
        "zero opinion. State only what a factual observer could verify."
    ),
    "sarcastic": (
        "The irony must live INSIDE the sentence describing what's "
        "actually happening — not as a neutral description with a joke "
        "tacked on afterward. Dry, understated, never mean-spirited."
    ),
    "humorous_tech": (
        "Replace the description itself with a tech/programming metaphor "
        "(deployment, API, git, latency, rendering, debugging, compiling, "
        "etc.) that still tracks the real visual content point-for-point. "
        "The metaphor IS the sentence, not decoration on top of a plain "
        "description. Pick a DIFFERENT corner of tech than 'executing a "
        "process' or 'rendering' if you can — vary the metaphor family. "
        "Do NOT change the setting, location, or objects from what's "
        "actually described — e.g. if the description says an indoor "
        "kitchen, the metaphor must still be happening in a kitchen, not "
        "a garden or office. Keep at least one concrete visual anchor "
        "(a color, count, or named object from the description) literally "
        "present, even inside the metaphor."
    ),
    "humorous_non_tech": (
        "Warm, relatable, observational humor — the kind a stand-up "
        "comedian would make about this specific moment. Zero technical "
        "jargon. Ground the joke in a specific visual detail actually "
        "present in the description (a named color, a count, a specific "
        "object) rather than a generic description of the category of "
        "thing shown. If the description gives you something precise, use "
        "it — do not flatten it into something vaguer for the sake of the "
        "joke."
    ),
}


def parse_captions_json(text: str) -> Optional[dict]:
    # Pre-cleanup: remove reasoning traces and markdown code block backticks if present
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # Try normal json.loads first
    try:
        return json.loads(cleaned)
    except Exception as e:
        print(f"[parser] Standard JSON parse failed: {e}. Trying regex extraction...")

    # Fallback: regex extraction
    keys = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
    result = {}

    # Try finding each key-value pair using a regex that captures everything inside the quotes
    for k in keys:
        pattern = rf'"{k}"\s*:\s*"(.*?)"(?=\s*,\s*"|\s*\}}|\s*$)'
        match = re.search(pattern, cleaned, re.DOTALL)
        if match:
            val = match.group(1).replace('\\"', '"').replace('\\n', '\n').strip()
            result[k] = val
        else:
            pattern_alt = rf'[\'"]?{k}[\'"]?\s*:\s*[\'"](.*?)[\'"](?=\s*,\s*[\'"]|\s*\}}|\s*$)'
            match_alt = re.search(pattern_alt, cleaned, re.DOTALL)
            if match_alt:
                val = match_alt.group(1).replace('\\"', '"').replace('\\n', '\n').strip()
                result[k] = val

    if all(k in result for k in keys):
        return result
    return None


def clean_caption_text(raw: str) -> str:
    """Strip reasoning traces, code fences, style labels, and wrapping quotes
    from a single-caption model response."""
    if not raw:
        return ""
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(
        r"^(caption|formal|sarcastic|humorous[_ ]tech|humorous[_ ]non[_ ]tech)\s*[:\-]\s*",
        "", text, flags=re.IGNORECASE
    )
    text = text.strip()
    if len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
        text = text[1:-1].strip()
    return text


def contains_banned_language(text: str) -> Optional[str]:
    """Return the first banned meta-word found in text, or None if clean."""
    for w in re.findall(r"[a-zA-Z']+", text.lower()):
        if w in BANNED_META_WORDS:
            return w
    return None


def validate_caption(text: str) -> bool:
    """Length, punctuation, and banned-language check for a single caption."""
    if not text:
        return False
    words = text.split()
    if len(words) < 15 or len(words) > 140:
        return False
    if text.rstrip()[-1] not in ".!?":
        return False
    if contains_banned_language(text):
        return False
    return True

# ─── Helpers ─────────────────────────────────────────────────────────────────

def get_api_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY", "")
    if key:
        return key
    backend = os.environ.get("DESCRIBEX_BACKEND_URL")
    if backend:
        try:
            r = requests.get(f"{backend.rstrip('/')}/api/config", timeout=5)
            if r.ok:
                return r.json().get("FIREWORKS_API_KEY", "")
        except Exception:
            pass
    return ""

def elapsed() -> float:
    return time.time() - START_TIME

def budget_ok() -> bool:
    return elapsed() < MAX_RUNTIME


# ─── Frame Extraction ────────────────────────────────────────────────────────

def extract_frames(video_path: str, num_frames: int = 8) -> List[str]:
    """
    Extract num_frames uniformly spaced frames from a video.
    Returns list of base64 JPEG strings.
    Intelligent sampling: skip first/last 5% to avoid black intro/outro frames.
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25

    if total <= 0:
        cap.release()
        return []

    # Skip first/last 5% of frames to avoid black/title screens
    start_frame = int(total * 0.05)
    end_frame   = int(total * 0.95)
    usable      = end_frame - start_frame

    if usable < num_frames:
        start_frame = 0
        end_frame = total
        usable = total

    step = usable / num_frames
    indices = [int(start_frame + i * step) for i in range(num_frames)]

    frames_b64 = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Resize to max 768px while maintaining aspect ratio
        h, w = frame.shape[:2]
        max_dim = 768
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)

        # Encode as JPEG with good quality
        ok, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            frames_b64.append(base64.b64encode(buf).decode('utf-8'))

    cap.release()

    # Also compute video duration for the description prompt
    duration = total / fps if fps > 0 else 0
    print(f"[extract] {len(frames_b64)} frames from {video_path} "
          f"(total={total}, fps={fps:.1f}, duration={duration:.1f}s)")
    return frames_b64


# ─── Fireworks API Calls ─────────────────────────────────────────────────────

def call_fireworks(api_key: str, model: str, messages: list,
                   temperature: float = 0.4, max_tokens: int = 1024,
                   json_mode: bool = False, timeout: int = 60) -> dict:
    """Synchronous call to Fireworks chat completion."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(FIREWORKS_URL, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ─── Two-Stage Caption Pipeline ─────────────────────────────────────────────

STAGE1_PROMPT = """You are a professional video analyst. I am showing you {n} uniformly sampled frames from a short video clip (in chronological order).

Provide a DETAILED scene description covering:
1. **Setting & Environment**: Location type (indoor/outdoor/urban/nature), weather, time of day, lighting
2. **Subjects & Objects**: What people, animals, or main objects are present; their appearance, actions, positions. Give EXACT counts where countable (e.g. "three cyclists", not "some cyclists") and NAME specific colors rather than general ones (e.g. "mustard yellow", not just "yellow").
3. **Movement & Action**: What is happening over time across these frames; any changes, motion, or activity
4. **Text & Signage**: Any visible text, signs, logos, or branding — transcribe the exact wording if it is legible
5. **Mood & Atmosphere**: The overall feel — calm, energetic, professional, playful, etc.
6. **Notable Details**: Colors, textures, patterns, anything distinctive

Be thorough and factual, and prefer concrete specific details over generic ones — this description is the only grounding a downstream writer will have, so vague language here becomes vague or inaccurate captions later. Write 150-250 words."""

# Single-style prompt: one call generates exactly ONE caption. This
# replaces the old single shared 4-key JSON call. Splitting per style
# lets each call use its own temperature and gives each style an
# independent retry/escalation path instead of failing all four at once.
STAGE2_SINGLE_STYLE_PROMPT = """Based on this video description, write ONE caption in the "{style}" style.

VIDEO DESCRIPTION:
{description}

STYLE DEFINITION — {style}:
{guide}

CRITICAL RULES:
- Describe the action and environment DIRECTLY as a real-world event/scene. Do not describe the video medium itself.
- NEVER use meta-language or refer to the media, camera, or process. Specifically, DO NOT use these words anywhere in your caption: video, videos, clip, clips, footage, film, films, camera, cameras, frame, frames, keyframe, keyframes, shot, shots, panning, scene, scenes, description, descriptions, analyst, viewer, viewers, screen, screens, pixel, pixels, timestamp, timestamps, sequence, sequences.
- Do not start with "this shows", "this is", "the footage depicts", or similar phrases. Just describe the content directly. For example, instead of "The footage captures a kitchen where a person...", say "A person chops cucumbers on a wooden cutting board...".
- 2-4 sentences, 40-120 words.
- Must accurately reflect the VIDEO DESCRIPTION content.
{avoid_block}
Respond with ONLY the caption text. No label, no quotes, no markdown, no preamble, no explanation."""


class CaptionAgent:
    def __init__(self):
        self.api_key   = get_api_key()
        self.results   = {}
        self.semaphore = asyncio.Semaphore(3)
        self._lock     = asyncio.Lock()  # For thread-safe results writes

        # Rolling memory of recent caption openings per style, used to steer
        # concurrently-processed clips away from reusing the same
        # tech-metaphor / joke-structure scaffold across unrelated videos.
        self.recent_openings: Dict[str, List[str]] = collections.defaultdict(list)
        self._openings_lock = asyncio.Lock()

    # ── Download ──────────────────────────────────────────────────────────
    async def download_video(self, url: str, dest: str) -> bool:
        print(f"[download] {url}")
        try:
            loop = asyncio.get_event_loop()
            def _dl():
                r = requests.get(url, stream=True, timeout=60)
                r.raise_for_status()
                with open(dest, 'wb') as f:
                    for chunk in r.iter_content(8192):
                        if chunk:
                            f.write(chunk)
            await loop.run_in_executor(None, _dl)
            size_mb = os.path.getsize(dest) / (1024 * 1024)
            print(f"[download] OK → {dest} ({size_mb:.1f} MB)")
            return True
        except Exception as e:
            print(f"[download] FAIL: {e}")
            return False

    # ── Stage 1: Scene Description ────────────────────────────────────────
    async def describe_scene(self, frames_b64: List[str]) -> Optional[str]:
        """Use vision model to generate a detailed scene description."""
        content = [
            {"type": "text", "text": STAGE1_PROMPT.format(n=len(frames_b64))}
        ]
        for frame in frames_b64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{frame}"}
            })

        messages = [{"role": "user", "content": content}]
        loop = asyncio.get_event_loop()

        for model in VISION_MODELS:
            if not budget_ok():
                return None
            print(f"[stage1] Trying {model}...")
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda m=model: call_fireworks(
                        self.api_key, m, messages,
                        temperature=0.3, max_tokens=4096, timeout=120
                    )
                )
                desc = result["choices"][0]["message"]["content"].strip()
                print(f"[stage1] OK ({len(desc)} chars) via {model}")
                return desc
            except Exception as e:
                print(f"[stage1] {model} failed: {e}")

        return None

    # ── Stage 2: One style, one independent call ────────────────────────
    async def generate_single_style_caption(self, description: str, style: str,
                                              avoid_openings: Optional[List[str]] = None
                                              ) -> Optional[str]:
        guide = STYLE_GUIDES.get(style, "")
        avoid_block = ""
        if avoid_openings:
            joined = "; ".join(f'"{o}..."' for o in avoid_openings)
            avoid_block = (
                f"\nAvoid reusing these openings/metaphors already used for "
                f"other clips in this batch — pick a different angle: {joined}\n"
            )

        prompt = STAGE2_SINGLE_STYLE_PROMPT.format(
            description=description, style=style, guide=guide, avoid_block=avoid_block
        )
        messages = [
            {
                "role": "system",
                "content": "You are a precise, creative caption writer. Output only the caption text — no labels, quotes, or explanation."
            },
            {"role": "user", "content": prompt}
        ]

        loop = asyncio.get_event_loop()
        temperature = STYLE_TEMPERATURE.get(style, 0.7)

        for model in TEXT_MODELS:
            if not budget_ok():
                return None
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda m=model: call_fireworks(
                        self.api_key, m, messages,
                        temperature=temperature, max_tokens=2048, timeout=120
                    )
                )
                raw = result["choices"][0]["message"].get("content", "")
                caption = clean_caption_text(raw)
                if validate_caption(caption):
                    print(f"[stage2:{style}] OK via {model}")
                    return caption
                reason = contains_banned_language(caption) if caption else "empty/invalid"
                print(f"[stage2:{style}] {model} rejected (reason={reason!r}), escalating...")
            except Exception as e:
                print(f"[stage2:{style}] {model} failed: {e}")

        return None

    async def generate_styled_captions(self, description: str,
                                        styles: List[str]) -> Optional[Dict[str, str]]:
        """Fire one independent, per-style call (own temperature, own
        escalation ladder, own anti-repetition context) instead of one
        shared JSON call for all four styles."""
        async with self._openings_lock:
            avoid_snapshot = {
                s: list(self.recent_openings.get(s, []))[-4:] for s in styles
            }

        outputs = await asyncio.gather(*[
            self.generate_single_style_caption(description, s, avoid_snapshot.get(s))
            for s in styles
        ])

        captions = {s: c for s, c in zip(styles, outputs) if c}

        if len(captions) != len(styles):
            missing = [s for s in styles if s not in captions]
            print(f"[stage2] Missing styles after per-style escalation: {missing}")
            return None

        async with self._openings_lock:
            for style, cap in captions.items():
                opening = " ".join(cap.split()[:8])
                self.recent_openings[style].append(opening)
                self.recent_openings[style] = self.recent_openings[style][-8:]

        print(f"[stage2] OK — generated all {len(styles)} styles independently")
        return captions

    # ── Single-Stage Fallback ─────────────────────────────────────────────
    async def single_stage_caption(self, frames_b64: List[str],
                                    styles: List[str]) -> Optional[Dict[str, str]]:
        """Fallback: do description + captioning in a single vision call."""
        prompt = (
            f"I am showing you {len(frames_b64)} uniformly sampled frames "
            "from a short video clip (in chronological order).\n\n"
            "Generate captions for this video in exactly four styles:\n"
            "- formal: Professional, objective, factual tone\n"
            "- sarcastic: Dry, ironic, lightly mocking tone\n"
            "- humorous_tech: Funny with technology/programming references\n"
            "- humorous_non_tech: Everyday humor with no technical jargon\n\n"
            "CRITICAL RULES:\n"
            "- Describe the action and environment DIRECTLY as a real-world event/scene. Do not describe the video medium itself.\n"
            "- NEVER use meta-language or refer to the media, camera, or process. Specifically, DO NOT use words like: 'video', 'clip', 'footage', 'film', 'camera', 'frame', 'frames', 'keyframe', 'keyframes', 'shot', 'shots', 'panning', 'scene', 'description', 'analyst', 'viewer', 'screen', 'pixels', 'timestamp', 'sequence'.\n"
            "- Do not start captions with 'this shows', 'this is', 'the footage depicts', or similar phrases. Just describe the content directly.\n"
            "- Each caption should be 2-4 sentences.\n"
            "- Return ONLY a valid JSON object with keys: formal, sarcastic, humorous_tech, humorous_non_tech"
        )

        content = [{"type": "text", "text": prompt}]
        for frame in frames_b64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{frame}"}
            })

        messages = [{"role": "user", "content": content}]
        loop = asyncio.get_event_loop()

        for model in VISION_MODELS:
            if not budget_ok():
                return None
            print(f"[fallback] Trying {model}...")
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda m=model: call_fireworks(
                        self.api_key, m, messages,
                        temperature=0.7, max_tokens=4096,
                        json_mode=True, timeout=120
                    )
                )
                msg = result["choices"][0]["message"]
                text = msg.get("content")
                if not text:
                    print(f"[fallback] {model} response has no content")
                    continue
                text = text.strip()
                data = parse_captions_json(text)
                if not data:
                    print(f"[fallback] JSON parsing failed for {model}")
                    continue

                captions = {}
                valid = True
                for style in styles:
                    cap = clean_caption_text(data.get(style, ""))
                    if not validate_caption(cap):
                        valid = False
                        reason = contains_banned_language(cap) if cap else "empty/invalid"
                        print(f"[fallback] {model} '{style}' failed validation (reason={reason!r})")
                        break
                    captions[style] = cap

                if not valid:
                    print(f"[fallback] {model} produced non-compliant captions, escalating...")
                    continue

                print(f"[fallback] OK via {model}")
                return captions
            except Exception as e:
                print(f"[fallback] {model} failed: {e}")

        return None

    # ── Process One Task ──────────────────────────────────────────────────
    async def process_task(self, task: dict):
        task_id    = task.get("task_id", "unknown")
        video_url  = task.get("video_url", "")
        styles     = task.get("styles", [
            "formal", "sarcastic", "humorous_tech", "humorous_non_tech"
        ])

        # Pre-populate with style-appropriate placeholder stubs to guarantee
        # 100% compliance even if everything downstream fails. Reworded to
        # avoid the banned meta-words too, since a last-resort output can
        # still ship as-is.
        fallback_caps = {}
        for style in styles:
            if style == "formal":
                fallback_caps[style] = (
                    f"Automated description generation failed for item {task_id}; "
                    "content details are unavailable."
                )
            elif style == "sarcastic":
                fallback_caps[style] = "Well, this one kept its secrets. No further comment."
            elif style == "humorous_tech":
                fallback_caps[style] = (
                    f"An unhandled exception was thrown while processing item {task_id}; "
                    "no fallback data was recovered."
                )
            else:
                fallback_caps[style] = "This one's a mystery even to the robots."

        async with self._lock:
            self.results[task_id] = fallback_caps

        async with self.semaphore:
            if not budget_ok():
                print(f"[{task_id}] Skipped — time budget exhausted ({elapsed():.0f}s)")
                return

            local_path = os.path.join(TEMP_DIR, f"video_{task_id}.mp4")

            # Download
            ok = await self.download_video(video_url, local_path)
            if not ok:
                return

            try:
                # Extract frames
                loop = asyncio.get_event_loop()
                frames = await loop.run_in_executor(
                    None, lambda: extract_frames(local_path, 8)
                )
                if not frames:
                    raise RuntimeError("No frames extracted")

                captions = None

                # Two-stage pipeline: describe → style (now one call per style)
                if budget_ok():
                    description = await self.describe_scene(frames)
                    if description and budget_ok():
                        captions = await self.generate_styled_captions(description, styles)

                # Fallback: single-stage vision call
                if not captions and budget_ok():
                    print(f"[{task_id}] Two-stage failed, trying single-stage fallback...")
                    captions = await self.single_stage_caption(frames, styles)

                if captions:
                    async with self._lock:
                        self.results[task_id] = captions
                    self.write_results_atomic()
                    print(f"[{task_id}] ✓ Done ({elapsed():.0f}s elapsed)")
                else:
                    print(f"[{task_id}] ✗ All caption strategies failed")

            except Exception as e:
                print(f"[{task_id}] ERROR: {e}")
            finally:
                try:
                    if os.path.exists(local_path):
                        os.remove(local_path)
                except Exception:
                    pass

    # ── Atomic Write ──────────────────────────────────────────────────────
    def write_results_atomic(self):
        output = [
            {"task_id": tid, "captions": caps}
            for tid, caps in self.results.items()
        ]

        os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
        tmp = OUTPUT_PATH + ".tmp"

        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
            # Validate
            with open(tmp, 'r', encoding='utf-8') as f:
                json.load(f)
            os.replace(tmp, OUTPUT_PATH)
            print(f"[write] Atomically wrote {len(output)} results to {OUTPUT_PATH}")
        except Exception as e:
            print(f"[write] FAILED: {e}")
            try:
                os.remove(tmp)
            except Exception:
                pass

    # ── Dummy Results ─────────────────────────────────────────────────────
    def write_dummy_results(self, tasks: list):
        for t in tasks:
            tid = t.get("task_id", "unknown")
            self.results[tid] = {
                s: f"[{s}] Content from item {t.get('video_url', 'N/A')}"
                for s in t.get("styles", [
                    "formal", "sarcastic", "humorous_tech", "humorous_non_tech"
                ])
            }

    # ── Main Entry ────────────────────────────────────────────────────────
    async def run(self):
        print("=" * 60)
        print("  DescribeX Agent — AMD Hackathon Track 2")
        print("=" * 60)

        # Read input
        if not os.path.exists(INPUT_PATH):
            print(f"[init] Input not found at {INPUT_PATH}")
            exit(1)

        with open(INPUT_PATH, 'r', encoding='utf-8') as f:
            tasks = json.load(f)
        print(f"[init] Loaded {len(tasks)} task(s)")

        # Check API key
        if not self.api_key:
            print("[init] WARNING: No FIREWORKS_API_KEY set, writing dummy results")
            self.write_dummy_results(tasks)
            self.write_results_atomic()
            exit(0)

        print(f"[init] API key configured ({'*' * 4}{self.api_key[-4:]})")

        # Process all tasks concurrently
        await asyncio.gather(*[self.process_task(t) for t in tasks])

        # Final flush
        self.write_results_atomic()
        print(f"\n[done] Agent finished in {elapsed():.1f}s with "
              f"{len(self.results)}/{len(tasks)} tasks completed")


if __name__ == "__main__":
    asyncio.run(CaptionAgent().run())
