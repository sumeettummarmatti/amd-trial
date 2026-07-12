#!/usr/bin/env python3
"""
agent.py — Merged Video Captioning Agent (AMD Hackathon Track 2, audioless)

This combines the two prior pipelines instead of picking one:

FROM THE 0.90-SCORING SCRIPT (script 2):
  - Stage 1 is a STRUCTURED JSON grounding brief (setting / subjects /
    key_actions / on_screen_text / mood_cues / jokeability / timeline)
    instead of a free-text paragraph. Forcing the model to itemize
    counts/colors/actions into fields produces much more concrete
    downstream captions than a prose description does.
  - "jokeability" rating (low/medium/high) is threaded into style
    prompts so sarcasm/humor intensity is calibrated to the content
    instead of firing blind.
  - Stage 3 self-eval + targeted regeneration: an LLM judge scores
    accuracy + style_match per style (the same two axes the real
    scorer uses) and only the styles that fall below threshold get
    regenerated — this is the single highest-leverage addition since
    it optimizes directly against a proxy of the grading function.

FROM THE DescribeX SCRIPT (script 1):
  - Stage 2 fires ONE INDEPENDENT CALL PER STYLE (own temperature, own
    escalation ladder) instead of one shared 4-key JSON call. A single
    small-model call asked to emit all 4 styles at once tends to
    collapse into a shared sentence skeleton across styles.
  - Banned meta-language ("video", "frame", "scene", "camera", ...) is
    enforced IN CODE after generation, not just requested in the
    prompt — this catches leaks the prompt alone misses.
  - Rolling per-style memory of recent caption openings across clips
    in the same batch, injected as an "avoid reusing" hint, to stop
    concurrently-processed unrelated clips from converging on the same
    tech-metaphor / joke-structure scaffold.
  - Time-budget management + atomic writes + guaranteed placeholder
    fallback captions so the run always produces valid output within
    the runtime cap.

NEW IN THIS MERGE:
  - Judge model is deliberately a DIFFERENT model than the primary
    generation model where possible, to reduce self-preference bias
    (a model tends to rate its own phrasing more favorably).
  - The eval step now also asks for a short "issue" string per style,
    which is fed back into the regeneration prompt as a targeted fix
    instruction instead of a blind retry.
  - No audio/transcript stage — the source clips are audioless, so the
    Whisper/Groq leg from script 2 is removed entirely to save runtime
    budget for the caption + eval passes.

NOTE ON MODEL IDS: Fireworks model slugs drift as models are renamed
or retired. Verify every slug below against your account's Model
Library before running. Nothing else in the pipeline depends on the
specific slug — swap freely.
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
    for path in [".env", "../.env", "../../.env", "/app/.env"]:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            os.environ[k.strip()] = v.strip().strip('"').strip("'")
                print(f"[init] Loaded environment variables from: {os.path.abspath(path)}")
                break
            except Exception as e:
                print(f"[init] Error reading {path}: {e}")


load_env()

# ─── Configuration ───────────────────────────────────────────────────────────
INPUT_PATH = os.environ.get("INPUT_TASKS_PATH", "/input/tasks.json")
OUTPUT_PATH = os.environ.get("OUTPUT_RESULTS_PATH", "/output/results.json")
TEMP_DIR = os.environ.get("TEMP_DIR", "/tmp")

MAX_RUNTIME = 480.0  # Flush at 8 min — leaves headroom for the last in-flight call (up to 90s timeout) plus atomic write, within a 10 min hard cap
START_TIME = time.time()

FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"

# Escalation list for stage-1 grounding (vision-capable models only).
# Trimmed to primary + one fallback — deep escalation chains are what
# blow the 10-min budget on a batch this size. VERIFY SLUGS against
# your Fireworks Model Library before running.
VISION_MODELS = [
    "accounts/fireworks/models/kimi-k2p6",
    "accounts/fireworks/models/minimax-m3",
]

# Escalation list for stage-2 per-style caption writing, and for the
# single-stage last-resort fallback (as text-only continuation there).
TEXT_MODELS = [
    "accounts/fireworks/models/qwen3p7-plus",
    "accounts/fireworks/models/kimi-k2p6",
]

# The judge should NOT be the same model that wrote the captions where
# avoidable, to reduce self-preference bias. No escalation here — a
# single failed judge call just means that style skips regen, it
# doesn't fail the task.
JUDGE_MODEL_POOL = [
    "accounts/fireworks/models/minimax-m3",
    "accounts/fireworks/models/kimi-k2p5",
]

NUM_FRAMES = 8
MAX_REGEN_ROUNDS = 1          # bound runtime: one targeted regen pass — tight budget for 8 clips
EVAL_SCORE_THRESHOLD = 0.6    # matches the real scorer's pass bar

# Words the STAGE2 prompt explicitly forbids because they describe the
# recording medium instead of the depicted content. Enforced in code,
# not just requested in the prompt.
BANNED_META_WORDS = {
    "video", "videos", "clip", "clips", "footage", "film", "films",
    "camera", "cameras", "frame", "frames", "keyframe", "keyframes",
    "shot", "shots", "panning", "scene", "scenes", "description",
    "descriptions", "analyst", "viewer", "viewers", "screen", "screens",
    "pixel", "pixels", "timestamp", "timestamps", "sequence", "sequences",
}

# Per-style sampling temperature. Formal wants precision (low temp);
# the three creative styles want range (higher temp).
STYLE_TEMPERATURE = {
    "formal": 0.25,
    "sarcastic": 0.85,
    "humorous_tech": 0.9,
    "humorous_non_tech": 0.85,
}

# Structural guides (what makes the style work), not a fixed example to
# imitate — imitating one fixed example is how outputs end up sharing a
# skeleton across every clip.
STYLE_GUIDES = {
    "formal": (
        "Write like a wire-service news brief or documentary narration: "
        "third person, objective, precise nouns and verbs, zero humor, "
        "zero opinion. State only what a factual observer could verify."
    ),
    "sarcastic": (
        "Sarcasm REQUIRES a stated incongruity, not just flowery adjectives. "
        "Name the mundane or literal reality directly, then frame it as if it "
        "were grand, momentous, or deliberate — the gap between the two is "
        "the joke. A caption that only adds ornate description ('with the "
        "confidence of a seasoned explorer', 'the garden holds its breath') "
        "without ever contrasting the actual action against an inflated "
        "framing of it is NOT sarcastic, it's just purple prose — this is "
        "the most common way this style fails. Dry, understated, never "
        "mean-spirited."
    ),
    "humorous_tech": (
        "Replace the description itself with a tech/programming metaphor "
        "(deployment, API, git, latency, rendering, debugging, compiling, "
        "etc.) that still tracks the real visual content point-for-point. "
        "The metaphor IS the sentence, not decoration on top of a plain "
        "description. Pick a DIFFERENT corner of tech than 'executing a "
        "process' or 'rendering' if you can. Do NOT change the setting, "
        "location, or objects from what's actually described. Keep at "
        "least one concrete visual anchor (a color, count, or named "
        "object) literally present, even inside the metaphor. "
        "If the scene is a static landscape or has little human action "
        "(mountains, ocean, empty street), do NOT compensate by stacking "
        "more abstract jargon — that produces disconnected buzzword soup "
        "that scores badly on both accuracy and style. Instead pick ONE "
        "single clear tech comparison and spend the whole caption tying it "
        "to the specific grounded nouns (the named rock formation, the "
        "named color of the water, the specific count of trees), not to "
        "generic tech process language."
    ),
    "humorous_non_tech": (
        "Warm, relatable, observational humor — the kind a stand-up "
        "comedian would make about this specific moment. Zero technical "
        "jargon. The joke's SUBJECT must be the primary subject and "
        "primary action from the description (the thing listed first), "
        "not a minor background object (a necklace, a plant, a prop) "
        "unless you are explicitly contrasting that background object "
        "against the primary subject/action. A caption that talks only "
        "about a background detail and never mentions what the primary "
        "subject is actually doing is treated as inaccurate, not just "
        "unfunny — this is the most common way this style fails."
    ),
}

STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]

# ─── Prompts ─────────────────────────────────────────────────────────────────

# Stage 1: structured grounding brief. Concrete itemized fields ground
# the downstream per-style writers far better than a free-text paragraph.
GROUNDING_PROMPT = """You are a factual visual grounding system. You will be shown a sequence of keyframes sampled from a short video clip, in chronological order.

Describe ONLY what is visually observable. Do not speculate, do not add humor, do not add opinion, do not infer anything not directly visible in the frames. Give EXACT counts where countable (e.g. "three cyclists", not "some cyclists") and NAME specific colors rather than general ones (e.g. "mustard yellow", not just "yellow").

Respond with ONLY a single valid JSON object, no markdown fences, no extra text, matching exactly this schema:

{
  "setting": "<string: where this takes place>",
  "subjects": ["<string: each distinct subject/person/animal/object of note>"],
  "key_actions": ["<string: each distinct observable action, in chronological order>"],
  "on_screen_text": ["<string: any visible text, or empty list if none>"],
  "mood_cues": ["<string: observable visual mood cues, e.g. lighting, color, pace>"],
  "jokeability": "<one of exactly: low, medium, high>",
  "timeline": [{"t": <float, use frame index as proxy>, "event": "<string>"}]
}

For "jokeability": rate how appropriate lighthearted humor would be:
- "low": genuinely emotional, serious, or high-stakes content (grief, danger, hardship). Do NOT default to "low" just because a scene is quiet or calm.
- "medium": ordinary, functional, observational content with no strong emotion (routine commuting, working, walking, typical weather).
- "high": visible physical comedy, unexpected mishap, absurd contrast, or inherently silly framing.

Respond with the JSON object only."""

# Stage 2: ONE style per call. Own temperature, own escalation ladder,
# own anti-repetition context, own targeted-fix feedback on regen.
STAGE2_SINGLE_STYLE_PROMPT = """Based on this video description, write ONE caption in the "{style}" style.

VIDEO DESCRIPTION:
{description}
{jokeability_note}
STYLE DEFINITION — {style}:
{guide}
{anchor_block}{reference_block}
CRITICAL RULES:
- Describe the action and environment DIRECTLY as a real-world event/scene. Do not describe the video medium itself.
- NEVER use meta-language or refer to the media, camera, or process. Specifically, DO NOT use these words anywhere in your caption: video, videos, clip, clips, footage, film, films, camera, cameras, frame, frames, keyframe, keyframes, shot, shots, panning, scene, scenes, description, descriptions, analyst, viewer, viewers, screen, screens, pixel, pixels, timestamp, timestamps, sequence, sequences.
- Do not start with "this shows", "this is", "the footage depicts", or similar phrases. Just describe the content directly.
- 2-4 sentences, 40-120 words.
- Must accurately reflect the VIDEO DESCRIPTION content.
{avoid_block}{feedback_block}
Respond with ONLY the caption text. No label, no quotes, no markdown, no preamble, no explanation."""

# Stage 3: judge scores accuracy + style_match per style (mirrors the
# real scorer's two axes) AND gives a short actionable "issue" note so
# regeneration can target the specific problem instead of retrying blind.
EVAL_PROMPT_TEMPLATE = """You are an evaluator judging a video caption against the video content shown in these keyframes.

Score it on two dimensions (0.0 to 1.0):
1. accuracy: how faithfully the caption reflects what is actually shown in the frames.
2. style_match: how well the caption matches its intended tone.
   - formal: professional, objective, factual (no jokes)
   - sarcastic: dry, ironic, lightly mocking
   - humorous_tech: funny with technology/programming references
   - humorous_non_tech: funny everyday humor, NO technical jargon

Caption ({style}): "{caption}"

STRICT RULES:
- Output ONLY valid JSON, nothing else. No explanation, no preamble.
- JSON must exactly match this structure:
{{"accuracy": 0.0, "style_match": 0.0, "issue": "<one short sentence: the single biggest fixable problem, or empty string if none>"}}
- Scores must be floats between 0.0 and 1.0."""


# ─── Parsing / validation helpers ────────────────────────────────────────────

def try_parse_json(raw: str) -> Optional[dict]:
    if not raw:
        return None
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return None


def clean_caption_text(raw: str) -> str:
    """Strip reasoning traces, code fences, style labels, and wrapping
    quotes from a single-caption model response."""
    if not raw:
        return ""
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(
        r"^(caption|formal|sarcastic|humorous[_ ]tech|humorous[_ ]non[_ ]tech)\s*[:\-]\s*",
        "", text, flags=re.IGNORECASE,
    )
    text = text.strip()
    if len(text) >= 2 and text[0] in "\"'" and text[-1] in "\"'":
        text = text[1:-1].strip()
    return text


def contains_banned_language(text: str) -> Optional[str]:
    for w in re.findall(r"[a-zA-Z']+", text.lower()):
        if w in BANNED_META_WORDS:
            return w
    return None


def validate_caption(text: str, anchor_facts: Optional[List[str]] = None) -> bool:
    if not text:
        return False
    words = text.split()
    if len(words) < 15 or len(words) > 140:
        return False
    if text.rstrip()[-1] not in ".!?":
        return False
    if contains_banned_language(text):
        return False
    if anchor_facts and not anchor_overlap_ok(text, anchor_facts):
        return False
    return True


_ANCHOR_STOPWORDS = {
    "with", "that", "this", "from", "into", "over", "under", "near",
    "toward", "towards", "while", "their", "there", "which", "about",
    "against", "these", "those", "along", "across", "onto",
}


def _anchor_keywords(fact: str) -> List[str]:
    words = re.findall(r"[a-zA-Z']+", fact.lower())
    return [w for w in words if len(w) >= 4 and w not in _ANCHOR_STOPWORDS]


def build_anchor_facts(brief: dict) -> List[str]:
    """Pull a short list of concrete, must-stay-identifiable phrases
    straight from the structured grounding brief — primary subject(s),
    primary action(s), one mood/color cue. Deliberately NOT the prose
    formal caption: passing raw brief fields avoids nudging the other
    styles toward mirroring formal's sentence structure, while still
    giving each independent call something concrete to stay anchored to."""
    facts: List[str] = []
    facts.extend((brief.get("subjects") or [])[:2])
    facts.extend((brief.get("key_actions") or [])[:2])
    mood = brief.get("mood_cues") or []
    if mood:
        facts.append(mood[0])

    seen, out = set(), []
    for f in facts:
        f = (f or "").strip()
        if f and f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return out[:4]


def anchor_overlap_ok(text: str, anchor_facts: List[str], min_matches: int = 1) -> bool:
    """Cheap code-level guard against total drift into pure metaphor/
    jargon: require at least one keyword from at least `min_matches`
    anchor facts to still appear (allowing paraphrase of everything
    else). This is intentionally lenient — it's a safety net for total
    drift (e.g. v4's humorous_tech caption above), not a precision
    accuracy check; the LLM judge in Stage 3 still catches subtler
    accuracy issues."""
    cap_words = set(re.findall(r"[a-zA-Z']+", text.lower()))
    matches = 0
    for fact in anchor_facts:
        kws = _anchor_keywords(fact)
        if any(w in cap_words for w in kws):
            matches += 1
    return matches >= min(min_matches, len(anchor_facts)) if anchor_facts else True


def brief_to_description(brief: dict) -> str:
    """Flatten the structured Stage-1 JSON brief into a readable text
    block for the Stage-2 per-style prompts."""
    on_screen = brief.get("on_screen_text") or []
    text_note = f"\nVisible text: {', '.join(on_screen)}" if on_screen else ""
    return (
        f"Setting: {brief.get('setting', 'Unknown')}\n"
        f"Subjects: {', '.join(brief.get('subjects', []) or [])}\n"
        f"Key actions (in order): {'; '.join(brief.get('key_actions', []) or [])}\n"
        f"Mood/Atmosphere: {', '.join(brief.get('mood_cues', []) or [])}"
        f"{text_note}"
    )


def jokeability_note_for_style(style: str, jokeability: str) -> str:
    if style not in ("sarcastic", "humorous_tech", "humorous_non_tech"):
        return ""
    if jokeability == "low":
        return "\nNote: this clip has LOW jokeability — keep any humor subtle and never trivialize the content.\n"
    if jokeability == "high":
        return "\nNote: this clip has HIGH jokeability — lean fully into the humor, don't hedge.\n"
    return ""


def elapsed() -> float:
    return time.time() - START_TIME


def budget_ok() -> bool:
    return elapsed() < MAX_RUNTIME


def get_api_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY", "") or os.environ.get("VLM_API_KEY", "")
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


# ─── Frame extraction (cv2, no ffmpeg dependency — clips are audioless) ──────

def extract_frames(video_path: str, num_frames: int = NUM_FRAMES) -> List[str]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    if total <= 0:
        cap.release()
        return []

    start_frame = int(total * 0.05)
    end_frame = int(total * 0.95)
    usable = end_frame - start_frame
    if usable < num_frames:
        start_frame, end_frame, usable = 0, total, total

    step = usable / num_frames
    indices = [int(start_frame + i * step) for i in range(num_frames)]

    frames_b64 = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        max_dim = 768
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            frames_b64.append(base64.b64encode(buf).decode("utf-8"))

    cap.release()
    duration = total / fps if fps > 0 else 0
    print(f"[extract] {len(frames_b64)} frames from {video_path} (total={total}, fps={fps:.1f}, duration={duration:.1f}s)")
    return frames_b64


def frames_to_content(frames_b64: List[str]) -> list:
    return [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{f}"}} for f in frames_b64]


# ─── Fireworks API call ──────────────────────────────────────────────────────

def call_fireworks(api_key: str, model: str, messages: list,
                    temperature: float = 0.4, max_tokens: int = 1024,
                    json_mode: bool = False, timeout: int = 90) -> dict:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    resp = requests.post(FIREWORKS_URL, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


# ─── Agent ────────────────────────────────────────────────────────────────────

class CaptionAgent:
    def __init__(self):
        self.api_key = get_api_key()
        self.results = {}
        self.semaphore = asyncio.Semaphore(3)
        self._lock = asyncio.Lock()

        self.recent_openings: Dict[str, List[str]] = collections.defaultdict(list)
        self._openings_lock = asyncio.Lock()

    # ── Download ──────────────────────────────────────────────────────────
    async def download_video(self, url: str, dest: str) -> bool:
        print(f"[download] {url}")
        try:
            loop = asyncio.get_event_loop()

            def _dl():
                r = requests.get(url, stream=True, timeout=120)
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)

            await loop.run_in_executor(None, _dl)
            size_mb = os.path.getsize(dest) / (1024 * 1024)
            print(f"[download] OK → {dest} ({size_mb:.1f} MB)")
            return True
        except Exception as e:
            print(f"[download] FAIL: {e}")
            return False

    # ── Stage 1: structured grounding brief ────────────────────────────────
    async def ground_scene(self, frames_b64: List[str]) -> (Optional[dict], Optional[str]):
        """Returns (brief_dict, model_used_for_grounding)."""
        content = [{"type": "text", "text": GROUNDING_PROMPT}] + frames_to_content(frames_b64)
        messages = [{"role": "user", "content": content}]
        loop = asyncio.get_event_loop()

        for model in VISION_MODELS:
            if not budget_ok():
                return None, None
            print(f"[stage1] Trying {model}...")
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda m=model: call_fireworks(self.api_key, m, messages, temperature=0.0, max_tokens=1500, timeout=90),
                )
                raw = result["choices"][0]["message"].get("content", "")
                brief = try_parse_json(raw)
                if brief and brief.get("setting"):
                    print(f"[stage1] OK via {model} (jokeability={brief.get('jokeability')})")
                    return brief, model
                print(f"[stage1] {model} produced unparseable/incomplete brief")
            except Exception as e:
                print(f"[stage1] {model} failed: {e}")

        return None, None

    # ── Stage 2: one style, one independent call ────────────────────────
    async def generate_single_style_caption(self, description: str, style: str, jokeability: str,
                                              avoid_openings: Optional[List[str]] = None,
                                              feedback: Optional[str] = None,
                                              anchor_facts: Optional[List[str]] = None,
                                              reference_caption: Optional[str] = None) -> Optional[str]:
        guide = STYLE_GUIDES.get(style, "")
        avoid_block = ""
        if avoid_openings:
            joined = "; ".join(f'"{o}..."' for o in avoid_openings)
            avoid_block = f"\nAvoid reusing these openings/metaphors already used for other clips in this batch — pick a different angle: {joined}\n"

        feedback_block = ""
        if feedback:
            feedback_block = f"\nA prior attempt at this caption had this specific problem — fix it directly: {feedback}\n"

        anchor_block = ""
        if anchor_facts:
            joined = "; ".join(anchor_facts)
            anchor_block = (
                f"\nGROUNDED FACTS — at least one of these must still be "
                f"identifiable in your caption (paraphrase the wording however "
                f"you like, but don't drop all of them): {joined}\n"
            )

        reference_block = ""
        if reference_caption:
            reference_block = (
                f"\nFOR FACT-CHECKING ONLY (do NOT copy its sentence structure, "
                f"wording, or order — this is only here so you don't contradict "
                f"the verified facts): \"{reference_caption}\"\n"
            )

        prompt = STAGE2_SINGLE_STYLE_PROMPT.format(
            description=description,
            style=style,
            guide=guide,
            jokeability_note=jokeability_note_for_style(style, jokeability),
            avoid_block=avoid_block,
            feedback_block=feedback_block,
            anchor_block=anchor_block,
            reference_block=reference_block,
        )
        messages = [
            {"role": "system", "content": "You are a precise, creative caption writer. Output only the caption text — no labels, quotes, or explanation."},
            {"role": "user", "content": prompt},
        ]

        loop = asyncio.get_event_loop()
        temperature = STYLE_TEMPERATURE.get(style, 0.7)

        for model in TEXT_MODELS:
            if not budget_ok():
                return None
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda m=model: call_fireworks(self.api_key, m, messages, temperature=temperature, max_tokens=2048, timeout=90),
                )
                raw = result["choices"][0]["message"].get("content", "")
                caption = clean_caption_text(raw)
                if validate_caption(caption, anchor_facts=anchor_facts):
                    print(f"[stage2:{style}] OK via {model}")
                    return caption
                if caption and anchor_facts and not anchor_overlap_ok(caption, anchor_facts):
                    reason = "drifted off all grounded anchors"
                else:
                    reason = contains_banned_language(caption) if caption else "empty/invalid"
                print(f"[stage2:{style}] {model} rejected (reason={reason!r}), escalating...")
            except Exception as e:
                print(f"[stage2:{style}] {model} failed: {e}")

        return None

    async def generate_styled_captions(self, description: str, jokeability: str, styles: List[str],
                                        anchor_facts: Optional[List[str]] = None) -> Optional[Dict[str, str]]:
        async with self._openings_lock:
            avoid_snapshot = {s: list(self.recent_openings.get(s, []))[-4:] for s in styles}

        captions: Dict[str, str] = {}

        # Formal goes first and solo: it's the cheapest/most reliable call
        # (low temp, no creative pressure), and once it exists it can act
        # as an accuracy fact-check reference for the other three — without
        # those three being generated FROM it, which would risk collapsing
        # per-style independence back into a shared structure.
        formal_cap = None
        if "formal" in styles:
            formal_cap = await self.generate_single_style_caption(
                description, "formal", jokeability, avoid_snapshot.get("formal"),
                anchor_facts=anchor_facts,
            )
            if formal_cap:
                captions["formal"] = formal_cap

        remaining = [s for s in styles if s != "formal"]
        outputs = await asyncio.gather(*[
            self.generate_single_style_caption(
                description, s, jokeability, avoid_snapshot.get(s),
                anchor_facts=anchor_facts, reference_caption=formal_cap,
            )
            for s in remaining
        ])
        for s, c in zip(remaining, outputs):
            if c:
                captions[s] = c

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

    # ── Stage 3: self-eval + targeted regeneration ─────────────────────────
    async def judge_caption(self, frames_b64: List[str], judge_model: str, style: str, caption: str) -> Optional[dict]:
        prompt = EVAL_PROMPT_TEMPLATE.format(style=style, caption=caption)
        content = [{"type": "text", "text": prompt}] + frames_to_content(frames_b64)
        messages = [{"role": "user", "content": content}]
        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(
                None,
                lambda: call_fireworks(self.api_key, judge_model, messages, temperature=0.1, max_tokens=300, json_mode=True, timeout=90),
            )
            raw = result["choices"][0]["message"].get("content", "")
            parsed = try_parse_json(raw)
            if parsed and "accuracy" in parsed and "style_match" in parsed:
                return parsed
        except Exception as e:
            print(f"[stage3] judge failed for '{style}': {e}")
        return None

    async def evaluate_and_refine(self, frames_b64: List[str], description: str, jokeability: str,
                                   captions: Dict[str, str], grounding_model: Optional[str],
                                   anchor_facts: Optional[List[str]] = None) -> Dict[str, str]:
        if not budget_ok():
            return captions

        judge_model = next((m for m in JUDGE_MODEL_POOL if m != grounding_model), JUDGE_MODEL_POOL[0])

        for round_num in range(MAX_REGEN_ROUNDS):
            if not budget_ok():
                break

            scores = await asyncio.gather(*[
                self.judge_caption(frames_b64, judge_model, s, captions[s]) for s in captions
            ])
            score_map = dict(zip(captions.keys(), scores))

            weak = {}
            for style, sc in score_map.items():
                if not sc:
                    continue
                combined = (float(sc.get("accuracy", 1.0)) + float(sc.get("style_match", 1.0))) / 2
                if combined < EVAL_SCORE_THRESHOLD:
                    weak[style] = sc.get("issue", "")
                    print(f"[stage3] weak '{style}' score={combined:.2f} issue={sc.get('issue', '')!r}")

            if not weak:
                print("[stage3] All styles passed eval threshold ✅")
                break

            if not budget_ok():
                break

            regen_results = await asyncio.gather(*[
                self.generate_single_style_caption(
                    description, style, jokeability, feedback=issue or None, anchor_facts=anchor_facts,
                )
                for style, issue in weak.items()
            ])
            for style, new_cap in zip(weak.keys(), regen_results):
                if new_cap:
                    captions[style] = new_cap
                    print(f"[stage3] regenerated '{style}' (round {round_num + 1})")

        return captions

    # ── Single-Stage Fallback (last resort if grounding fails entirely) ────
    async def single_stage_caption(self, frames_b64: List[str], styles: List[str]) -> Optional[Dict[str, str]]:
        prompt = (
            f"I am showing you {len(frames_b64)} uniformly sampled frames from a short video clip (in chronological order).\n\n"
            "Generate captions for this video in exactly four styles:\n"
            "- formal: Professional, objective, factual tone\n"
            "- sarcastic: Dry, ironic, lightly mocking tone\n"
            "- humorous_tech: Funny with technology/programming references\n"
            "- humorous_non_tech: Everyday humor with no technical jargon\n\n"
            "CRITICAL RULES:\n"
            "- Describe the action and environment DIRECTLY as a real-world event/scene. Do not describe the video medium itself.\n"
            "- NEVER use meta-language: video, clip, footage, film, camera, frame, shot, panning, scene, description, analyst, viewer, screen, pixel, timestamp, sequence.\n"
            "- Do not start with 'this shows', 'this is', 'the footage depicts', or similar.\n"
            "- Each caption 2-4 sentences.\n"
            "- Return ONLY a valid JSON object with keys: formal, sarcastic, humorous_tech, humorous_non_tech"
        )
        content = [{"type": "text", "text": prompt}] + frames_to_content(frames_b64)
        messages = [{"role": "user", "content": content}]
        loop = asyncio.get_event_loop()

        for model in VISION_MODELS:
            if not budget_ok():
                return None
            print(f"[fallback] Trying {model}...")
            try:
                result = await loop.run_in_executor(
                    None,
                    lambda m=model: call_fireworks(self.api_key, m, messages, temperature=0.7, max_tokens=4096, json_mode=True, timeout=90),
                )
                raw = result["choices"][0]["message"].get("content", "")
                data = try_parse_json(raw)
                if not data:
                    print(f"[fallback] JSON parsing failed for {model}")
                    continue
                captions, valid = {}, True
                for style in styles:
                    cap = clean_caption_text(str(data.get(style, "")))
                    if not validate_caption(cap):
                        valid = False
                        print(f"[fallback] {model} '{style}' failed validation")
                        break
                    captions[style] = cap
                if not valid:
                    continue
                print(f"[fallback] OK via {model}")
                return captions
            except Exception as e:
                print(f"[fallback] {model} failed: {e}")

        return None

    # ── Process One Task ──────────────────────────────────────────────────
    async def process_task(self, task: dict):
        task_id = task.get("task_id", "unknown")
        video_url = task.get("video_url", "")
        styles = task.get("styles", STYLES)

        fallback_caps = {
            "formal": f"Automated description generation failed for item {task_id}; content details are unavailable.",
            "sarcastic": "Well, this one kept its secrets. No further comment.",
            "humorous_tech": f"An unhandled exception was thrown while processing item {task_id}; no fallback data was recovered.",
            "humorous_non_tech": "This one's a mystery even to the robots.",
        }
        async with self._lock:
            self.results[task_id] = {s: fallback_caps.get(s, "Unable to process this clip.") for s in styles}

        async with self.semaphore:
            if not budget_ok():
                print(f"[{task_id}] Skipped — time budget exhausted ({elapsed():.0f}s)")
                return

            local_path = os.path.join(TEMP_DIR, f"video_{task_id}.mp4")
            if not await self.download_video(video_url, local_path):
                return

            try:
                loop = asyncio.get_event_loop()
                frames = await loop.run_in_executor(None, lambda: extract_frames(local_path, NUM_FRAMES))
                if not frames:
                    raise RuntimeError("No frames extracted")

                captions = None

                if budget_ok():
                    brief, grounding_model = await self.ground_scene(frames)
                    if brief and budget_ok():
                        description = brief_to_description(brief)
                        jokeability = brief.get("jokeability", "medium")
                        anchor_facts = build_anchor_facts(brief)
                        captions = await self.generate_styled_captions(description, jokeability, styles, anchor_facts)
                        if captions and budget_ok():
                            captions = await self.evaluate_and_refine(
                                frames, description, jokeability, captions, grounding_model, anchor_facts
                            )

                if not captions and budget_ok():
                    print(f"[{task_id}] Structured pipeline failed, trying single-stage fallback...")
                    captions = await self.single_stage_caption(frames, styles)

                if captions:
                    async with self._lock:
                        self.results[task_id] = captions
                    self.write_results_atomic()
                    print(f"[{task_id}] ✓ Done ({elapsed():.0f}s elapsed)")
                else:
                    print(f"[{task_id}] ✗ All caption strategies failed — keeping placeholders")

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
        output = [{"task_id": tid, "captions": caps} for tid, caps in self.results.items()]
        os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)
        tmp = OUTPUT_PATH + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
            with open(tmp, "r", encoding="utf-8") as f:
                json.load(f)
            os.replace(tmp, OUTPUT_PATH)
            print(f"[write] Atomically wrote {len(output)} results to {OUTPUT_PATH}")
        except Exception as e:
            print(f"[write] FAILED: {e}")
            try:
                os.remove(tmp)
            except Exception:
                pass

    def write_dummy_results(self, tasks: list):
        for t in tasks:
            tid = t.get("task_id", "unknown")
            self.results[tid] = {s: f"[{s}] Content from item {t.get('video_url', 'N/A')}" for s in t.get("styles", STYLES)}

    # ── Main Entry ────────────────────────────────────────────────────────
    async def run(self):
        print("=" * 60)
        print("  Merged Video Captioning Agent — AMD Hackathon Track 2")
        print("=" * 60)

        if not os.path.exists(INPUT_PATH):
            print(f"[init] Input not found at {INPUT_PATH}")
            raise SystemExit(1)

        with open(INPUT_PATH, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        print(f"[init] Loaded {len(tasks)} task(s)")

        if not self.api_key:
            print("[init] WARNING: No FIREWORKS_API_KEY/VLM_API_KEY set, writing dummy results")
            self.write_dummy_results(tasks)
            self.write_results_atomic()
            raise SystemExit(0)

        print(f"[init] API key configured ({'*' * 4}{self.api_key[-4:]})")

        await asyncio.gather(*[self.process_task(t) for t in tasks])

        self.write_results_atomic()
        print(f"\n[done] Agent finished in {elapsed():.1f}s with {len(self.results)}/{len(tasks)} tasks completed")


if __name__ == "__main__":
    asyncio.run(CaptionAgent().run())
