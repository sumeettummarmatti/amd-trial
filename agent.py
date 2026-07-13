#!/usr/bin/env python3
# AMD Hackathon — Track 2: Video Captioning Agent
# Reads  /input/tasks.json   (or ./input/tasks.json for local dev)
# Writes /output/results.json

# Max parallel tasks — 4 keeps us well within the 10-min limit for ~12 clips
MAX_WORKERS = 4

import os
import sys
import json
import time
import io
import base64
import tempfile
import requests
import re
import subprocess
from pathlib import Path
from PIL import Image
import imagehash
from fireworks.client import Fireworks

# ── Constants ──────────────────────────────────────────────────────────────────
GROUNDING_PROMPT = """OUTPUT RULE: Your response must begin with '{' and end with '}'. Do NOT write any preamble, explanation, analysis, or reasoning text before or after the JSON object. Any response that does not start with '{' is invalid.

You are a factual visual grounding system. You will be shown a sequence of \
keyframes sampled from a short video clip, in chronological order.

Describe ONLY what is visually observable. Do not speculate, do not add humor, \
do not add opinion, do not infer anything not directly visible in the frames.

Respond with ONLY a single valid JSON object, no markdown fences, no extra text, \
matching exactly this schema:

{
  "setting": "<string: where this takes place>",
  "subjects": ["<string: each distinct subject/person/animal/object of note>"],
  "key_actions": ["<string: each distinct observable action>"],
  "on_screen_text": ["<string: any visible text, or empty list if none>"],
  "mood_cues": ["<string: observable visual mood cues, e.g. lighting, color, pace>"],
  "jokeability": "<one of exactly: low, medium, high>",
  "timeline": [{"t": <float seconds, use frame index as proxy>, "event": "<string>"}]
}

For "jokeability": rate how appropriate lighthearted humor would be for this \
specific clip's content, based on what is visually happening — not the topic \
category. The same subject (animal, person, machine, weather, sport, food) can \
land at any level depending on what is actually visible:

- "low": genuinely emotional, serious, or high-stakes content (grief, danger, \
hardship, tension). Do NOT default to "low" just because a scene is quiet, calm, \
or slow-paced — stillness alone is not seriousness.
- "medium": the default for ordinary, functional, or observational content with \
no strong emotional charge and no visible comedy (routine commuting, working, \
walking, typical weather, standard gameplay, plating food normally).
- "high": content with visible physical comedy, an unexpected mishap, absurd \
contrast, or inherently silly framing — e.g. an animal stumbling over itself, \
someone tripping or fumbling, a comedic near-miss, an odd visual juxtaposition. \
This applies regardless of subject matter; a sports blooper, a food mishap, or a \
glitchy piece of tech can all be "high" just as easily as an animal clip.

Actively check the visual behavior against all three levels above before \
choosing — do not default to "low" or "medium" out of caution.

Respond with the JSON object only. Do not write anything before '{'.
"""

STYLE_PROMPTS = {
    "formal": (
        "Write a formal, professional, objective caption. Factual tone, no humor. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'The subject proceeds through the marked route without deviation.'"
    ),
    "sarcastic": (
        "Write a sarcastic caption — dry, ironic, lightly mocking, grounded in the "
        "SPECIFIC action described, not generic. "
        "Write in third-person only — never use 'I', 'me', 'my', 'we', or 'you'. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'The pigeon surveys its kingdom of one park bench with the confidence of a landlord.'"
    ),
    "humorous_tech": (
        "Write a funny caption using technology/programming references or metaphors. "
        "Write in third-person only — never use 'I', 'me', 'my', 'we', or 'you'. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'404: graceful landing not found.'"
    ),
    "humorous_non_tech": (
        "Write a funny, everyday-humor caption — no technical jargon, relatable and "
        "light-hearted. "
        "Write in third-person only — never use 'I', 'me', 'my', 'we', or 'you'. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'Confidence level: main character. Execution level: blooper reel.'"
    ),
}

REQUIRED_FIELDS = [
    "setting", "subjects", "key_actions", "on_screen_text",
    "mood_cues", "jokeability", "timeline"
]

IMAGE_MAX_SIDE = 640
JPEG_QUALITY = 85
MAX_TOKENS = 2048
REQUEST_TIMEOUT_S = 60

# Model config — VLM grounding + caption writing use Kimi.
DEFAULT_VLM_MODEL     = "accounts/fireworks/models/kimi-k2p6"     # vision — grounding stage
DEFAULT_CAPTION_MODEL = "accounts/fireworks/models/kimi-k2p6"     # text — caption stage (thinking disabled)
FIREWORKS_API_URL     = "https://api.fireworks.ai/inference/v1/chat/completions"

# Devil's Advocate QA: two independent implementations, tried in the order
# given by DA_PROVIDER_ORDER (comma-separated env var, default below). This
# lets you swap which one is primary vs. fallback for testing without
# touching any code — just change the env var.
DA_MODEL_FIREWORKS   = "accounts/fireworks/models/qwen3p7-plus"  # different model from Kimi — avoids grading its own homework
DA_MODEL_GEMMA       = "gemma-3-27b-it"
GEMMA_API_URL        = f"https://generativelanguage.googleapis.com/v1beta/models/{DA_MODEL_GEMMA}:generateContent"
DA_TIMEOUT_S         = 60
GEMMA_TIMEOUT_S      = 120  # Gemma 26B is slower — give it more time
DEFAULT_DA_ORDER     = "fireworks,gemma"  # first = primary, second = fallback

DEVILS_ADVOCATE_EXPECTED_STYLES = (
    "formal",
    "sarcastic",
    "humorous_tech",
    "humorous_non_tech",
)


# ── Helper functions ───────────────────────────────────────────────────────────

def get_duration_seconds(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        print(f"[Warning] ffprobe failed: {e}. Falling back to 60.0s.", file=sys.stderr)
        return 60.0


def download_clip(video_url: str, dest: Path) -> Path:
    print(f"Downloading {video_url} -> {dest}...")
    with requests.get(video_url, stream=True, timeout=90) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return dest


def dedup_frames(frame_paths: list) -> list:
    kept, kept_hashes = [], []
    for p in frame_paths:
        h = imagehash.phash(Image.open(p))
        if any(h - kh <= 4 for kh in kept_hashes):
            continue
        kept.append(p)
        kept_hashes.append(h)
    return kept


def extract_keyframes(video_path: str, out_dir: Path, max_frames: int) -> list:
    """
    Segment-based extraction: pick `max_frames` timestamps evenly spaced across
    the FULL duration of the clip, and grab exactly one frame at each via ffmpeg
    seeking. Ensures long clips (30s-2min hidden set) get coverage across their
    whole length instead of biasing toward the start.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = get_duration_seconds(video_path)
    buffer = duration * 0.05
    usable_start = buffer
    usable_end = max(duration - buffer, buffer + 0.1)
    span = max(usable_end - usable_start, 0.1)

    frame_paths = []
    for i in range(max_frames):
        ts = usable_start + span * (i / max(max_frames - 1, 1))
        out_path = out_dir / f"frame_{i:03d}.jpg"
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(ts),
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "3",
            str(out_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if out_path.exists():
            frame_paths.append(str(out_path))
        else:
            print(f"[Warning] Failed to extract frame at t={ts:.2f}s: {result.stderr[:200]}", file=sys.stderr)

    if not frame_paths:
        return []

    frame_paths = dedup_frames(frame_paths)
    return frame_paths


def load_and_resize(path: str, max_side: int = IMAGE_MAX_SIDE) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)))
    return img


def try_parse_json(raw_text: str):
    """Robustly extract a JSON object from an LLM response."""
    if not raw_text:
        return None

    text = raw_text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    return None


def deep_extract_fields(data, target_fields):
    """Recursively extract required fields from a nested dict/list structure."""
    extracted = {}
    if isinstance(data, dict):
        for f in target_fields:
            if f in data and data[f] is not None:
                extracted[f] = data[f]
        for v in data.values():
            if isinstance(v, (dict, list)):
                deep_res = deep_extract_fields(v, target_fields)
                for f in target_fields:
                    if f in deep_res and f not in extracted:
                        extracted[f] = deep_res[f]
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (dict, list)):
                deep_res = deep_extract_fields(item, target_fields)
                for f in target_fields:
                    if f in deep_res and f not in extracted:
                        extracted[f] = deep_res[f]
    return extracted


# ── Emoji stripping ────────────────────────────────────────────────────────────

_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+", flags=re.UNICODE
)

def strip_emojis(text: str) -> str:
    """Remove emoji characters and collapse extra whitespace."""
    return re.sub(r" {2,}", " ", _EMOJI_RE.sub("", text)).strip()


# ── Devil's Advocate Critique & QA ──────────────────────────────────────────────

def _da_strictness_guide() -> dict:
    return {
        "formal":            "STRICT: every claim must map directly to scene_brief. No invention.",
        "sarcastic":         "MODERATE: exaggeration/irony allowed; scene setting and main action must be recognisable.",
        "humorous_tech":     "LENIENT: tech metaphors expected; flag only if the scene is completely misrepresented.",
        "humorous_non_tech": "LENIENT: everyday humor welcome; flag only if the scene is completely misrepresented.",
    }


def _da_user_payload(scene_brief: dict, captions: dict) -> dict:
    return {
        "task": (
            "Evaluate each caption against scene_brief using the strictness guide. "
            "If acceptable, set corrected_caption to the original unchanged. "
            "If a fix is needed, rewrite cleanly: plain prose, 2-3 sentences, no emojis, no labels."
        ),
        "style_strictness_guide": _da_strictness_guide(),
        "correction_rules": [
            "formal: flag any claim without direct visual evidence in scene_brief.",
            "sarcastic: flag only if the main setting/action is misrepresented.",
            "humorous_tech, humorous_non_tech: flag only if describing a completely different scene.",
            "tone_score 1-5 (5=perfect match). Correct if tone_score < 4.",
            "corrected_caption: plain text, no labels, no emojis, 2-3 sentences.",
            "First-person violation: if the caption uses 'I', 'me', 'my', 'we', or 'you' in any style, set tone_score=1 and rewrite in third-person.",
            "Fleeting-subject violation: if the caption builds its joke or main observation around a subject that appears only briefly in scene_brief (not listed as a primary subject or key action), flag it and rewrite to focus on what is dominant throughout.",
        ],
        "output_schema": {
            "<style_name>": {
                "tone_score":        "<int 1-5>",
                "factual_ok":        "<bool>",
                "issues":            ["<string or empty list>"],
                "corrected_caption": "<string: corrected text, or original if acceptable>",
            }
        },
        "scene_brief": scene_brief,
        "captions":    captions,
    }


def _build_devils_advocate_messages(scene_brief: dict, captions: dict) -> list:
    """Fireworks-style chat messages (system + user)."""
    system_prompt = (
        "You are a caption QA model. Apply per-style strictness levels. "
        "Return a corrected_caption ONLY when a genuine fix is needed. "
        "Never include emojis. Respond with a valid JSON object only — no markdown, no explanation."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": json.dumps(_da_user_payload(scene_brief, captions), ensure_ascii=False)},
    ]


def _post_devils_advocate_fireworks(messages: list, api_key: str) -> str:
    resp = requests.post(
        FIREWORKS_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type":  "application/json",
        },
        json={
            "model":       DA_MODEL_FIREWORKS,
            "messages":    messages,
            "max_tokens":  4096,
            "temperature": 0,
            "thinking":    {"type": "disabled"},
        },
        timeout=DA_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _post_devils_advocate_gemma(scene_brief: dict, captions: dict, google_api_key: str) -> str:
    """
    Same DA task, sent to Gemma 4 via Google AI Studio's Generative Language
    API instead of Fireworks. Text-only (no frames) — same as the Fireworks
    DA path, which also only ever looked at scene_brief + captions, not images.
    """
    strictness = _da_strictness_guide()
    lines = [
        "You are a caption QA model. Evaluate each caption below against the scene description.",
        "Return ONLY a valid JSON object — no markdown, no bullet points, no explanation, no emojis.",
        "",
        "SCENE DESCRIPTION:",
        json.dumps(scene_brief, ensure_ascii=False),
        "",
        "CAPTIONS TO EVALUATE:",
    ]
    for style, caption in captions.items():
        lines.append(f'  {style}: "{caption}"')
    lines += [
        "",
        "STRICTNESS RULES (apply per style):",
        f"  formal: {strictness['formal']}",
        f"  sarcastic: {strictness['sarcastic']}",
        f"  humorous_tech: {strictness['humorous_tech']}",
        f"  humorous_non_tech: {strictness['humorous_non_tech']}",
        "",
        "CORRECTION RULES:",
        "  - If a caption is acceptable, set corrected_caption to the original unchanged.",
        "  - If a genuine fix is needed, rewrite it in plain prose (2-3 sentences, no emojis, no labels).",
        "  - If the caption uses first-person ('I', 'me', 'my'), always rewrite in third-person.",
        "",
        "OUTPUT FORMAT (one entry per style):",
        '{',
        '  "formal":            {"tone_score": <1-5>, "factual_ok": <true/false>, "issues": [<strings>], "corrected_caption": "<string>"},',
        '  "sarcastic":         {"tone_score": <1-5>, "factual_ok": <true/false>, "issues": [<strings>], "corrected_caption": "<string>"},',
        '  "humorous_tech":     {"tone_score": <1-5>, "factual_ok": <true/false>, "issues": [<strings>], "corrected_caption": "<string>"},',
        '  "humorous_non_tech": {"tone_score": <1-5>, "factual_ok": <true/false>, "issues": [<strings>], "corrected_caption": "<string>"}',
        '}',
        "",
        "Output:",
    ]
    user_prompt = "\n".join(lines)

    resp = requests.post(
        f"{GEMMA_API_URL}?key={google_api_key}",
        json={
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 4096},
        },
        timeout=GEMMA_TIMEOUT_S,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _extract_devils_advocate_json_obj(text: str) -> dict:
    """Robustly extract JSON from a DA response — shared by both providers."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    depth = end = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"DA: could not parse JSON from: {text[:300]}")


def _verdicts_from_parsed(parsed: dict, captions: dict) -> dict:
    """Shared post-processing: turn a parsed {style: {...}} dict into the
    verdicts structure the rest of the pipeline expects, regardless of which
    provider produced it."""
    verdicts = {}
    for style, original in captions.items():
        raw = parsed.get(style, {}) if isinstance(parsed, dict) else {}
        if not isinstance(raw, dict):
            raw = {}

        try:
            tone = max(1, min(5, int(raw.get("tone_score", 3))))
        except (TypeError, ValueError):
            tone = 3

        factual_ok = bool(raw.get("factual_ok", True))
        issues     = raw.get("issues", [])
        if isinstance(issues, str):
            issues = [issues]

        corrected = str(raw.get("corrected_caption", "")).strip()
        if not corrected:
            corrected = original
        corrected = strip_emojis(corrected)
        corrected = re.sub(r"^caption\s*:\s*", "", corrected, flags=re.IGNORECASE).strip()

        needs_fix     = (not factual_ok) or (tone < 4)
        final_caption = corrected if (needs_fix and corrected and corrected != original) else original

        verdicts[style] = {
            "tone_score":    tone,
            "factual_ok":    factual_ok,
            "issues":        issues,
            "original":      original,
            "final_caption": final_caption,
            "was_corrected": final_caption != original,
        }
    return verdicts


def _run_da_fireworks(scene_brief: dict, captions: dict, api_key: str) -> dict:
    messages    = _build_devils_advocate_messages(scene_brief, captions)
    raw_content = _post_devils_advocate_fireworks(messages, api_key)
    raw_content = re.sub(r"^caption\s*:\s*", "", raw_content, flags=re.IGNORECASE).strip()
    parsed      = _extract_devils_advocate_json_obj(raw_content)
    return _verdicts_from_parsed(parsed, captions)


def _run_da_gemma(scene_brief: dict, captions: dict, google_api_key: str) -> dict:
    raw_content = _post_devils_advocate_gemma(scene_brief, captions, google_api_key)
    raw_content = re.sub(r"^caption\s*:\s*", "", raw_content, flags=re.IGNORECASE).strip()
    parsed      = _extract_devils_advocate_json_obj(raw_content)
    return _verdicts_from_parsed(parsed, captions)


def run_devils_advocate_pass(scene_brief: dict, captions: dict, api_key: str,
                              google_api_key: str = None, provider_order: str = None) -> dict:
    """
    Tries DA providers in the order given by `provider_order` (comma-separated,
    e.g. "fireworks,gemma" or "gemma,fireworks"), falling through to the next
    one if a provider errors. If Gemma is listed but no google_api_key is set,
    it's skipped automatically (not treated as a failure).

    Swap primary/fallback for testing via the DA_PROVIDER_ORDER env var —
    no code changes needed.
    """
    if not isinstance(scene_brief, dict):
        raise ValueError("scene_brief must be a dict")
    if not isinstance(captions, dict) or not captions:
        raise ValueError("captions must be a non-empty dict")

    order = [p.strip().lower() for p in (provider_order or DEFAULT_DA_ORDER).split(",") if p.strip()]

    last_error = None
    for provider in order:
        if provider == "fireworks":
            try:
                return _run_da_fireworks(scene_brief, captions, api_key)
            except Exception as e:
                print(f"[Warning] DA via Fireworks ({DA_MODEL_FIREWORKS}) failed: {e}", file=sys.stderr)
                last_error = e
        elif provider == "gemma":
            if not google_api_key:
                print("[Info] DA via Gemma skipped — GOOGLE_API_KEY not set.")
                continue
            try:
                return _run_da_gemma(scene_brief, captions, google_api_key)
            except Exception as e:
                print(f"[Warning] DA via Gemma ({DA_MODEL_GEMMA}) failed: {e}", file=sys.stderr)
                last_error = e
        else:
            print(f"[Warning] Unknown DA provider '{provider}' in DA_PROVIDER_ORDER — skipping.")

    # Every listed provider failed or was unavailable — raise so the caller's
    # existing except block retains the original, uncorrected captions.
    raise ValueError(f"All DA providers in order {order} failed or were unavailable. Last error: {last_error}")


# ── Stage 1: VLM grounding ─────────────────────────────────────────────────────

def build_scene_brief(fw_client: Fireworks, frame_paths: list, model: str) -> dict:
    """Send keyframes to the Fireworks VLM and return a structured scene brief dict."""
    images = [load_and_resize(p) for p in frame_paths]

    content = [{"type": "text", "text": GROUNDING_PROMPT}]
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    max_retries = 3
    for attempt in range(max_retries):
        try:
            print(f"Calling Fireworks VLM (attempt {attempt + 1}/{max_retries})...")
            response = fw_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=MAX_TOKENS,
                temperature=0,
                timeout=REQUEST_TIMEOUT_S,
            )
            raw_text = response.choices[0].message.content.strip()

            parsed = try_parse_json(raw_text)
            if parsed:
                normalized = deep_extract_fields(parsed, REQUIRED_FIELDS)
                for f in REQUIRED_FIELDS:
                    if f not in normalized and f in parsed:
                        normalized[f] = parsed[f]
                parsed = normalized

            if parsed and parsed.get("setting"):
                return parsed

            print(f"[Warning] Grounding incomplete. Raw (first 300): {raw_text[:300]}")
        except Exception as e:
            print(f"[Error] Fireworks API call failed: {e}", file=sys.stderr)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise

    raise ValueError("Failed to obtain a valid scene brief from Fireworks VLM after all retries.")


# ── Stage 2: Caption generation ────────────────────────────────────────────────

def strip_thinking(text: str) -> str:
    """Extract the final clean caption from a response that may contain reasoning."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    quoted = re.findall(r'"([^"]{40,})"', text)
    for q in reversed(quoted):
        q = q.strip()
        if q and q[-1] in '.!?':
            return q

    thinking_starters = (
        "thinking", "let me", "okay", "alright", "step", "analyze",
        "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.",
        "*", "-", "#", "draft", "brainstorm", "note:",
        "perfect", "looks ", "looks good", "meets ", "done.", "great.",
        "excellent", "final", "check:", "sentence ", "output:",
        "now ", "this ", "i've", "i have", "above", "here ",
    )

    def _is_reasoning(line: str) -> bool:
        l = line.strip().lower()
        if re.match(r'^\d+[.)]\.?\s', l):
            return True
        if re.search(r'[?:] (yes|no)\.?$', l):
            return True
        if '->' in line:
            return True
        return any(l.startswith(s) for s in thinking_starters)

    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]

    if not paragraphs:
        return ""

    first_line = paragraphs[0].splitlines()[0].strip()
    if not _is_reasoning(first_line) and not paragraphs[0].endswith(':'):
        candidate = paragraphs[0].strip('"\'  ')
        if len(candidate) >= 30 and candidate[-1] in '.!?"':
            return candidate

    for para in reversed(paragraphs):
        first = para.splitlines()[0].strip()
        if _is_reasoning(first):
            continue
        if para.endswith(':'):
            continue
        para = para.strip('"\'  ')
        if len(para) >= 30 and para[-1] in '.!?':
            return para

    return paragraphs[-1].strip('"\' ')


def generate_caption(api_key: str, caption_model: str, description: str, style_key: str, jokeability: str) -> str:
    """Generate a styled caption via Fireworks REST API (thinking disabled)."""
    style_prompt = STYLE_PROMPTS.get(style_key)
    if not style_prompt:
        raise ValueError(f"Unknown style: {style_key}")

    variety_note = (
        f" This video has a jokeability rating of '{jokeability}'."
        if jokeability != "medium" else ""
    )

    prompt = (
        f"{style_prompt}\n\n"
        f"Video scene:\n{description}\n\n"
        f"Write a caption of 2-3 sentences.{variety_note} "
        f"IMPORTANT: Base the caption on the DOMINANT subjects and actions that are present "
        f"throughout most of the video — do NOT build the joke or observation around any subject "
        f"that appears only briefly or in the background. "
        f"Write in third-person only — never use 'I', 'me', 'my', 'we', or 'you'. "
        f"Do not include any emojis. "
        f"Never mention computer vision, models, detection, or uncertainty.\n\n"
        f"Caption:"
    )

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                "https://api.fireworks.ai/inference/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": caption_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1500,
                    "temperature": 0.7,
                    "thinking": {"type": "disabled"},
                },
                timeout=REQUEST_TIMEOUT_S,
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            raw = re.sub(r'^caption\s*:\s*', '', raw, flags=re.IGNORECASE)
            caption_output = strip_thinking(raw)
            caption_output = strip_emojis(caption_output)
            if caption_output:
                return caption_output
        except Exception as e:
            print(f"[Warning] Fireworks captioning failed (attempt {attempt + 1}/{max_retries}): {e}", file=sys.stderr)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise

    raise ValueError(f"Failed to generate caption for style: {style_key}")


# ── Task orchestration ─────────────────────────────────────────────────────────

def process_task(task: dict, fw_client: Fireworks, vlm_model: str, caption_model: str,
                  api_key: str, google_api_key: str, da_provider_order: str) -> dict:
    """Process a single task end-to-end. Designed to run safely in its own thread."""
    task_id   = task.get("task_id")
    video_url = task.get("video_url")
    styles    = task.get("styles", ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"])

    print(f"\n--- Task: {task_id} ---")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        if video_url.startswith(("http://", "https://")):
            video_local_path = temp_path / f"video_{task_id}.mp4"
            download_clip(video_url, video_local_path)
        else:
            video_local_path = Path(video_url)
            if not video_local_path.exists():
                raise FileNotFoundError(f"Local video not found: {video_local_path}")

        duration   = get_duration_seconds(str(video_local_path))
        max_frames = int(min(6, max(4, round(duration / 20))))

        frame_dir   = temp_path / "frames"
        frame_paths = extract_keyframes(str(video_local_path), frame_dir, max_frames)

        if not frame_paths:
            raise ValueError(f"No keyframes extracted for task {task_id}")

        print(f"[{task_id}] {len(frame_paths)} keyframes extracted (duration={duration:.1f}s).")

        brief       = build_scene_brief(fw_client, frame_paths, vlm_model)
        jokeability = brief.get("jokeability", "medium")
        print(f"[{task_id}] Setting: {brief.get('setting')} | jokeability={jokeability}")

        description = (
            f"Setting: {brief.get('setting', 'Unknown setting')}\n"
            f"Subjects: {', '.join(brief.get('subjects', []))}\n"
            f"Key actions occurring: {'; '.join(brief.get('key_actions', []))}\n"
            f"Vibe / Mood markers: {', '.join(brief.get('mood_cues', []))}"
        )

        captions = {}
        for style in styles:
            print(f"[{task_id}] Captioning: {style}...")
            captions[style] = generate_caption(api_key, caption_model, description, style, jokeability)

        try:
            print(f"[{task_id}] Running Devil's Advocate QA (order: {da_provider_order})...")
            verdicts = run_devils_advocate_pass(
                scene_brief=brief, captions=captions, api_key=api_key,
                google_api_key=google_api_key, provider_order=da_provider_order,
            )
            for style, v in verdicts.items():
                final = v.get("final_caption", captions.get(style))
                if v.get("was_corrected"):
                    print(f"[{task_id}] DA corrected '{style}' (tone={v['tone_score']}, factual_ok={v['factual_ok']})")
                    print(f"  Before : {captions[style][:120]}")
                    print(f"  After  : {final[:120]}")
                captions[style] = final
            print(f"[{task_id}] DA pass complete.")
        except Exception as qa_err:
            print(f"[{task_id}] [Warning] DA QA failed on all providers: {qa_err}. Retaining original captions.", file=sys.stderr)

        captions = {s: strip_emojis(c) for s, c in captions.items()}

    return {"task_id": task_id, "captions": captions}


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    import concurrent.futures

    print("=" * 60)
    print("AMD Hackathon — Track 2: Video Captioning Agent")
    print("=" * 60)

    for env_candidate in [Path("/app/.env"), Path(".env")]:
        if env_candidate.exists():
            print(f"Loading env from {env_candidate}...")
            for line in env_candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
            break

    input_file  = Path("/input/tasks.json")
    output_file = Path("/output/results.json")
    if not input_file.exists():
        print(f"[Info] /input/tasks.json not found — trying ./input/tasks.json (dev mode).")
        input_file  = Path("./input/tasks.json")
        output_file = Path("./output/results.json")

    if not input_file.exists():
        print("[Fatal] tasks.json not found at /input/tasks.json or ./input/tasks.json", file=sys.stderr)
        sys.exit(1)

    with open(input_file) as f:
        tasks = json.load(f)

    print(f"Loaded {len(tasks)} task(s). Max parallel workers: {MAX_WORKERS}")

    vlm_key = os.environ.get("VLM_API_KEY")
    if not vlm_key:
        print("[Fatal] VLM_API_KEY is not set!", file=sys.stderr)
        sys.exit(1)

    # Optional — Gemma DA fallback only activates if this is set.
    google_key = os.environ.get("GOOGLE_API_KEY")

    vlm_model         = os.environ.get("VLM_MODEL_SLUG", DEFAULT_VLM_MODEL)
    caption_model     = os.environ.get("CAPTION_MODEL",  DEFAULT_CAPTION_MODEL)
    da_provider_order = os.environ.get("DA_PROVIDER_ORDER", DEFAULT_DA_ORDER)

    print(f"VLM model       : {vlm_model}")
    print(f"Caption model   : {caption_model}")
    print(f"DA order        : {da_provider_order}")
    print(f"Gemma available : {'yes' if google_key else 'no (GOOGLE_API_KEY not set)'}")

    def make_clients():
        return Fireworks(api_key=vlm_key)

    results_map: dict = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(
                process_task, task, make_clients(), vlm_model, caption_model,
                vlm_key, google_key, da_provider_order,
            ): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(future_to_task):
            orig_task = future_to_task[future]
            task_id   = orig_task.get("task_id")
            try:
                result = future.result()
                results_map[task_id] = result
                print(f"[{task_id}] ✅ Done.")
            except Exception as e:
                print(f"[{task_id}] ❌ Failed: {e}", file=sys.stderr)
                results_map[task_id] = {
                    "task_id": task_id,
                    "captions": {
                        style: f"ERROR: {e}"
                        for style in orig_task.get("styles", ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"])
                    },
                }

    results = [results_map[t["task_id"]] for t in tasks if t["task_id"] in results_map]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Wrote {len(results)} result(s) to {output_file}")
    print("Agent finished successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[Fatal] Agent crashed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)