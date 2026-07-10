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
from urllib import error, request
from typing import Any, Dict, Iterable

# ── Constants ──────────────────────────────────────────────────────────────────
GROUNDING_PROMPT = """You are a factual visual grounding system. You will be shown a sequence of \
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

Respond with the JSON object only.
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
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'The pigeon surveys its kingdom of one park bench with the confidence of a landlord.'"
    ),
    "humorous_tech": (
        "Write a funny caption using technology/programming references or metaphors. "
        "Example of this WRITING STYLE only (unrelated content — do not reuse or "
        "reference this sentence, it exists only to show you the tone): "
        "'404: graceful landing not found.'"
    ),
    "humorous_non_tech": (
        "Write a funny, everyday-humor caption — no technical jargon, relatable and "
        "light-hearted. "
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

# Default fallbacks (override via environment variables)
DEFAULT_VLM_MODEL     = "accounts/fireworks/models/qwen3p7-plus"  # vision — grounding stage
DEFAULT_CAPTION_MODEL = "accounts/fireworks/models/qwen3p7-plus"  # text — caption stage (thinking disabled)

# Devil's Advocate configuration constants
DEVILS_ADVOCATE_API_KEY_OVERRIDE = ""
DEFAULT_DEVILS_ADVOCATE_MODEL = os.getenv(
    "DEVILS_ADVOCATE_MODEL",
    os.getenv("QA_MODEL_SLUG", "llama-3.3-70b-versatile"),
)
DEFAULT_DEVILS_ADVOCATE_BASE_URL = os.getenv(
    "DEVILS_ADVOCATE_BASE_URL",
    os.getenv("QA_MODEL_BASE_URL", "https://api.groq.com/openai/v1"),
)
DEFAULT_DEVILS_ADVOCATE_TIMEOUT = int(os.getenv("DEVILS_ADVOCATE_TIMEOUT_SECONDS", "30"))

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
    out_dir.mkdir(parents=True, exist_ok=True)
    output_pattern = str(out_dir / "frame_%03d.jpg")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vf", f"fps={max_frames / 6:.2f}",
        output_pattern
    ]
    print(f"FFMPEG: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[Error] FFMPEG failed: {result.stderr}", file=sys.stderr)
        return []
    frames = sorted(out_dir.glob("frame_*.jpg"))
    frame_paths = dedup_frames([str(f) for f in frames])
    return frame_paths[:max_frames]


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

    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Strip markdown fences
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].split("```")[0].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 3. Find the outermost JSON object (handles preamble text)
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


# ── Devil's Advocate Critique & QA ─────────────────────────────────────────────

def _get_devils_advocate_api_key() -> str:
    key = DEVILS_ADVOCATE_API_KEY_OVERRIDE.strip() or os.getenv("DEVILS_ADVOCATE_API_KEY", "").strip()
    if not key:
        key = os.getenv("QA_MODEL_API_KEY", "").strip()
    if not key:
        key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        # Secondary fallback for OpenAI-compatible setups that use OPENAI_API_KEY.
        key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Missing API key. Set one of DEVILS_ADVOCATE_API_KEY, QA_MODEL_API_KEY, "
            "GROQ_API_KEY, or OPENAI_API_KEY."
        )
    return key


def _build_devils_advocate_messages(scene_brief: dict, captions: dict) -> list:
    schema = {
        "style_name": {
            "unsupported_claims": ["..."],
            "tone_score": 1,
            "issues": ["..."],
            "factual_ok": True,
            "corrected_caption": "<string: corrected caption if factual_ok is false or tone_score < 4, otherwise the original caption>"
        }
    }
    system_prompt = (
        "You are a strict caption QA and correction model. Compare captions against scene_brief only. "
        "Do not infer unseen facts. Respond with JSON only, no markdown."
    )
    user_prompt = {
        "task": "Critique and correct each style caption for factual grounding, subject inclusion, and tone match.",
        "rules": [
            "For each style, check if all key subjects mentioned in scene_brief['subjects'] are present or referenced in the caption.",
            "List any unsupported claims from the caption relative to scene_brief.",
            "Set factual_ok=false if any unsupported claim exists or if key subjects from scene_brief are missing.",
            "Assign tone_score as integer 1-5 based on style match.",
            "Add a concise issues list. Use empty list when clean.",
            "Do not include any emojis in the corrected caption under any circumstances.",
            "If factual_ok is false or tone_score < 4, write a corrected version of the caption in 'corrected_caption' "
            "that fixes the issues, includes the required subjects, and strictly adheres to the requested style and tone. "
            "If the caption is correct and has tone_score >= 4, set 'corrected_caption' to the original caption.",
            "Return one JSON object keyed by style names.",
        ],
        "required_styles": list(captions.keys()),
        "output_schema_example": schema,
        "scene_brief": scene_brief,
        "captions": captions,
    }
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=True)},
    ]


def _post_devils_advocate_chat_completion(messages: list, model: str, base_url: str, api_key: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    def _send(raw_payload: dict) -> dict:
        body = json.dumps(raw_payload).encode("utf-8")
        req = request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            },
        )
        with request.urlopen(req, timeout=DEFAULT_DEVILS_ADVOCATE_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        response_data = _send(payload)
    except error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")
        maybe_response_format_issue = (
            exc.code in (400, 422) and "response_format" in details.lower()
        )
        if maybe_response_format_issue:
            retry_payload = dict(payload)
            retry_payload.pop("response_format", None)
            try:
                response_data = _send(retry_payload)
            except error.HTTPError as retry_exc:
                retry_details = retry_exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Devil's Advocate API HTTP {retry_exc.code}: {retry_details}"
                ) from retry_exc
            except error.URLError as retry_exc:
                raise RuntimeError(f"Devil's Advocate API connection error: {retry_exc}") from retry_exc
        else:
            raise RuntimeError(f"Devil's Advocate API HTTP {exc.code}: {details}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Devil's Advocate API connection error: {exc}") from exc

    try:
        return response_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected API response shape: {response_data}") from exc


def _extract_devils_advocate_json_obj(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise ValueError("Model response did not contain JSON object.")

    depth = 0
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        raise ValueError("Could not find balanced JSON object in model response.")
    return json.loads(text[start : end + 1])


def _devils_advocate_as_string_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, (dict, bytes, bytearray)):
        out = []
        for item in value:
            if item is None:
                continue
            out.append(str(item))
        return out
    return [str(value)]


def _normalize_devils_advocate_verdict(style: str, raw_style: Any, original_caption: str) -> dict:
    raw_style = raw_style if isinstance(raw_style, dict) else {}
    unsupported_claims = _devils_advocate_as_string_list(raw_style.get("unsupported_claims"))
    issues = _devils_advocate_as_string_list(raw_style.get("issues"))

    tone_raw = raw_style.get("tone_score", 1)
    try:
        tone_score = int(tone_raw)
    except (TypeError, ValueError):
        tone_score = 1
    tone_score = min(5, max(1, tone_score))

    factual_ok = bool(raw_style.get("factual_ok", len(unsupported_claims) == 0))
    if unsupported_claims:
        factual_ok = False

    needs_regeneration = (not factual_ok) or tone_score < 4

    corrected_caption = raw_style.get("corrected_caption", "").strip()
    if not corrected_caption:
        corrected_caption = original_caption

    return {
        "style": style,
        "factual_ok": factual_ok,
        "tone_score": tone_score,
        "issues": issues,
        "unsupported_claims": unsupported_claims,
        "needs_regeneration": needs_regeneration,
        "corrected_caption": corrected_caption
    }


def run_devils_advocate_pass(scene_brief: dict, captions: dict, model_client=None) -> dict:
    """Critique all captions against the brief in one call; return per-style verdicts."""
    if not isinstance(scene_brief, dict):
        raise ValueError("scene_brief must be a dict")
    if not isinstance(captions, dict) or not captions:
        raise ValueError("captions must be a non-empty dict")

    messages = _build_devils_advocate_messages(scene_brief=scene_brief, captions=captions)

    if model_client is None:
        content = _post_devils_advocate_chat_completion(
            messages=messages,
            model=DEFAULT_DEVILS_ADVOCATE_MODEL,
            base_url=DEFAULT_DEVILS_ADVOCATE_BASE_URL,
            api_key=_get_devils_advocate_api_key(),
        )
    else:
        if not callable(model_client):
            raise TypeError("model_client must be callable or None")
        content = model_client(messages=messages, model=DEFAULT_DEVILS_ADVOCATE_MODEL)
        if not isinstance(content, str):
            content = json.dumps(content)

    parsed = _extract_devils_advocate_json_obj(content)

    styles = list(captions.keys())
    for required in DEVILS_ADVOCATE_EXPECTED_STYLES:
        if required in captions and required not in styles:
            styles.append(required)

    verdicts = {}
    for style in styles:
        verdicts[style] = _normalize_devils_advocate_verdict(style=style, raw_style=parsed.get(style), original_caption=captions.get(style, ""))

    flagged_styles = [s for s, v in verdicts.items() if v["needs_regeneration"]]
    return {
        "verdicts": verdicts,
        "flagged_styles": flagged_styles,
        "raw_model_output": parsed,
        "model": DEFAULT_DEVILS_ADVOCATE_MODEL,
    }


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
                request_timeout=REQUEST_TIMEOUT_S,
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
    # Remove explicit <think>...</think> blocks
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    thinking_starters = (
        "thinking", "let me", "okay", "alright", "step", "analyze",
        "1.", "2.", "3.", "*", "-", "#", "draft", "brainstorm", "note:",
    )

    # Split into paragraphs (double newline) — captions are usually one paragraph
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]

    if not paragraphs:
        return ""

    # If the first paragraph looks like clean prose, return it
    first_line = paragraphs[0].splitlines()[0].strip().lower()
    if not any(first_line.startswith(s) for s in thinking_starters):
        return paragraphs[0].strip('"\' ')

    # Otherwise find the last paragraph that looks like a complete caption
    for para in reversed(paragraphs):
        first = para.splitlines()[0].strip().lower()
        # Skip paragraphs that look like reasoning/notes
        if any(first.startswith(s) for s in thinking_starters):
            continue
        if para.endswith(':'):
            continue
        if len(para) >= 20:
            return para.strip('"\' ')

    # Fallback: last paragraph regardless
    return paragraphs[-1].strip('"\' ')


def generate_caption(api_key: str, caption_model: str, description: str, style_key: str, jokeability: str, feedback: str = None) -> str:
    """Generate a styled caption via Fireworks REST API (thinking disabled)."""
    style_prompt = STYLE_PROMPTS.get(style_key)
    if not style_prompt:
        raise ValueError(f"Unknown style: {style_key}")

    variety_note = (
        f" (Note: This video has a jokeability rating of '{jokeability}')"
        if jokeability != "medium" else ""
    )

    feedback_note = ""
    if feedback:
        feedback_note = (
            f"\n\n[Critique Feedback on previous attempt]:\n{feedback}\n"
            f"Please revise the caption to correct these specific issues. Ensure that you do not "
            f"make unsupported claims not grounded in the video scene, and align strictly with "
            f"the requested style."
        )

    prompt = (
        f"{style_prompt}\n\n"
        f"Video scene:\n{description}\n\n"
        f"Write a caption of 2-3 sentences as if you personally watched it. "
        f"Do not include any emojis in the caption. "
        f"Never mention computer vision, models, detection, or uncertainty.{variety_note}{feedback_note}\n\n"
        f"Caption:"
    )

    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Pass thinking:disabled directly in the JSON body via raw HTTP.
            # The Fireworks Python SDK wraps it as extra_body which the server rejects.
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
            # Strip "Caption:" prefix if the model echoed our prompt suffix
            raw = re.sub(r'^caption\s*:\s*', '', raw, flags=re.IGNORECASE)
            caption_output = strip_thinking(raw)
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

def process_task(task: dict, fw_client: Fireworks, vlm_model: str, caption_model: str, api_key: str) -> dict:
    """Process a single task end-to-end. Designed to run safely in its own thread."""
    task_id   = task.get("task_id")
    video_url = task.get("video_url")
    styles    = task.get("styles", ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"])

    print(f"\n--- Task: {task_id} ---")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # Download or resolve video file
        if video_url.startswith(("http://", "https://")):
            video_local_path = temp_path / f"video_{task_id}.mp4"
            download_clip(video_url, video_local_path)
        else:
            video_local_path = Path(video_url)
            if not video_local_path.exists():
                raise FileNotFoundError(f"Local video not found: {video_local_path}")

        # Extract keyframes
        duration   = get_duration_seconds(str(video_local_path))
        max_frames = int(min(6, max(4, round(duration / 20))))

        frame_dir   = temp_path / "frames"
        frame_paths = extract_keyframes(str(video_local_path), frame_dir, max_frames)

        if not frame_paths:
            raise ValueError(f"No keyframes extracted for task {task_id}")

        print(f"[{task_id}] {len(frame_paths)} keyframes extracted (duration={duration:.1f}s).")

        # Stage 1 — VLM grounding
        brief       = build_scene_brief(fw_client, frame_paths, vlm_model)
        jokeability = brief.get("jokeability", "medium")
        print(f"[{task_id}] Setting: {brief.get('setting')} | jokeability={jokeability}")

        # Build structured description for Stage 2
        description = (
            f"Setting: {brief.get('setting', 'Unknown setting')}\n"
            f"Subjects: {', '.join(brief.get('subjects', []))}\n"
            f"Key actions occurring: {'; '.join(brief.get('key_actions', []))}\n"
            f"Vibe / Mood markers: {', '.join(brief.get('mood_cues', []))}"
        )

        # Stage 2 — Generate captions for each requested style
        captions = {}
        for style in styles:
            print(f"[{task_id}] Captioning: {style}...")
            captions[style] = generate_caption(api_key, caption_model, description, style, jokeability)

        # Stage 3 — Devil's Advocate QA check and correction
        try:
            print(f"[{task_id}] Running Devil's Advocate QA critique and correction...")
            da_result = run_devils_advocate_pass(scene_brief=brief, captions=captions)
            verdicts = da_result.get("verdicts", {})

            for style in styles:
                verdict = verdicts.get(style, {})
                if verdict:
                    corrected = verdict.get("corrected_caption")
                    if corrected and corrected.strip() and corrected != captions.get(style):
                        print(f"[{task_id}] Devil's Advocate corrected style '{style}':")
                        print(f"  Old: {captions.get(style)}")
                        print(f"  New: {corrected}")
                        captions[style] = corrected
            print(f"[{task_id}] Devil's Advocate pass and correction step completed.")
        except Exception as qa_err:
            print(f"[{task_id}] [Warning] Devil's Advocate QA check failed: {qa_err}. Retaining original captions.", file=sys.stderr)

    return {"task_id": task_id, "captions": captions}


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    import concurrent.futures

    print("=" * 60)
    print("AMD Hackathon — Track 2: Video Captioning Agent")
    print("=" * 60)

    # Load .env if baked into the image or mounted (local dev convenience)
    for env_candidate in [Path("/app/.env"), Path(".env")]:
        if env_candidate.exists():
            print(f"Loading env from {env_candidate}...")
            for line in env_candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                # setdefault: don't override vars already set via docker -e
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
            break

    # Resolve I/O paths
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

    # Validate required credentials
    vlm_key = os.environ.get("VLM_API_KEY")
    if not vlm_key:
        print("[Fatal] VLM_API_KEY is not set!", file=sys.stderr)
        sys.exit(1)

    vlm_model     = os.environ.get("VLM_MODEL_SLUG", DEFAULT_VLM_MODEL)
    caption_model = os.environ.get("CAPTION_MODEL",  DEFAULT_CAPTION_MODEL)

    print(f"VLM model     : {vlm_model}")
    print(f"Caption model : {caption_model}")

    def make_clients():
        """Each thread gets its own Fireworks client (not thread-safe to share)."""
        return Fireworks(api_key=vlm_key)

    # ── Parallel execution ──────────────────────────────────────────────────────
    results_map: dict = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(process_task, task, make_clients(), vlm_model, caption_model, vlm_key): task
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
                # Graceful degradation: include error message so JSON stays valid
                results_map[task_id] = {
                    "task_id": task_id,
                    "captions": {
                        style: f"ERROR: {e}"
                        for style in orig_task.get("styles", ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"])
                    },
                }

    # Write output in the original task order
    results = [results_map[t["task_id"]] for t in tasks if t["task_id"] in results_map]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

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
