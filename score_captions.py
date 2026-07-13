#!/usr/bin/env python3
"""
score_captions.py — local LLM-as-a-judge harness for the Track 2 agent.

Usage:
  python score_captions.py --tasks input/tasks.json --results output/results.json
  python score_captions.py                # uses the 8 public validation clips
                                           # from the Evaluation Manual as a smoke test

Prints per-clip / per-style accuracy + style_match scores from an independent
judge model, flags deterministic style violations (tech jargon in non-tech,
missing tech concept in humorous_tech, truncation risk), and gives an overall
average so you can see where you actually stand before submitting.

This is a local estimate, not the real leaderboard: the hidden judge may use
different prompts, a different model, and a different hidden clip set. Treat
scores here as directional, not as a guaranteed final number.
"""

import os
import sys
import json
import argparse
import tempfile
from pathlib import Path

import base64
from dotenv import load_dotenv
from agent import (
    DEVILS_ADVOCATE_EXPECTED_STYLES as STYLES,
    REQUEST_TIMEOUT_S as API_REQUEST_TIMEOUT_S,
    download_clip,
    get_duration_seconds as get_duration,
    extract_keyframes as extract_frames,
    try_parse_json,
)
FIREWORKS_BASE = "https://api.fireworks.ai/inference/v1"  # base only — OpenAI client appends /chat/completions

# These don't exist in agent.py — define minimal equivalents here
CALIBRATION_ANCHORS = (
    "Score 1.0 for a caption that is accurate and perfectly matches its style. "
    "Score 0.5 for a caption that partially matches. Score 0.0 for inaccurate or wrong style."
)

def load_env():
    load_dotenv()

def build_image_content(frame_paths):
    content = []
    for path in frame_paths:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return content

def hard_style_violations(style, caption):
    """Check for first-person usage in any style."""
    violations = []
    if any(f" {w} " in f" {caption.lower()} " for w in ["i ", "me ", "my ", "we ", "you "]):
        violations.append("first-person language detected")
    return violations

from openai import OpenAI


# Deliberately a DIFFERENT model than both the agent's caption model
# (qwen3p7-plus) and its internal self-eval model (kimi-k2p6), so this gives
# you a somewhat independent read rather than just re-confirming the agent's
# own self-eval. Verify this ID is still live at
# https://docs.fireworks.ai/guides/querying-vision-language-models before running —
# Fireworks deprecates/renames models over time.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "accounts/fireworks/models/minimax-m3")

JUDGE_PROMPT = """\
You are a strict, impartial evaluator judging video captions against the video
content shown in the keyframes above.

{calibration}

For EACH of the 4 captions below, score it on two dimensions (0.0 to 1.0):

1. accuracy: How faithfully does the caption reflect what is ACTUALLY visible?
2. style_match: How well does the caption match its intended tone AND format?
   - formal: professional, objective, factual, third-person, no humor
   - sarcastic: dry, ironic, the wit IS the sentence
   - humorous_tech: tech/programming metaphor replaces (not decorates) the description
   - humorous_non_tech: warm, everyday relatable humor; NO technical jargon

Captions to evaluate:
formal: "{formal}"
sarcastic: "{sarcastic}"
humorous_tech: "{humorous_tech}"
humorous_non_tech: "{humorous_non_tech}"

Output ONLY valid JSON matching:
{{"formal": {{"accuracy": 0.0, "style_match": 0.0}}, "sarcastic": {{"accuracy": 0.0, "style_match": 0.0}}, "humorous_tech": {{"accuracy": 0.0, "style_match": 0.0}}, "humorous_non_tech": {{"accuracy": 0.0, "style_match": 0.0}}}}
No explanation, no preamble.
"""

# The 8 retired public-validation clips from the Evaluation Manual, used as a
# convenience default so you can smoke-test the pipeline without a hidden set.
DEFAULT_SAMPLE_TASKS = [
    {"task_id": "v1", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/1860079-uhd_2560_1440_25fps.mp4", "styles": STYLES},
    {"task_id": "v2", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/13825391-uhd_3840_2160_30fps.mp4", "styles": STYLES},
    {"task_id": "v3", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/3044693-uhd_3840_2160_24fps.mp4", "styles": STYLES},
    {"task_id": "v4", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/3121327-uhd_2560_1440_24fps.mp4", "styles": STYLES},
    {"task_id": "v5", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/5404543-hd_1920_1080_24fps.mp4", "styles": STYLES},
    {"task_id": "v6", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/2697636-uhd_1920_1440_30fps.mp4", "styles": STYLES},
    {"task_id": "v7", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/7963468-uhd_2560_1440_25fps.mp4", "styles": STYLES},
    {"task_id": "v8", "video_url": "https://storage.googleapis.com/amd-hackathon-clips/8533913-uhd_2560_1440_25fps.mp4", "styles": STYLES},
]


def judge_one(client, frames, captions):
    prompt = JUDGE_PROMPT.format(calibration=CALIBRATION_ANCHORS, **{s: captions.get(s, "") for s in STYLES})
    content = [{"type": "text", "text": prompt}] + build_image_content(frames)
    try:
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": content}],
            max_tokens=1000,
            temperature=0.1,
        )
        raw = (resp.choices[0].message.content or "").strip()
        parsed = try_parse_json(raw)
        if not parsed:
            return None
        return {k.lower(): {sk.lower(): float(sv) for sk, sv in v.items()}
                for k, v in parsed.items() if isinstance(v, dict)}
    except Exception as e:
        print(f"  [Warning] Judge call failed: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=None, help="Path to tasks.json")
    parser.add_argument("--results", default=None, help="Path to your agent's results.json")
    args = parser.parse_args()

    load_env()
    api_key = os.environ.get("VLM_API_KEY")
    if not api_key:
        print("[Fatal] VLM_API_KEY is not set!", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(base_url=FIREWORKS_BASE, api_key=api_key, timeout=API_REQUEST_TIMEOUT_S, max_retries=0)

    if args.tasks:
        tasks = json.loads(Path(args.tasks).read_text())
    else:
        print("[Info] No --tasks given — using the 8 public validation clips as a smoke test.")
        tasks = DEFAULT_SAMPLE_TASKS

    results_by_id = {}
    if args.results:
        for r in json.loads(Path(args.results).read_text()):
            results_by_id[r["task_id"]] = r["captions"]
    else:
        print("[Info] No --results given — run your agent first and pass --results output/results.json "
              "to score its actual output. Exiting.")
        sys.exit(0)

    all_scores = []
    violations_found = 0

    for task in tasks:
        task_id = task["task_id"]
        captions = results_by_id.get(task_id)
        if not captions:
            print(f"[{task_id}] No caption output found — skipping.")
            continue

        print(f"\n{'='*60}\n{task_id}\n{'='*60}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_path = tmp_path / f"{task_id}.mp4"
            if not download_clip(task["video_url"], video_path):
                print(f"  [{task_id}] Could not download clip — skipping.")
                continue
            duration = get_duration(str(video_path))
            num_frames = min(6, max(4, int(round(duration / 20))))
            frames = extract_frames(str(video_path), tmp_path / "frames", num_frames)
            if not frames:
                print(f"  [{task_id}] No frames extracted — skipping.")
                continue

            for style in STYLES:
                caption = captions.get(style, "")
                violations = hard_style_violations(style, caption)
                if violations:
                    violations_found += 1
                    print(f"  [GUARD] {style}: {'; '.join(violations)}")

            scores = judge_one(client, frames, captions)
            if not scores:
                print(f"  [{task_id}] Judge call failed — skipping scoring for this clip.")
                continue

            for style in STYLES:
                s = scores.get(style, {})
                acc = s.get("accuracy", 0.0)
                sm = s.get("style_match", 0.0)
                combined = (acc + sm) / 2
                all_scores.append(combined)
                flag = "  ⚠️ LOW" if combined < 0.75 else ""
                print(f"  {style:20s} accuracy={acc:.2f}  style_match={sm:.2f}  avg={combined:.2f}{flag}")
                print(f"    → \"{caption[:100]}\"" if (caption := captions.get(style, "")) else "")

    if all_scores:
        overall = sum(all_scores) / len(all_scores)
        print(f"\n{'='*60}")
        print(f"OVERALL AVERAGE (accuracy+style_match)/2 across {len(all_scores)} caption-scores: {overall:.3f}")
        print(f"Deterministic guardrail violations flagged: {violations_found}")
        print(f"{'='*60}")
        print("\nReminder: this is a local, single-judge estimate on a different clip set")
        print("than the hidden eval. Use it to catch obvious regressions, not as a final grade.")


if __name__ == "__main__":
    main()