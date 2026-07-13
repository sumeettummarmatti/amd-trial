import time
import re
import random
import logging
import tempfile
import sys
import os
import json
import base64

from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeoutError

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import cv2
from dotenv import load_dotenv

load_dotenv()



# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_KEY = os.getenv("FIREWORKS_API_KEY")
if not API_KEY:
    print("FATAL: FIREWORKS_API_KEY is not set in environment or .env file.")
    sys.exit(1)

API_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
VISION_MODEL = os.getenv("VISION_MODEL", "accounts/fireworks/models/minimax-m3")

NUM_FRAMES = int(os.getenv("NUM_FRAMES", "24"))
FRAME_SIZE = (640, 360)
JPEG_QUALITY = 78
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "5"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "45"))

# Hard ceiling on the whole run, well under the participant guide's 10-minute
# limit, leaving room to write results.json before exit.
HARD_RUNTIME_LIMIT_S = 600
SHUTDOWN_BUFFER_S     = 20
TASK_WORK_BUDGET_S    = HARD_RUNTIME_LIMIT_S - SHUTDOWN_BUFFER_S

DEFAULT_STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]

STYLE_GUIDE = {
    "formal": (
        "Professional, objective, factual tone. Third-person, precise nouns, "
        "no jokes, no opinions. Describe setting, subjects, and actions the "
        "way a museum placard or news caption would."
    ),
    "sarcastic": (
        "Dry, ironic, lightly mocking wit — but still clearly describing what "
        "is actually happening in the video. The irony should come from *how* "
        "it's said, not from inventing unrelated content. Land it in one "
        "concise line rather than a long build-up."
    ),
    "humorous_tech": (
        "Genuinely funny, weaving in specific technology, programming, or "
        "engineering references (e.g. threading, APIs, rendering, bugs) as "
        "the source of the joke — not just funny in general."
    ),
    "humorous_non_tech": (
        "Genuinely funny, everyday relatable humor with zero technical "
        "jargon — the kind of joke a non-technical friend would find funny."
    ),
}

DOWNLOAD_SESSION = requests.Session()
_retry = Retry(total=2, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
_adapter = HTTPAdapter(max_retries=_retry, pool_connections=20, pool_maxsize=20)
DOWNLOAD_SESSION.mount("https://", _adapter)
DOWNLOAD_SESSION.mount("http://", _adapter)


def clean_json_string(text):
    text = text.strip()
    text = re.sub(r'^```json\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^```\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


def extract_json_object(text):
    text = clean_json_string(text)
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response")
    return text[start:end + 1]


def call_fireworks(payload, timeout):
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    response = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data.get("choices", [{}])[0].get("message", {}).get("content", "")


def _encode_frame(frame):
    frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return None
    return base64.b64encode(buffer).decode('utf-8')


def _download_video(video_url, task_id):
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        with DOWNLOAD_SESSION.get(video_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        return tmp_path
    except Exception as e:
        print(f"Task {task_id}: download failed: {e}")
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        return None


def _extract_from_capture(cap, num_frames):
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if total > 0:
        interval = max(1, total // num_frames)
        targets = {i * interval for i in range(num_frames)}
        idx = 0
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in targets:
                enc = _encode_frame(frame)
                if enc:
                    frames.append(enc)
            idx += 1
    else:
        assumed_total = 30 * 90
        interval = max(1, assumed_total // num_frames)
        idx = 0
        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % interval == 0:
                enc = _encode_frame(frame)
                if enc:
                    frames.append(enc)
            idx += 1
    return frames


def extract_frames(video_url, num_frames, task_id):
    tmp_path = None
    frames = []

    cap = cv2.VideoCapture(video_url)
    if cap.isOpened():
        try:
            frames = _extract_from_capture(cap, num_frames)
        finally:
            cap.release()

    if len(frames) < max(4, num_frames // 3):
        print(f"Task {task_id}: direct stream insufficient, downloading instead.")
        tmp_path = _download_video(video_url, task_id)
        if tmp_path:
            cap2 = cv2.VideoCapture(tmp_path)
            if cap2.isOpened():
                try:
                    frames2 = _extract_from_capture(cap2, num_frames)
                    if len(frames2) > len(frames):
                        frames = frames2
                finally:
                    cap2.release()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return frames


def _normalize_for_dup_check(text):
    text = text.strip().lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def _word_overlap_ratio(a, b):
    wa, wb = set(a.split()), set(b.split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def _captions_valid(parsed, styles):
    if not isinstance(parsed, dict):
        return False

    for s in styles:
        val = parsed.get(s)
        if not isinstance(val, str):
            return False
        if len(val.split()) < 8:
            return False

    normalized = {s: _normalize_for_dup_check(parsed[s]) for s in styles}

    if len(set(normalized.values())) < len(styles):
        return False

    style_list = list(styles)
    for i in range(len(style_list)):
        for j in range(i + 1, len(style_list)):
            if _word_overlap_ratio(normalized[style_list[i]], normalized[style_list[j]]) > 0.75:
                return False

    return True


def generate_captions(frames, styles, task_id, deadline):
    style_block = "\n".join(
        f'- "{s}": {STYLE_GUIDE.get(s, "Distinct, clearly identifiable tone.")}'
        for s in styles
    )

    prompt_text = (
        "You are an expert video captioner. You are shown a sequence of "
        f"{len(frames)} frames sampled evenly across one video clip, in "
        "chronological order — treat them as a single continuous scene, not "
        "separate images.\n\n"
        "Write ONE caption per requested style below. Every caption must:\n"
        "- Accurately reflect what is actually visible across the frames "
        "(subjects, setting, actions, notable changes over time)\n"
        "- Clearly sound like its assigned style — a reader should be able "
        "to tell the styles apart without seeing the labels\n"
        "- Be 2-3 full sentences (roughly 25-45 words)\n"
        "- Be genuinely distinct from the other styles — do not reuse the "
        "same sentence structure, jokes, or phrasing across styles\n\n"
        f"Styles to produce:\n{style_block}\n\n"
        f"Return a valid JSON object with EXACT keys: {json.dumps(styles)}. "
        "Return ONLY the JSON object, no preamble, no markdown fences."
    )

    content_list = [{"type": "text", "text": prompt_text}]
    for b64 in frames:
        content_list.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    payload = {
        "model": VISION_MODEL,
        "max_tokens": 900,
        "temperature": 0.5,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": content_list}],
    }

    for attempt in range(3):
        if time.time() > deadline:
            print(f"Task {task_id}: runtime budget exhausted mid-retry — stopping.")
            break
        try:
            content = call_fireworks(payload, timeout=REQUEST_TIMEOUT)
            parsed = json.loads(extract_json_object(content))
            if _captions_valid(parsed, styles):
                return parsed
            print(f"Task {task_id}: attempt {attempt + 1} produced invalid/too-similar captions, retrying.")
        except Exception as e:
            print(f"Task {task_id}: attempt {attempt + 1} failed: {e}")
        time.sleep(0.6 * (attempt + 1) + random.random() * 0.4)

    return {s: "Analysis failed after retries." for s in styles}


def process_single_task(task, deadline):
    start_time = time.time()
    task_id = task.get("task_id")
    video_url = task.get("video_url")
    styles = task.get("styles", DEFAULT_STYLES)

    if time.time() > deadline:
        print(f"Task {task_id}: skipped — runtime budget already exhausted.")
        return {"task_id": task_id, "captions": {s: "Skipped — runtime budget exhausted." for s in styles}}

    if not video_url or not video_url.startswith("http"):
        return {"task_id": task_id, "captions": {s: "Invalid URL" for s in styles}}

    try:
        frames = extract_frames(video_url, NUM_FRAMES, task_id)
        if not frames:
            return {"task_id": task_id, "captions": {s: "No frames extracted" for s in styles}}

        captions = generate_captions(frames, styles, task_id, deadline)
        print(f"Task {task_id}: completed in {time.time() - start_time:.2f}s")
        return {"task_id": task_id, "captions": captions}

    except Exception as e:
        print(f"Task {task_id}: critical failure: {e}")
        return {"task_id": task_id, "captions": {s: "Processing error" for s in styles}}


def main():
    input_path = "/input/tasks.json"
    output_path = "/output/results.json"

    if not os.path.exists("/input"):
        input_path = "input/tasks.json"
        output_path = "output/results.json"

    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(input_path, 'r', encoding='utf-8') as f:
        tasks = json.load(f)

    print(f"Starting pipeline with {len(tasks)} tasks using model: {VISION_MODEL}")

    run_start = time.time()
    deadline = run_start + TASK_WORK_BUDGET_S

    workers = max(1, min(MAX_WORKERS, len(tasks)))
    results_by_id = {}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_task = {executor.submit(process_single_task, task, deadline): task for task in tasks}
        try:
            remaining = max(1.0, deadline - time.time()) + SHUTDOWN_BUFFER_S
            for future in as_completed(future_to_task, timeout=remaining):
                task = future_to_task[future]
                task_id = task.get("task_id")
                try:
                    results_by_id[task_id] = future.result()
                except Exception as e:
                    print(f"Task {task_id} failed: {e}")
                    results_by_id[task_id] = {
                        "task_id": task_id,
                        "captions": {s: "Processing error" for s in task.get("styles", DEFAULT_STYLES)},
                    }
        except FutureTimeoutError:
            print(
                f"Global runtime budget exceeded with "
                f"{len(future_to_task) - len(results_by_id)} task(s) still running."
            )
        for fut in future_to_task:
            if not fut.done():
                fut.cancel()

    # Guaranteed-complete output — every task_id from the input gets an
    # entry, even if it never finished. A single missing task zeroes out
    # that clip's score, so this is cheap insurance.
    results = []
    for task in tasks:
        task_id = task.get("task_id")
        if task_id in results_by_id:
            results.append(results_by_id[task_id])
        else:
            print(f"[Repair] No result for '{task_id}' — writing fallback.")
            results.append({
                "task_id": task_id,
                "captions": {s: "Did not complete in time." for s in task.get("styles", DEFAULT_STYLES)},
            })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Pipeline completed in {time.time() - run_start:.1f}s. Results saved to: {output_path}")


if __name__ == "__main__":
    main()