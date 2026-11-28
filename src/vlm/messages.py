"""Turn frames (numpy BGR arrays) into an OpenAI-style chat request, in memory only.

Frames are downscaled and JPEG-encoded into base64 data URIs. Nothing is written
to disk here; callers that want previews (the bake-off) save them themselves.
"""

import base64

import cv2

from .prompts import INSTRUCTIONS, SAMPLING_PRESETS, SCHEMAS, SYSTEM_PROMPT, TASKS

DEFAULT_MAX_SIDE = 512
DEFAULT_JPEG_QUALITY = 85
JSON_MODES = ("schema", "object", "off")


def downscale(frame, max_side=DEFAULT_MAX_SIDE):
    """Shrink so the longer side is at most ``max_side`` (never enlarges)."""
    h, w = frame.shape[:2]
    longest = max(h, w)
    if max_side is None or longest <= max_side:
        return frame
    scale = max_side / float(longest)
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def encode_jpeg(frame, quality=DEFAULT_JPEG_QUALITY):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("could not JPEG-encode frame")
    return buf.tobytes()


def to_data_uri(jpeg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


def build_messages(task, frames, timestamps, max_side=DEFAULT_MAX_SIDE,
                   jpeg_quality=DEFAULT_JPEG_QUALITY, context=None):
    """Chat messages for ``task``.

    frames      -- list of BGR uint8 arrays, in time order
    timestamps  -- seconds for each frame (clip time or seconds-before-now)
    context     -- optional extra line of text (e.g. "frames end at the alert")
    """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if not frames:
        raise ValueError("no frames to send")
    if len(frames) != len(timestamps):
        raise ValueError("frames and timestamps differ in length")
    content = [{"type": "text", "text": f"{len(frames)} frames in time order."}]
    if context:
        content.append({"type": "text", "text": str(context)})
    for frame, t in zip(frames, timestamps):
        uri = to_data_uri(encode_jpeg(downscale(frame, max_side), jpeg_quality))
        content.append({"type": "text", "text": f"t={float(t):.2f}s"})
        content.append({"type": "image_url", "image_url": {"url": uri}})
    content.append({"type": "text", "text": INSTRUCTIONS[task]})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_payload(task, messages, model, sampling="qwen_card", json_mode="schema",
                  max_tokens=300, seed=None):
    """Request body for POST /v1/chat/completions."""
    if sampling not in SAMPLING_PRESETS:
        raise ValueError(f"unknown sampling preset {sampling!r}; choose from {sorted(SAMPLING_PRESETS)}")
    if json_mode not in JSON_MODES:
        raise ValueError(f"unknown json_mode {json_mode!r}; choose from {JSON_MODES}")
    payload = {"model": model, "messages": messages, "max_tokens": int(max_tokens), "stream": False}
    payload.update(SAMPLING_PRESETS[sampling])
    if seed is not None:
        payload["seed"] = int(seed)
    if json_mode == "schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": f"sage_{task}", "schema": SCHEMAS[task]},
        }
    elif json_mode == "object":
        payload["response_format"] = {"type": "json_object"}
    return payload


def count_images(payload):
    n = 0
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            n += sum(1 for part in content if part.get("type") == "image_url")
    return n
