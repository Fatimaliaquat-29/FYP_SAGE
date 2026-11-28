"""Prompt text and answer schemas for the two VLM tasks.

TASK_VERIFY   -- "did the person in these frames fall?"  (alert verification)
TASK_DESCRIBE -- "what is the person doing?"             (activity narration)

Change log (bump PROMPT_VERSION on ANY change to text or schema, so results
from different prompts are never mixed up in a summary):

    v1  first version, written before any real-model result was seen.
"""

PROMPT_VERSION = "v1"

TASK_VERIFY = "verify"
TASK_DESCRIBE = "describe"
TASKS = (TASK_VERIFY, TASK_DESCRIBE)

VERDICTS = ("fall", "no_fall", "uncertain")

# Must stay identical to dashboard activity.ACTIVITIES and the activity_log
# CHECK constraint in dashboard/schema.sql. The narration result is stored in
# details_json, never in the `activity` column, but keeping the same words
# means the two can be compared directly.
ACTIVITY_LABELS = ("walking", "standing", "sitting", "lying", "fallen", "not_in_view", "unknown")

# Sampling presets sent to llama-server. "qwen_card" is the setting the
# Qwen3-VL Instruct model card recommends; "greedy" is deterministic decoding.
SAMPLING_PRESETS = {
    "greedy": {"temperature": 0.0, "top_k": 1},
    "qwen_card": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
}

SYSTEM_PROMPT = (
    "You are a careful safety assistant watching a home-care camera for an older adult. "
    "You are shown still frames taken from a short video, in time order, each labelled "
    "with its time in seconds. Judge only what is visible. Answer with a single JSON "
    "object and nothing else."
)

VERIFY_INSTRUCTION = (
    "Did the person FALL during these frames?\n"
    "A fall is an uncontrolled drop of the body to the floor or onto a low surface. "
    "It is NOT a fall when the person deliberately sits down, lies down on a bed or sofa, "
    "kneels, crouches, bends over, or picks something up.\n"
    "Reply with JSON only, exactly these keys:\n"
    '{"verdict": "fall" | "no_fall" | "uncertain", '
    '"confidence": <number from 0 to 1>, '
    '"person_visible": true | false, '
    '"description": "<one sentence: what happens, with times in seconds>"}'
)

DESCRIBE_INSTRUCTION = (
    "What is the person doing in these frames?\n"
    "Choose exactly one activity from this list: "
    + ", ".join(ACTIVITY_LABELS)
    + ".\n"
    "Use 'fallen' only for someone lying on the floor after a fall; use 'lying' for "
    "someone resting on purpose (for example on a bed or sofa). Use 'not_in_view' when "
    "no person is visible and 'unknown' when a person is visible but you cannot tell.\n"
    "Reply with JSON only, exactly these keys:\n"
    '{"activity": "<one word from the list>", '
    '"description": "<one short sentence, with times in seconds>"}'
)

INSTRUCTIONS = {TASK_VERIFY: VERIFY_INSTRUCTION, TASK_DESCRIBE: DESCRIBE_INSTRUCTION}

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "person_visible": {"type": "boolean"},
        "description": {"type": "string", "maxLength": 400},
    },
    "required": ["verdict", "confidence", "person_visible", "description"],
}

DESCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "activity": {"type": "string", "enum": list(ACTIVITY_LABELS)},
        "description": {"type": "string", "maxLength": 400},
    },
    "required": ["activity", "description"],
}

SCHEMAS = {TASK_VERIFY: VERIFY_SCHEMA, TASK_DESCRIBE: DESCRIBE_SCHEMA}
