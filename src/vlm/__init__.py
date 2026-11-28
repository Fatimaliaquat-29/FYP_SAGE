"""Vision-language model (VLM) helpers shared by the live pipeline and the bake-off.

Everything that decides WHAT the model is asked and HOW its answer is read lives
here, so the prompt that is evaluated in ``vlm_eval/vlm_bakeoff.py`` is the same
one the dashboard pipeline sends. Nothing in this package touches the database
or writes frames to disk.

    prompts   -- prompt text, prompt version, JSON schemas, activity vocabulary
    messages  -- frame encoding (in memory) and chat-message construction
    parsing   -- tolerant JSON extraction and validation of model answers
    client    -- a small OpenAI-compatible HTTP client for llama-server
"""

from .prompts import (  # noqa: F401
    ACTIVITY_LABELS,
    PROMPT_VERSION,
    SAMPLING_PRESETS,
    TASK_DESCRIBE,
    TASK_VERIFY,
    VERDICTS,
)
