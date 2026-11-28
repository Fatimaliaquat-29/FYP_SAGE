"""Load a dose schedule (YAML) into DoseEntry records.

The schedule is the ONLY source of the dose form (tablet / liquid), the method
(oral / direct / spoon / cup) and how many pills or spoonfuls a dose has.
See configs/dose_schedule.example.yaml.

``due`` may be seconds on the monitor clock (offline clips) or "HH:MM" local
time, converted with ``day_start`` (seconds on the monitor clock at local
midnight) for live use.
"""

from pathlib import Path

from .config import load_yaml
from .decision import DoseEntry


def parse_due(value, day_start=None):
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if ":" in text:
        if day_start is None:
            raise ValueError(f"due {text!r} is a clock time; pass day_start to convert it")
        hh, mm = text.split(":", 1)
        h, m = int(hh), int(mm)
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError(f"bad clock time {text!r}")
        return float(day_start) + h * 3600.0 + m * 60.0
    return float(text)


def entries_from_dicts(items, day_start=None):
    out = []
    seen = set()
    for i, item in enumerate(items):
        dose_id = str(item.get("dose_id") or f"dose{i + 1}")
        if dose_id in seen:
            raise ValueError(f"duplicate dose_id {dose_id!r}")
        seen.add(dose_id)
        out.append(DoseEntry(
            dose_id=dose_id,
            due_t=parse_due(item["due"], day_start),
            form=item.get("form", "tablet"),
            method=item.get("method", "oral" if item.get("form", "tablet") == "tablet" else "direct"),
            n_expected=int(item.get("n_expected", 1)),
        ))
    return sorted(out, key=lambda e: e.due_t)


def load_schedule(path, day_start=None):
    data = load_yaml(Path(path))
    return entries_from_dicts(data.get("doses", []), day_start=day_start)
