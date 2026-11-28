"""Load configs/adherence.yaml into an attribute-style object.

Every tunable number in the adherence package comes from here, never from a
constant buried in code. Overrides (for tests and parameter sweeps) are
checked against the file's keys, so a typo raises instead of being ignored.
"""

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "adherence.yaml"


class Cfg:
    """Read-only attribute view of a nested dict (``cfg.contact.enter_distance``)."""

    def __init__(self, data):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name):
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(f"config has no key {name!r}") from None
        return Cfg(value) if isinstance(value, dict) else value

    def __setattr__(self, name, value):
        raise AttributeError("Cfg is read-only; pass overrides to load_config()")

    def __contains__(self, name):
        return name in self._data

    def get(self, name, default=None):
        value = self._data.get(name, default)
        return Cfg(value) if isinstance(value, dict) else value

    def to_dict(self):
        return copy.deepcopy(self._data)

    def __repr__(self):
        return f"Cfg({self._data!r})"


def _merge(base, overrides, path=""):
    for key, value in overrides.items():
        where = f"{path}.{key}" if path else key
        if key not in base:
            raise KeyError(f"unknown config key {where!r}")
        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge(base[key], value, where)
        else:
            base[key] = value


def _dotted_to_nested(overrides):
    """{'contact.enter_distance': 0.3} -> {'contact': {'enter_distance': 0.3}}."""
    nested = {}
    for key, value in (overrides or {}).items():
        parts = key.split(".")
        node = nested
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return nested


def load_config(path=None, overrides=None):
    """Return a Cfg. ``overrides`` may be nested or use dotted keys."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if overrides:
        flat = {k: v for k, v in overrides.items() if "." in k}
        nested = {k: v for k, v in overrides.items() if "." not in k}
        _merge(data, nested)
        _merge(data, _dotted_to_nested(flat))
    return Cfg(data)


def load_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
