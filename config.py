"""Configuration: one JSON file, environment variables override it.

Precedence (highest first):
  1. environment variable  (systemd `Environment=`, or a shell export)
  2. config.json           (next to app.py, or $FRA_CONFIG / $YUZ_CONFIG)
  3. the default passed at the call site

Every knob has an English name (`FRA_*`) and keeps its legacy Turkish-prefixed
alias (`YUZ_*`) so an existing box does not have to be rewritten in one step.
The config file uses the same leaf names in lower case, grouped by section:

    {
      "service":  {"runner": "tensorrt", "decoder": "gst", "host": "0.0.0.0"},
      "paths":    {"models": "...", "engines": "..."},
      "recognition": {"pad_enabled": true}
    }

    cfg("FRA_RUNNER", "runner", default="onnx")   ->  config.json service.runner
                                                     or  $FRA_RUNNER / $YUZ_RUNNER
                                                     or  "onnx"

A missing or unreadable config.json is not an error: the service runs on env
vars and defaults exactly as before, so a broken config never takes the door
down.
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def data_home():
    """Where this box's own data may live.

    A release layout puts the code in `<prefix>/releases/<version>/` and the data in `<prefix>/`.
    That matters for `{home}` in a path knob: expanding it to the release directory would drop
    gallery.json or metrics inside a tree that the next upgrade prunes -- silent data loss on an
    upgrade. So `{home}` means "the box's tree": the release's parent when the code sits in
    `releases/`, and the code directory itself in a plain checkout.
    """
    if HERE.parent.name == "releases":
        return HERE.parent.parent
    return HERE


_CONFIG_CACHE = None
_CONFIG_PATH = None

# section for each leaf name, so a caller only names the leaf
_SECTION = {
    "runner": "service",
    "precision": "service",
    "decoder": "service",
    "host": "service",
    "port": "service",
    "threads": "service",
    "providers": "service",
    "models": "paths",
    "engines": "paths",
    "client": "paths",
    "metrics_dir": "paths",
    "gallery": "paths",
    "zone": "paths",
    "sources": "paths",
    "det_wide": "recognition",
    "pad": "recognition",
    "pad_enabled": "recognition",
    "pad_threshold": "recognition",
    "pad_second": "recognition",
    "threshold": "recognition",
    "ds_size": "recognition",
    "origins": "security",
}


def config_path():
    """The config file in use, or None when the service runs on env only."""
    global _CONFIG_PATH
    if _CONFIG_PATH is not None:
        return _CONFIG_PATH or None
    raw = os.environ.get("FRA_CONFIG") or os.environ.get("YUZ_CONFIG")
    if raw:
        path = Path(raw)
    else:
        # a config next to the code wins; otherwise the box's tree (a checkout has both in one place)
        path = HERE / "config.json"
        if not path.is_file() and data_home() != HERE:
            path = data_home() / "config.json"
    _CONFIG_PATH = str(path) if path.is_file() else ""
    return _CONFIG_PATH or None


def load(path=None):
    """Read the config file once. Returns {} when absent or malformed."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE
    target = Path(path) if path else config_path()
    data = {}
    if target:
        try:
            with open(target, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                print("config: %s is not an object, ignoring" % target, flush=True)
                data = {}
        except Exception as exc:  # a broken config must never take the door down
            print("config: %s unreadable (%s), falling back to env" % (target, exc), flush=True)
            data = {}
    _CONFIG_CACHE = data
    return data


def _from_file(leaf, section=None):
    data = load()
    sec = section or _SECTION.get(leaf, "service")
    block = data.get(sec)
    if isinstance(block, dict) and leaf in block:
        return block[leaf]
    # a flat file also works: {"runner": "tensorrt"}
    if leaf in data:
        return data[leaf]
    return None


def cfg(name, leaf=None, default=None, cast=None):
    """Read one knob: env (FRA_/YUZ_) > config.json > default.

    `name` is the FRA_ prefix name; the YUZ_ alias is tried second. `leaf` is the
    config.json key (defaults to the lower-cased name after the prefix).
    """
    if leaf is None:
        leaf = name.split("_", 1)[1].lower() if "_" in name else name.lower()
    alias = name.replace("FRA_", "YUZ_", 1) if name.startswith("FRA_") else None

    value = None
    for key in [name] + ([alias] if alias else []):
        got = os.environ.get(key)
        if got is not None and got != "":
            value = got
            break
    if value is None:
        value = _from_file(leaf)
    if value is None:
        return default
    if cast is bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() not in ("0", "false", "no", "off", "")
    if cast is not None:
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default
    return value


def as_path(name, leaf=None, default=None):
    """A path knob: config value with `{home}` expanded, then made absolute."""
    value = cfg(name, leaf, default)
    if value is None:
        return None
    text = str(value).replace("{home}", str(data_home()))
    path = Path(text)
    return path if path.is_absolute() else (data_home() / path)


def describe():
    """One line for the log: which config file, or env-only."""
    path = config_path()
    return ("config: %s" % path) if path else "config: env only (no config.json)"
