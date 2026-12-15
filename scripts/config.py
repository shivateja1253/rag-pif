"""Loader for config/experiment_config.json (the single source of truth for protocol constants)."""
import json
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "config" / "experiment_config.json"


def load():
    return json.loads(_PATH.read_text())
