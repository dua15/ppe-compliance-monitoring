"""PPE compliance monitoring: detection, association, tracking, violation logic."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]


def load_cfg(path=None):
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def canon(name, aliases):
    name = str(name).strip()
    return aliases.get(name, name.replace(" ", "_").replace("-", "_").lower())
