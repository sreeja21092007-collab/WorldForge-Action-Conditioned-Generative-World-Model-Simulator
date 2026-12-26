"""Configuration management utilities for WorldForge-AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union
import copy
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """Load a YAML configuration file and resolve relative project paths."""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "default.yaml"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = copy.deepcopy(cfg)
    cfg["_config_path"] = str(config_path)
    cfg["_project_root"] = str(PROJECT_ROOT)

    paths = cfg.get("paths", {})
    for key, rel in paths.items():
        p = Path(rel)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        paths[key] = str(p)

    return cfg


def save_config(cfg: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Persist a resolved training/evaluation configuration for reproducibility."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(serializable, f, sort_keys=False)
    return out
