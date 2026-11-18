"""Configuration loading utility for AquaGuard AI."""

from pathlib import Path
from typing import Any, Dict
import yaml


def get_project_root() -> Path:
    """Return the absolute path to the AquaGuard-AI project root."""
    return Path(__file__).resolve().parents[2]


def load_yaml_config(relative_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file relative to the project root."""
    root = get_project_root()
    config_file = root / relative_path
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_study_area_config() -> Dict[str, Any]:
    """Return study area configuration from configs/config.yaml."""
    config = load_yaml_config("configs/config.yaml")
    return config.get("project", {}).get("study_area", {})


def get_data_config() -> Dict[str, Any]:
    """Return data configuration from configs/data_config.yaml."""
    return load_yaml_config("configs/data_config.yaml")


def get_model_config() -> Dict[str, Any]:
    """Return model configuration from configs/model_config.yaml."""
    return load_yaml_config("configs/model_config.yaml")
