"""Strict YAML configuration reader with paths anchored to the application."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class YamlConfigReader:
    def __init__(self, yaml_file_path: str | Path):
        path = Path(yaml_file_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        self.yaml_file_path = path.resolve()
        self.config = self._load_yaml()

    def _load_yaml(self) -> dict[str, Any]:
        if not self.yaml_file_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {self.yaml_file_path}")
        with self.yaml_file_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Configuration must be a YAML mapping: {self.yaml_file_path}")
        return data

    def get_prompt_template(self, template_name: str) -> str:
        templates = self.config.get("prompt_templates", {})
        value = templates.get(template_name) if isinstance(templates, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise KeyError(f"Prompt template {template_name!r} is missing or empty")
        return value

    def get(self, variable_name: str, default=None):
        value: Any = self.config
        for part in str(variable_name).split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value
