"""Centralized loader for LLM system and user prompt templates stored in prompts.ini."""

from configparser import ConfigParser
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_prompts_path(path_str: str) -> Path:
    candidate = Path(path_str)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate
    return candidate


@lru_cache(maxsize=4)
def _load_parser(resolved_path: str) -> ConfigParser:
    parser = ConfigParser(interpolation=None)
    path = Path(resolved_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompts INI file not found: '{path}'")
    with path.open("r", encoding="utf-8") as handle:
        parser.read_file(handle)
    return parser


def get_prompt(section: str, key: str, prompts_file: str | None = None) -> str:
    """Return a prompt template string from prompts.ini."""
    configured = prompts_file if prompts_file is not None else get_settings().prompts_file
    path = _resolve_prompts_path(configured)
    parser = _load_parser(str(path.resolve()))
    if not parser.has_section(section):
        raise KeyError(f"Prompt section '[{section}]' not found in '{path}'.")
    if not parser.has_option(section, key):
        raise KeyError(f"Prompt key '{key}' not found in section '[{section}]' of '{path}'.")
    return parser.get(section, key).strip()


def format_prompt(section: str, key: str, **kwargs: Any) -> str:
    """Load a prompt template from prompts.ini and format placeholders safely."""
    template = get_prompt(section=section, key=key)
    return template.format(**kwargs)
