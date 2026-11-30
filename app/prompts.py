"""Centralized YAML + Jinja2 prompt registry loaded from prompts/*.yaml."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from jinja2 import StrictUndefined, Template, meta
from jinja2.sandbox import SandboxedEnvironment
import yaml

from app.contracts.prompts import PromptSpec
from app.settings import get_settings

PromptRole = Literal["system_prompt", "user_prompt"]

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_prompts_dir(path_value: str | Path) -> Path:
    candidate = Path(path_value)
    if candidate.is_absolute() or candidate.exists():
        return candidate.resolve()
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate.resolve()
    return candidate.resolve()


class PromptRegistry:
    """Loads, validates, caches, and renders per-prompt YAML + Jinja2 templates."""

    def __init__(self, prompts_dir: str | Path | None = None) -> None:
        configured = prompts_dir if prompts_dir is not None else get_settings().prompts_dir
        resolved_dir = _resolve_prompts_dir(configured)
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Prompts directory not found: '{resolved_dir}'")

        self.prompts_dir = resolved_dir
        self._env = SandboxedEnvironment(
            autoescape=False,
            undefined=StrictUndefined,
            keep_trailing_newline=False,
        )
        self._specs: dict[str, PromptSpec] = {}
        self._templates: dict[tuple[str, PromptRole], Template] = {}

    def _yaml_path(self, name: str) -> Path:
        if not name or "/" in name or "\\" in name or ".." in name:
            raise ValueError(f"Invalid prompt name: '{name}'.")
        target = (self.prompts_dir / f"{name}.yaml").resolve()
        if not target.is_relative_to(self.prompts_dir):
            raise ValueError(f"Prompt path escapes prompts directory: '{name}'.")
        if not target.is_file():
            raise FileNotFoundError(f"Prompt YAML file not found: '{target}'")
        return target

    def _validate_template_variables(self, spec: PromptSpec) -> None:
        undeclared: set[str] = set()
        for text in (spec.system_prompt, spec.user_prompt):
            if text:
                ast = self._env.parse(text)
                undeclared.update(meta.find_undeclared_variables(ast))
        declared = set(spec.input_variables)
        if undeclared != declared:
            raise ValueError(
                f"Prompt '{spec.name}' input_variables {sorted(declared)} "
                f"do not match template variables {sorted(undeclared)}."
            )

    def load(self, name: str) -> PromptSpec:
        """Load, validate, and cache one prompt specification from '<name>.yaml'."""
        cached = self._specs.get(name)
        if cached is not None:
            return cached

        path = self._yaml_path(name)
        with path.open("r", encoding="utf-8") as handle:
            raw_data = yaml.safe_load(handle)

        if not isinstance(raw_data, dict):
            raise ValueError(f"Prompt file '{path}' must define a YAML mapping.")

        spec = PromptSpec.model_validate(raw_data)
        if spec.name != name:
            raise ValueError(
                f"Prompt file '{path.name}' declares name '{spec.name}' instead of '{name}'."
            )
        self._validate_template_variables(spec)
        self._specs[name] = spec
        return spec

    def load_all(self) -> dict[str, PromptSpec]:
        """Eagerly load and validate all '*.yaml' prompt templates in prompts_dir."""
        loaded: dict[str, PromptSpec] = {}
        for yaml_file in sorted(self.prompts_dir.glob("*.yaml")):
            stem = yaml_file.stem
            loaded[stem] = self.load(stem)
        return loaded

    def get(self, name: str, role: PromptRole = "system_prompt") -> str:
        """Return raw prompt template text for the given prompt name and role."""
        spec = self.load(name)
        value = spec.system_prompt if role == "system_prompt" else spec.user_prompt
        if value is None:
            raise KeyError(f"Prompt '{name}' does not define '{role}'.")
        return value

    def render(self, name: str, role: PromptRole = "user_prompt", **kwargs: Any) -> str:
        """Render a Jinja2 prompt template with strict variable checking."""
        cache_key = (name, role)
        template = self._templates.get(cache_key)
        if template is None:
            source = self.get(name, role=role)
            template = self._env.from_string(source)
            self._templates[cache_key] = template
        return template.render(**kwargs).strip()


@lru_cache(maxsize=4)
def _cached_registry(resolved_dir: str) -> PromptRegistry:
    return PromptRegistry(prompts_dir=resolved_dir)


def get_prompt_registry(prompts_dir: str | Path | None = None) -> PromptRegistry:
    """Return a cached PromptRegistry for the configured or supplied directory."""
    configured = prompts_dir if prompts_dir is not None else get_settings().prompts_dir
    resolved = _resolve_prompts_dir(configured)
    return _cached_registry(str(resolved))


def clear_prompt_cache() -> None:
    """Clear cached PromptRegistry instances (useful after settings or file changes)."""
    _cached_registry.cache_clear()


def get_prompt(name: str, role: PromptRole = "system_prompt") -> str:
    """Return a prompt template string from the configured prompts/*.yaml directory."""
    return get_prompt_registry().get(name, role=role)


def render_prompt(name: str, role: PromptRole = "user_prompt", **kwargs: Any) -> str:
    """Render a Jinja2 YAML prompt template from the configured prompts/*.yaml directory."""
    return get_prompt_registry().render(name, role=role, **kwargs)
