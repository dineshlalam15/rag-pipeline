"""Pydantic contracts for validated YAML + Jinja2 prompt templates."""

from pydantic import BaseModel, Field, field_validator


class PromptSpec(BaseModel):
    """Schema describing a single prompt template loaded from prompts/*.yaml."""

    name: str
    version: str = "1.0"
    description: str = ""
    input_variables: list[str] = Field(default_factory=list)
    system_prompt: str
    user_prompt: str | None = None

    @field_validator("name", "system_prompt")
    @classmethod
    def _require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt specification field must not be empty.")
        return cleaned

    @field_validator("user_prompt")
    @classmethod
    def _strip_optional_user_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None
