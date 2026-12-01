"""LLM client wrapper for answer generation, query expansion, and evaluation."""

from typing import Any

from openai import OpenAI

from app.settings import get_settings


class LLMClient:
    """Thin wrapper around OpenAI Chat Completions sourced from .env settings."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model if model is not None else settings.llm_model
        self.temperature = (
            temperature if temperature is not None else settings.llm_temperature
        )
        resolved_key = (api_key if api_key is not None else settings.effective_llm_api_key).strip()
        resolved_base_url = (
            base_url if base_url is not None else settings.effective_llm_base_url
        ).strip()

        if client is not None:
            self._client = client
        elif resolved_key:
            client_kwargs: dict[str, Any] = {"api_key": resolved_key}
            if resolved_base_url:
                client_kwargs["base_url"] = resolved_base_url
            self._client = OpenAI(**client_kwargs)
        else:
            self._client = None

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response for a system + user prompt pair."""
        if self._client is None:
            raise RuntimeError(
                "OPENAI_API_KEY or GEMINI_API_KEY is not configured in .env and no custom LLM client was provided."
            )
        if not self.model:
            raise RuntimeError("LLM_MODEL is not configured in .env.")
        if self.temperature is None:
            raise RuntimeError("LLM_TEMPERATURE is not configured in .env.")

        response = self._client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()
