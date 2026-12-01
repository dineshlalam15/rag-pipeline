"""Evaluation Layer: LLM-as-a-Judge scoring RAGAS Faithfulness and Relevancy."""

import json
import logging
import re

from app.contracts.evaluation import EvaluationReport
from app.generation.llm_client import LLMClient
from app.prompts import get_prompt, render_prompt

logger = logging.getLogger("rag_pipeline.evaluation")
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _extract_json_dict(raw: str) -> dict[str, object]:
    cleaned = _JSON_FENCE_RE.sub("", raw.strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Evaluation output JSON must be an object.")
    return parsed


def _clamp_score(value: object, default: float = 0.0) -> float:
    try:
        numeric = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, round(numeric, 4)))


class LLMAsAJudge:
    """Evaluates faithfulness (groundedness) and relevancy using an LLM judge."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def evaluate(self, query: str, contexts: list[str], answer: str) -> EvaluationReport:
        """Score Faithfulness and Answer Relevancy between 0.0 and 1.0."""
        joined_context = "\n---\n".join(contexts) if contexts else "(no context)"
        system_prompt = get_prompt("judge", "system_prompt")
        user_prompt = render_prompt(
            "judge",
            "user_prompt",
            query=query,
            contexts=joined_context,
            answer=answer,
        )

        try:
            raw = self.llm_client.generate(system_prompt=system_prompt, user_prompt=user_prompt)
            data = _extract_json_dict(raw)
            return EvaluationReport(
                faithfulness=_clamp_score(data.get("faithfulness")),
                answer_relevancy=_clamp_score(data.get("answer_relevancy")),
                rationale=str(data.get("rationale", "")),
            )
        except Exception as exc:
            logger.warning("Evaluation scoring failed cleanly: %s", exc)
            return EvaluationReport(
                faithfulness=0.0,
                answer_relevancy=0.0,
                rationale=f"Evaluation skipped or invalid JSON: {exc}",
            )
