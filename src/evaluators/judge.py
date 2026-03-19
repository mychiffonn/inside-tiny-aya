"""Cohere LLM-based generation quality judge evaluator."""

from __future__ import annotations

import json
import logging
import os
import re
import time

import pyarrow as pa

from src.config import COHERE_BASE_URL
from src.evaluators import register

log = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """\
You are evaluating a multilingual language model's generation quality.
You will be given: a prompt, the model's generation, and a reference answer.

Rate the generation on a scale of 1-5:
1 = Completely wrong, incoherent, or wrong language
2 = Partially relevant but major errors
3 = Acceptable but with notable issues
4 = Good quality, minor issues only
5 = Excellent, matches or exceeds reference quality

Respond with ONLY a JSON object: {"score": <int>, "explanation": "<brief reason>"}
"""


@register("judge")
class JudgeEvaluator:
    """LLM-based generation quality judge using Cohere's Command models."""

    name: str

    def __init__(
        self,
        judge_model: str = "command-a-03-2025",
        batch_size: int = 5,
        retry_delay: float = 2.0,
        **_kwargs: object,
    ) -> None:
        from openai import OpenAI

        api_key = os.environ.get("COHERE_API_KEY", "")
        if not api_key:
            raise ValueError("COHERE_API_KEY environment variable not set")

        self.client = OpenAI(base_url=COHERE_BASE_URL, api_key=api_key)
        self.model = judge_model
        self.batch_size = batch_size
        self.retry_delay = retry_delay

    def _judge_single(
        self, prompt: str, generation: str, reference: str
    ) -> dict[str, float | str]:
        user_msg = (
            f"Prompt: {prompt}\n\nGeneration: {generation}\n\nReference: {reference}"
        )
        content = ""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )
            content = response.choices[0].message.content or ""
            cleaned = re.sub(r"```(?:json)?\s*", "", content).strip()
            result = json.loads(cleaned)
            return {
                "score": float(result["score"]),
                "explanation": str(result["explanation"]),
            }
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            log.warning("Failed to parse judge response: %s — raw: %s", e, content)
            return {"score": 0.0, "explanation": f"Parse error: {e}"}

    def evaluate(self, table: pa.Table) -> pa.Table:
        prompts = table.column("prompt").to_pylist()
        generations = table.column("generation").to_pylist()
        references = table.column("reference").to_pylist()
        total = len(prompts)

        log.info("Running LLM judge on %d examples", total)
        results: list[dict[str, float | str]] = []

        for i in range(0, total, self.batch_size):
            batch_end = min(i + self.batch_size, total)
            log.info("Judging batch %d–%d of %d", i + 1, batch_end, total)

            for j in range(i, batch_end):
                results.append(
                    self._judge_single(prompts[j], generations[j], references[j])
                )

            if batch_end < total:
                time.sleep(self.retry_delay)

        judge_scores = [r["score"] for r in results]
        judge_explanations = [r["explanation"] for r in results]

        table = table.append_column(
            "judge_score", pa.array(judge_scores, type=pa.float64())
        )
        return table.append_column(
            "judge_explanation", pa.array(judge_explanations, type=pa.string())
        )
