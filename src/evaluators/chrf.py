"""chrF (character n-gram F-score) evaluator."""

from __future__ import annotations

import logging

import pyarrow as pa

from src.evaluators import register

log = logging.getLogger(__name__)


@register("chrf")
class ChrFEvaluator:
    """Computes sentence-level chrF scores using sacrebleu."""

    name: str

    def evaluate(self, table: pa.Table) -> pa.Table:
        from sacrebleu.metrics import CHRF

        chrf = CHRF()
        generations = table.column("generation").to_pylist()
        references = table.column("reference").to_pylist()

        log.info("Computing chrF scores for %d examples", len(generations))
        scores: list[float] = []
        for gen, ref in zip(generations, references):
            result = chrf.sentence_score(gen, [ref])
            scores.append(result.score)

        return table.append_column("chrf_score", pa.array(scores, type=pa.float64()))
