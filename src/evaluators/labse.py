"""LaBSE semantic similarity evaluator."""

from __future__ import annotations

import logging

import pyarrow as pa

from src.evaluators import register

log = logging.getLogger(__name__)


@register("labse")
class LaBSEEvaluator:
    """Computes language-agnostic semantic similarity using LaBSE embeddings."""

    name: str

    def __init__(self, model_name: str = "sentence-transformers/LaBSE") -> None:
        from sentence_transformers import SentenceTransformer

        log.info("Loading LaBSE model: %s", model_name)
        self.model = SentenceTransformer(model_name)

    def evaluate(self, table: pa.Table) -> pa.Table:
        import numpy as np

        generations = table.column("generation").to_pylist()
        references = table.column("reference").to_pylist()

        log.info("Computing LaBSE similarity for %d examples", len(generations))
        emb_gen = self.model.encode(generations, normalize_embeddings=True)
        emb_ref = self.model.encode(references, normalize_embeddings=True)
        scores = np.sum(emb_gen * emb_ref, axis=1).tolist()

        return table.append_column(
            "similarity_score", pa.array(scores, type=pa.float64())
        )
