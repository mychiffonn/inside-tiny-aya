"""FastText language identification evaluator."""

from __future__ import annotations

import logging

import pyarrow as pa

from src.config import FASTTEXT_LABEL_TO_ISO1, FLORES_CONFIG_TO_ISO1
from src.evaluators import register

log = logging.getLogger(__name__)


@register("lang_id")
class LangIDEvaluator:
    """Detects generation language using Facebook's fastText model."""

    name: str

    def __init__(self) -> None:
        import fasttext
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(
            "facebook/fasttext-language-identification", "model.bin"
        )
        log.info("Loading fastText language detection model")
        self.model = fasttext.load_model(model_path)

    def evaluate(self, table: pa.Table) -> pa.Table:
        generations = table.column("generation").to_pylist()
        languages = table.column("language").to_pylist()

        log.info("Detecting languages for %d examples", len(generations))
        cleaned = [t.replace("\n", " ") for t in generations]
        predictions = self.model.predict(cleaned)
        labels: list[str] = [pred[0] for pred in predictions[0]]

        detected: list[str] = []
        for label in labels:
            flores_code = label.replace("__label__", "")
            iso1 = FASTTEXT_LABEL_TO_ISO1.get(
                flores_code, FLORES_CONFIG_TO_ISO1.get(flores_code, flores_code)
            )
            detected.append(iso1)

        correct = [d == exp for d, exp in zip(detected, languages)]

        table = table.append_column(
            "detected_language", pa.array(detected, type=pa.string())
        )
        return table.append_column(
            "language_correct", pa.array(correct, type=pa.bool_())
        )
