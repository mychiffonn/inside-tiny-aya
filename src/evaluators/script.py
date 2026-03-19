"""Unicode script conformity evaluator."""

from __future__ import annotations

import logging

import pyarrow as pa
import regex

from src.config import ISO1_TO_FLORES_CONFIG
from src.evaluators import register

log = logging.getLogger(__name__)

FLORES_SCRIPT_TO_UNICODE: dict[str, list[str]] = {
    "Latn": ["Latin"],
    "Cyrl": ["Cyrillic"],
    "Arab": ["Arabic"],
    "Deva": ["Devanagari"],
    "Beng": ["Bengali"],
    "Gujr": ["Gujarati"],
    "Guru": ["Gurmukhi"],
    "Taml": ["Tamil"],
    "Telu": ["Telugu"],
    "Khmr": ["Khmer"],
    "Thai": ["Thai"],
    "Laoo": ["Lao"],
    "Mymr": ["Myanmar"],
    "Ethi": ["Ethiopic"],
    "Grek": ["Greek"],
    "Hebr": ["Hebrew"],
    "Hang": ["Hangul"],
    "Hans": ["Han"],
    "Jpan": ["Han", "Hiragana", "Katakana"],
}

_COMMON_INHERITED = regex.compile(r"[\p{Common}\p{Inherited}]")


def _script_conformity(text: str, script_names: list[str]) -> float:
    """Return the ratio of script-conforming characters in text (0.0-1.0).

    Characters classified as Common or Inherited (spaces, digits, punctuation)
    are excluded from both numerator and denominator.
    """
    pattern = regex.compile("[" + "".join(rf"\p{{{s}}}" for s in script_names) + "]")
    total = 0
    matching = 0
    for ch in text:
        if _COMMON_INHERITED.match(ch):
            continue
        total += 1
        if pattern.match(ch):
            matching += 1
    return matching / total if total > 0 else 1.0


def _get_script_names(language: str) -> list[str] | None:
    """Look up Unicode script names for a language via its FLORES config."""
    flores = ISO1_TO_FLORES_CONFIG.get(language)
    if flores is None:
        return None
    script_suffix = flores.split("_")[1]
    return FLORES_SCRIPT_TO_UNICODE.get(script_suffix)


@register("script")
class ScriptConformityEvaluator:
    """Checks whether generated text uses the expected Unicode script."""

    name: str

    def evaluate(self, table: pa.Table) -> pa.Table:
        generations = table.column("generation").to_pylist()
        languages = table.column("language").to_pylist()

        log.info("Computing script conformity for %d examples", len(generations))
        scores: list[float] = []
        for gen, lang in zip(generations, languages):
            script_names = _get_script_names(lang)
            if script_names is None:
                scores.append(float("nan"))
            else:
                scores.append(_script_conformity(gen, script_names))

        return table.append_column(
            "script_conformity", pa.array(scores, type=pa.float64())
        )
