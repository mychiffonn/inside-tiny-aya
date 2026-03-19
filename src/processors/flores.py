"""FLORES+ download and preparation for Tiny Aya languages."""

import logging

from datasets import Dataset, concatenate_datasets, load_dataset

from src.config import (
    FLORES_DATASET_ID,
    FLORES_DIR,
    FLORES_SPLIT,
    ISO1_TO_FLORES_CONFIG,
    TINY_AYA_LANGUAGES,
)

log = logging.getLogger(__name__)


def _load_flores_language(lang: str) -> Dataset:
    """Load FLORES+ devtest split for a single language, adding a language column."""
    flores_config = ISO1_TO_FLORES_CONFIG[lang]
    ds = load_dataset(FLORES_DATASET_ID, flores_config, split=FLORES_SPLIT)
    ds = ds.select_columns(["id", "text"]).rename_column("id", "sentence_id")
    return ds.add_column("language", [lang] * len(ds))


def prepare_flores(languages: list[str] | None = None) -> None:
    """Download and combine FLORES+ devtest data for all Tiny Aya languages."""
    langs = languages or TINY_AYA_LANGUAGES
    FLORES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FLORES_DIR / "flores_devtest.parquet"

    datasets: list[Dataset] = []
    for lang in langs:
        if lang not in ISO1_TO_FLORES_CONFIG:
            log.warning("No FLORES+ config for %s, skipping", lang)
            continue
        log.info("Loading FLORES+ %s (%s)", lang, ISO1_TO_FLORES_CONFIG[lang])
        ds = _load_flores_language(lang)
        datasets.append(ds)
        log.info("  %s: %d rows", lang, len(ds))

    combined = concatenate_datasets(datasets)
    combined.to_parquet(output_path)
    log.info(
        "FLORES+ complete: %d rows, %d languages -> %s",
        len(combined),
        len(datasets),
        output_path,
    )
