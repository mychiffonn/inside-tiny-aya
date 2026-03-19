"""CulturaX streaming and sampling for Tiny Aya languages."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import HfFileSystem
from tqdm import tqdm

from src.config import (
    CJK_NO_SPACE_LANGUAGES,
    CULTURAX_DIR,
    CULTURAX_MISSING_LANGUAGES,
    CULTURAX_TARGET_TOKENS_PER_LANG,
    TINY_AYA_LANGUAGES,
)

load_dotenv()
log = logging.getLogger(__name__)

CULTURAX_REPO = "datasets/uonlp/CulturaX"


def estimate_tokens(text: str, lang: str) -> int:
    """Estimate token count: char/3 for CJK/no-space languages, whitespace split otherwise."""
    if lang in CJK_NO_SPACE_LANGUAGES:
        return len(text) // 3
    return len(text.split())


def _sample_language(
    fs: HfFileSystem,
    lang: str,
    target_tokens: int,
) -> Dataset:
    """Stream CulturaX parquet files for a single language until token target is reached.

    Uses HfFileSystem + pyarrow to read remote parquet files because
    load_dataset() fails on CulturaX's legacy loading script in datasets v4+.
    """
    parquet_files = sorted(fs.glob(f"{CULTURAX_REPO}/{lang}/{lang}_part_*.parquet"))
    if not parquet_files:
        log.warning("No parquet files found for %s", lang)
        return Dataset.from_dict(
            {"language": [], "text": [], "url": [], "estimated_tokens": []}
        )

    texts: list[str] = []
    urls: list[str] = []
    token_counts: list[int] = []
    total_tokens = 0

    for pf_path in parquet_files:
        with fs.open(pf_path) as f:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=1024, columns=["text", "url"]):
                batch_texts = batch.column("text")
                batch_urls = batch.column("url")
                for i in range(batch.num_rows):
                    text = batch_texts[i].as_py()
                    n_tokens = estimate_tokens(text, lang)
                    texts.append(text)
                    urls.append(batch_urls[i].as_py())
                    token_counts.append(n_tokens)
                    total_tokens += n_tokens
                    if total_tokens >= target_tokens:
                        break
                if total_tokens >= target_tokens:
                    break
        if total_tokens >= target_tokens:
            break

    log.info("  %s: %d docs, ~%d tokens", lang, len(texts), total_tokens)
    return Dataset.from_dict(
        {
            "language": [lang] * len(texts),
            "text": texts,
            "url": urls,
            "estimated_tokens": token_counts,
        }
    )


def _process_language(
    lang: str,
    target_tokens: int,
    token: str | None,
) -> str | None:
    """Sample a single language and save to parquet. Returns lang on success, None on skip/fail."""
    output_path = CULTURAX_DIR / f"{lang}.parquet"
    if output_path.exists():
        return None

    fs = HfFileSystem(token=token)
    ds = _sample_language(fs, lang, target_tokens)

    if len(ds) == 0:
        log.warning("No data for %s", lang)
        return None

    ds.to_parquet(output_path)
    return lang


def prepare_culturax(
    languages: list[str] | None = None,
    target_tokens: int = CULTURAX_TARGET_TOKENS_PER_LANG,
    max_workers: int = 8,
) -> None:
    """Stream and sample CulturaX data for all Tiny Aya languages.

    Saves per-language parquet files at data/culturax/{lang}.parquet.
    Skips languages that already have output files (for incremental re-runs).
    Uses thread-based parallelism (I/O-bound) to speed up downloads.
    """
    all_langs = languages or TINY_AYA_LANGUAGES
    langs = [l for l in all_langs if l not in CULTURAX_MISSING_LANGUAGES]
    CULTURAX_DIR.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_process_language, lang, target_tokens, token): lang
            for lang in langs
        }
        with tqdm(total=len(futures), desc="CulturaX sampling", unit="lang") as pbar:
            for future in as_completed(futures):
                lang = futures[future]
                try:
                    result = future.result()
                    if result:
                        pbar.set_postfix_str(f"done: {result}")
                except Exception:
                    log.exception("Failed to process %s", lang)
                pbar.update(1)

    log.info("CulturaX complete")
