"""Quick sanity check for loading CulturaX parquet files (zipped or unzipped)."""

import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CULTURAX_DIR = DATA_DIR / "culturax"
CULTURAX_ZIP = DATA_DIR / "culturax.zip"

TARGET_TOKENS_PER_LANG = 1_000_000
CJK_NO_SPACE_LANGUAGES: set[str] = {"zh", "ja", "km", "lo", "th", "my"}
LOW_RESOURCE_LANGUAGES: set[str] = {"jv", "yo"}
MISSING_LANGUAGES: set[str] = {"ha", "ig", "sn", "wo", "xh", "zu"}

TINY_AYA_LANGUAGES: list[str] = [
    "en",
    "nl",
    "fr",
    "it",
    "pt",
    "ro",
    "es",
    "cs",
    "pl",
    "uk",
    "ru",
    "el",
    "de",
    "da",
    "sv",
    "no",
    "ca",
    "gl",
    "cy",
    "ga",
    "eu",
    "hr",
    "lv",
    "lt",
    "sk",
    "sl",
    "et",
    "fi",
    "hu",
    "sr",
    "bg",
    "ar",
    "fa",
    "ur",
    "tr",
    "mt",
    "he",
    "hi",
    "mr",
    "bn",
    "gu",
    "pa",
    "ta",
    "te",
    "ne",
    "tl",
    "ms",
    "id",
    "vi",
    "jv",
    "km",
    "th",
    "lo",
    "zh",
    "my",
    "ja",
    "ko",
    "am",
    "ha",
    "ig",
    "mg",
    "sn",
    "sw",
    "wo",
    "xh",
    "yo",
    "zu",
]


def estimate_tokens(text: str, lang: str) -> int:
    """Estimate token count: char/3 for CJK/no-space languages, whitespace split otherwise."""
    if lang in CJK_NO_SPACE_LANGUAGES:
        return len(text) // 3
    return len(text.split())


def _load_parquets_from_dir(directory: Path) -> dict[str, pd.DataFrame]:
    """Load parquet files from a directory."""
    frames: dict[str, pd.DataFrame] = {}
    for pf in sorted(directory.glob("*.parquet")):
        frames[pf.stem] = pd.read_parquet(pf)
    return frames


def _load_parquets_from_zip(zip_path: Path) -> dict[str, pd.DataFrame]:
    """Load parquet files from a zip archive."""
    frames: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".parquet"):
                lang = Path(name).stem
                frames[lang] = pd.read_parquet(BytesIO(zf.read(name)))
    return frames


def load_culturax() -> dict[str, pd.DataFrame]:
    """Load CulturaX parquets from directory or zip, whichever is available."""
    if CULTURAX_DIR.is_dir() and any(CULTURAX_DIR.glob("*.parquet")):
        print(f"Loading from directory: {CULTURAX_DIR}")
        return _load_parquets_from_dir(CULTURAX_DIR)
    if CULTURAX_ZIP.is_file():
        print(f"Loading from zip: {CULTURAX_ZIP}")
        return _load_parquets_from_zip(CULTURAX_ZIP)
    raise FileNotFoundError(
        f"No CulturaX data found at {CULTURAX_DIR} or {CULTURAX_ZIP}"
    )


if __name__ == "__main__":
    frames = load_culturax()
    print(f"Languages loaded: {len(frames)}\n")

    size_by_lang: dict[str, float] = {}
    tokens_by_lang: dict[str, int] = {}

    for lang, df in sorted(frames.items()):
        size_bytes = df.memory_usage(deep=True).sum()
        size_by_lang[lang] = size_bytes / 1024**2

        if "estimated_tokens" in df.columns:
            tokens_by_lang[lang] = int(df["estimated_tokens"].sum())
        else:
            tokens_by_lang[lang] = int(
                df["text"].apply(lambda t, l=lang: estimate_tokens(t, l)).sum()
            )

    total_size_mb = sum(size_by_lang.values())
    print(f"Total in-memory size: {total_size_mb:.1f} MB\n")

    print(f"{'lang':<6} {'size_mb':>8} {'tokens':>12} {'flag':>6}")
    print("-" * 34)
    for lang in sorted(size_by_lang):
        flag = ""
        if lang in LOW_RESOURCE_LANGUAGES:
            flag = "LOW"
        print(
            f"{lang:<6} {size_by_lang[lang]:>7.2f}M {tokens_by_lang[lang]:>12,} {flag:>6}"
        )

    below_target = [
        lang
        for lang, tokens in tokens_by_lang.items()
        if tokens < TARGET_TOKENS_PER_LANG and lang not in LOW_RESOURCE_LANGUAGES
    ]

    expected_langs = set(TINY_AYA_LANGUAGES) - MISSING_LANGUAGES
    missing_files = sorted(expected_langs - set(frames))

    print(
        f"\nLow-resource languages (below target, expected): {sorted(LOW_RESOURCE_LANGUAGES)}"
    )
    print(f"Languages below target (unexpected): {sorted(below_target) or 'none'}")
    print(f"Missing languages: {missing_files or 'none'}")

    if below_target or missing_files:
        print("\nSome languages need reprocessing. Run:")
        if missing_files:
            print(
                f'  uv run python -c "from src.processors.culturax import prepare_culturax; prepare_culturax(languages={missing_files})"'
            )
        if below_target:
            for lang in sorted(below_target):
                print(
                    f"  rm data/culturax/{lang}.parquet  # {tokens_by_lang[lang]:,} tokens, need {TARGET_TOKENS_PER_LANG:,}"
                )
            print(
                f'  uv run python -c "from src.processors.culturax import prepare_culturax; prepare_culturax(languages={sorted(below_target)})"'
            )
    else:
        print("\nAll languages pass the token target (or are flagged low-resource).")
