"""Quick sanity check for loading the Flores devtest parquet."""

from datasets import load_dataset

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

ds = load_dataset(
    "parquet", data_files="data/flores/flores_devtest.parquet", split="train"
)

print(f"Columns: {ds.column_names}")
print(f"Rows: {len(ds)}")

flores_langs = set(ds["language"])
tiny_aya_langs = set(TINY_AYA_LANGUAGES)
print(f"\nUnique languages: {len(flores_langs)}")
print(f"In Flores but not TinyAya: {sorted(flores_langs - tiny_aya_langs)}")
print(f"In TinyAya but not Flores: {sorted(tiny_aya_langs - flores_langs)}")
