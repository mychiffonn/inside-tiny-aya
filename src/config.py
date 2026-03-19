"""Language mappings, paths, and constants for Tiny Aya data preparation."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FLORES_DIR = DATA_DIR / "flores"
CULTURAX_DIR = DATA_DIR / "culturax"

FLORES_DATASET_ID = "openlanguagedata/flores_plus"
CULTURAX_DATASET_ID = "uonlp/CulturaX"

FLORES_SPLIT = "devtest"
CULTURAX_TARGET_TOKENS_PER_LANG = 1_000_000

TINY_AYA_GLOBAL_MODEL = "CohereLabs/tiny-aya-global"
TINY_AYA_WATER_MODEL = "CohereLabs/tiny-aya-water"
TINY_AYA_EARTH_MODEL = "CohereLabs/tiny-aya-earth"
TINY_AYA_FIRE_MODEL = "CohereLabs/tiny-aya-fire"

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
ISO1_TO_FLORES_CONFIG: dict[str, str] = {
    "en": "eng_Latn",
    "nl": "nld_Latn",
    "fr": "fra_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "ro": "ron_Latn",
    "es": "spa_Latn",
    "cs": "ces_Latn",
    "pl": "pol_Latn",
    "uk": "ukr_Cyrl",
    "ru": "rus_Cyrl",
    "el": "ell_Grek",
    "de": "deu_Latn",
    "da": "dan_Latn",
    "sv": "swe_Latn",
    "no": "nob_Latn",
    "ca": "cat_Latn",
    "gl": "glg_Latn",
    "cy": "cym_Latn",
    "ga": "gle_Latn",
    "eu": "eus_Latn",
    "hr": "hrv_Latn",
    "lv": "lvs_Latn",
    "lt": "lit_Latn",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "et": "ekk_Latn",
    "fi": "fin_Latn",
    "hu": "hun_Latn",
    "sr": "srp_Cyrl",
    "bg": "bul_Cyrl",
    "ar": "arb_Arab",
    "fa": "pes_Arab",
    "ur": "urd_Arab",
    "tr": "tur_Latn",
    "mt": "mlt_Latn",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ne": "npi_Deva",
    "tl": "fil_Latn",
    "ms": "zsm_Latn",
    "id": "ind_Latn",
    "vi": "vie_Latn",
    "jv": "jav_Latn",
    "km": "khm_Khmr",
    "th": "tha_Thai",
    "lo": "lao_Laoo",
    "zh": "cmn_Hans",
    "my": "mya_Mymr",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "am": "amh_Ethi",
    "ha": "hau_Latn",
    "ig": "ibo_Latn",
    "mg": "plt_Latn",
    "sn": "sna_Latn",
    "sw": "swh_Latn",
    "wo": "wol_Latn",
    "xh": "xho_Latn",
    "yo": "yor_Latn",
    "zu": "zul_Latn",
}

CJK_NO_SPACE_LANGUAGES: set[str] = {"zh", "ja", "km", "lo", "th", "my"}

CULTURAX_MISSING_LANGUAGES: set[str] = {"ha", "ig", "sn", "wo", "xh", "zu"}
CULTURAX_LOW_RESOURCE_LANGUAGES: set[str] = {"jv", "yo"}

CULTURAX_DOWNLOADED_LANGUAGES: set[str] = {
    p.stem for p in CULTURAX_DIR.glob("*.parquet")
}
