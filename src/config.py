"""Language mappings, paths, and constants for Tiny Aya data preparation."""

import os
from pathlib import Path
from typing import NamedTuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# DATA_DIR is env-overridable so the Modal pipeline can point data at the
# persistent `tiny-aya-cache` volume (TINY_AYA_DATA_DIR=/cache/data). Falls back
# to the repo-relative default for local runs.
DATA_DIR = Path(os.environ.get("TINY_AYA_DATA_DIR", str(PROJECT_ROOT / "data")))
FLORES_DIR = DATA_DIR / "flores"
CULTURAX_DIR = DATA_DIR / "culturax"

FLORES_DATASET_ID = "openlanguagedata/flores_plus"
CULTURAX_DATASET_ID = "uonlp/CulturaX"
FLORES_SPLIT = "devtest"
CULTURAX_TARGET_TOKENS_PER_LANG = 1_000_000

COHERE_BASE_URL = "https://api.cohere.com/compatibility/v1"


class LangEntry(NamedTuple):
    iso1: str
    flores: str
    fasttext: str | None  # only when fastText label differs from flores
    no_space: bool


# fmt: off
LANGUAGES: tuple[LangEntry, ...] = (
    LangEntry("en", "eng_Latn", None,        False),
    LangEntry("nl", "nld_Latn", None,        False),
    LangEntry("fr", "fra_Latn", None,        False),
    LangEntry("it", "ita_Latn", None,        False),
    LangEntry("pt", "por_Latn", None,        False),
    LangEntry("ro", "ron_Latn", None,        False),
    LangEntry("es", "spa_Latn", None,        False),
    LangEntry("cs", "ces_Latn", None,        False),
    LangEntry("pl", "pol_Latn", None,        False),
    LangEntry("uk", "ukr_Cyrl", None,        False),
    LangEntry("ru", "rus_Cyrl", None,        False),
    LangEntry("el", "ell_Grek", None,        False),
    LangEntry("de", "deu_Latn", None,        False),
    LangEntry("da", "dan_Latn", None,        False),
    LangEntry("sv", "swe_Latn", None,        False),
    LangEntry("no", "nob_Latn", None,        False),
    LangEntry("ca", "cat_Latn", None,        False),
    LangEntry("gl", "glg_Latn", None,        False),
    LangEntry("cy", "cym_Latn", None,        False),
    LangEntry("ga", "gle_Latn", None,        False),
    LangEntry("eu", "eus_Latn", None,        False),
    LangEntry("hr", "hrv_Latn", None,        False),
    LangEntry("lv", "lvs_Latn", None,        False),
    LangEntry("lt", "lit_Latn", None,        False),
    LangEntry("sk", "slk_Latn", None,        False),
    LangEntry("sl", "slv_Latn", None,        False),
    LangEntry("et", "ekk_Latn", "est_Latn",  False),
    LangEntry("fi", "fin_Latn", None,        False),
    LangEntry("hu", "hun_Latn", None,        False),
    LangEntry("sr", "srp_Cyrl", None,        False),
    LangEntry("bg", "bul_Cyrl", None,        False),
    LangEntry("ar", "arb_Arab", None,        False),
    LangEntry("fa", "pes_Arab", None,        False),
    LangEntry("ur", "urd_Arab", None,        False),
    LangEntry("tr", "tur_Latn", None,        False),
    LangEntry("mt", "mlt_Latn", None,        False),
    LangEntry("he", "heb_Hebr", None,        False),
    LangEntry("hi", "hin_Deva", None,        False),
    LangEntry("mr", "mar_Deva", None,        False),
    LangEntry("bn", "ben_Beng", None,        False),
    LangEntry("gu", "guj_Gujr", None,        False),
    LangEntry("pa", "pan_Guru", None,        False),
    LangEntry("ta", "tam_Taml", None,        False),
    LangEntry("te", "tel_Telu", None,        False),
    LangEntry("ne", "npi_Deva", None,        False),
    LangEntry("tl", "fil_Latn", "tgl_Latn",  False),
    LangEntry("ms", "zsm_Latn", None,        False),
    LangEntry("id", "ind_Latn", None,        False),
    LangEntry("vi", "vie_Latn", None,        False),
    LangEntry("jv", "jav_Latn", None,        False),
    LangEntry("km", "khm_Khmr", None,        True),
    LangEntry("th", "tha_Thai", None,        True),
    LangEntry("lo", "lao_Laoo", None,        True),
    LangEntry("zh", "cmn_Hans", "zho_Hans",  True),
    LangEntry("my", "mya_Mymr", None,        True),
    LangEntry("ja", "jpn_Jpan", None,        True),
    LangEntry("ko", "kor_Hang", None,        False),
    LangEntry("am", "amh_Ethi", None,        False),
    LangEntry("ha", "hau_Latn", None,        False),
    LangEntry("ig", "ibo_Latn", None,        False),
    LangEntry("mg", "plt_Latn", None,        False),
    LangEntry("sn", "sna_Latn", None,        False),
    LangEntry("sw", "swh_Latn", None,        False),
    LangEntry("wo", "wol_Latn", None,        False),
    LangEntry("xh", "xho_Latn", None,        False),
    LangEntry("yo", "yor_Latn", None,        False),
    LangEntry("zu", "zul_Latn", None,        False),
)
# fmt: on

TINY_AYA_LANGUAGES: list[str] = [e.iso1 for e in LANGUAGES]
ISO1_TO_FLORES_CONFIG: dict[str, str] = {e.iso1: e.flores for e in LANGUAGES}
FLORES_CONFIG_TO_ISO1: dict[str, str] = {e.flores: e.iso1 for e in LANGUAGES}

_FT_OVERRIDES: dict[str, str] = {e.fasttext: e.iso1 for e in LANGUAGES if e.fasttext}
FASTTEXT_LABEL_TO_ISO1: dict[str, str] = {**FLORES_CONFIG_TO_ISO1, **_FT_OVERRIDES}

CJK_NO_SPACE_LANGUAGES: set[str] = {e.iso1 for e in LANGUAGES if e.no_space}

CULTURAX_MISSING_LANGUAGES: set[str] = {"ha", "ig", "sn", "wo", "xh", "zu"}
CULTURAX_LOW_RESOURCE_LANGUAGES: set[str] = {"jv", "yo"}

CULTURAX_DOWNLOADED_LANGUAGES: set[str] = {
    p.stem for p in CULTURAX_DIR.glob("*.parquet")
}
