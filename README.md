# Tiny Aya Expedition: Inside Tiny Aya

## Set up

```bash
uv sync
```

## List of 67 Tiny Aya languages

In [src/config.py](src/config.py):

```python
TINY_AYA_LANGUAGES = ['en', 'nl', 'fr', 'it', 'p!t', 'ro', 'es', 'cs', 'pl', 'uk', 'ru', 'el', 'de', 'da', 'sv', 'no', 'ca', 'gl', 'cy', 'ga', 'eu', 'hr', 'lv', 'lt', 'sk', 'sl', 'et', 'fi', 'hu', 'sr', 'bg', 'ar', 'fa', 'ur', 'tr', 'mt', 'he', 'hi', 'mr', 'bn', 'gu', 'pa', 'ta', 'te', 'ne', 'tl', 'ms', 'id', 'vi', 'jv', 'km', 'th', 'lo', 'zh', 'my', 'ja', 'ko', 'am', 'ha', 'ig', 'mg', 'sn', 'sw', 'wo', 'xh', 'yo', 'zu']
```

## Data Prep

Get data from the [Google Drive](https://drive.google.com/drive/u/0/folders/1FBj_rbVPeUHEK7UYoU10rsycLmtkiVMK) and place them like this

data/
---- culturax/
---- flores/
-------- flores_devtest.parquet

### Flores-200 for cross-lingual sentence learning

```bash
uv run src/loaders/load_flores.py
```

You can also run the processing again:

```bash
uv run src/processors/flores.py
```

### CulturaX subset for SAE training

We need ~50-100M tokens balanced across languages for SAE training data, so sample roughly equal per language. Note that 6 languages are missing from list of 67 TinyAya languages
