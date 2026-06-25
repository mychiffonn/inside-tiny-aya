# Running the blog-first pipeline on Modal

The cheap, reusable blog-first slice: **layer 28 + the descriptive analyses (E1–E5)**,
everything persisted to the `tiny-aya-cache` volume so the (deferred) paper reuses it.
Code lives in `modal_app.py` (harness) + `analysis/` (logic). Build is reviewable now; it
runs the moment the secrets below exist.

## 0. One-time prerequisites (no spend)

```bash
# CLI auth
modal token set --token-id ak-… --token-secret as-…

# secret with BOTH keys (names matter: HF_TOKEN, COHERE_API_KEY)
modal secret create tiny-aya HF_TOKEN=hf_… COHERE_API_KEY=cohere_…
```

On the Hugging Face website (once, with the same HF account as the token):
- Accept the terms for the probe set: `openlanguagedata/flores_plus`.
- Request/confirm access to the gated models `CohereLabs/tiny-aya-{base,global,fire,earth,water}`
  and the SAE repo `Farseen0/tiny-aya-saes` (public).

> Security: the keys live only in the Modal secret — never in the repo. Rotate them when the
> project is done.

## 1. Run (spends GPU + a little API)

```bash
# cheap end-to-end smoke test FIRST (global only, 50 sentences) — verifies the SAE load,
# the L28 hook, the health gate, auto-interp, and the Thai vignette before the full spend:
modal run -m modal_app --stage smoke

# full blog slice (4 variants + base raw-act cache, 1000 sentences/lang):
modal run -m modal_app --stage all --n-sentences 1000
```

Per-stage (each reads the volume; safe to re-run):

| stage | what | GPU |
|---|---|---|
| `data` | download FLORES-200 devtest to the volume | CPU |
| `extract` | S0.1: firing-rate `.npz` (E1–E3) + **full raw L28 acts** (base+4, paired) | A100 ×5 (parallel) |
| `gate` | E1 health verdict (EV ≳ 0.7, L0 ≈ 64) | CPU |
| `analyze` | E2/E3 taxonomy → summary.md + feature labels + **F1/F2** | CPU |
| `interp` | E4 auto-interp ~16 features → `feature_cards.json` + **F3** | A100 |
| `vignette` | E5 Thai identity-vs-quality vignette → `thai_vignette.json` + **F4** | A100 |

```bash
modal run -m modal_app --stage extract --n-sentences 1000
modal run -m modal_app --stage analyze
modal run -m modal_app --stage interp --variant global
modal run -m modal_app --stage vignette --variant global
```

Skip the heavy raw-act cache (firing rates only) with `--cache-acts false`.

## 2. Pull the blog artifacts locally

```bash
modal volume get tiny-aya-cache out ./analysis/out
# -> feature_taxonomy_summary.md, *_feature_labels.npz, feature_cards.json,
#    thai_vignette.json, F1–F4 PNGs (+ .alt.txt captions)
```

The numbers for the write-up come from `analysis/out/feature_taxonomy_summary.md`.

## 3. Cost & reuse

- ~A100-hr for the inference sweep + a little Cohere API spend (roughly $15–40).
- The raw L28 residuals (`/cache/acts/tiny-aya-*_L28/{lang}.npy` + `{lang}_meta.parquet`,
  ~35 GB float16) are **paired-by-sentence** across base and the four variants — the planned
  crosscoder model-diffing reads them directly, no re-extraction.

## Notes / gotchas

- **Pin caveat:** the image pins `sae-lens==6.39.0` (matches the SAE artifacts' `cfg.json`).
  If it ever conflicts with `transformers==5.3.0` at build, drop the transformers pin — the
  models load via `trust_remote_code` (Cohere2), which ships the model class.
- **SAE id:** `tiny-aya-{variant}/layer_28` (verified against the live repo; the earlier
  `{variant}/layer_28` in `feature_taxonomy.py` was a bug and is fixed).
- The volume auto-commits on function return; re-runs reuse downloaded weights in `/cache/hf`.
