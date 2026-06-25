"""Inside Tiny Aya — RQ1 feature taxonomy + cross-variant teaser (blog Phase 1).

Reuses the four already-trained SAEs (no crosscoder, no retraining). Two modes
plus a raw-activation cache used by the (deferred) paper:

  # 1) On a CUDA GPU with gated access to the tiny-aya models:
  uv run python analysis/feature_taxonomy.py extract --variants global fire earth water

  # 1b) Cache RAW layer-28 residuals too (paired-by-sentence; reused by crosscoders):
  uv run python analysis/feature_taxonomy.py extract --variants global ... --acts-dir /cache/acts
  uv run python analysis/feature_taxonomy.py base --acts-dir /cache/acts   # base has no SAE

  # 2) Anywhere (pure numpy, reads the .npz written by `extract`):
  uv run python analysis/feature_taxonomy.py analyze

`extract` streams FLORES sentences through each model, captures the layer-28
residual stream, encodes it with that variant's SAE, and accumulates per-language
feature firing rates online (so memory stays ~8 MB regardless of token count).
With `--acts-dir` it ALSO dumps the raw (BOS/pad-dropped) residuals to per-language
shards + meta so the paper's crosscoders read them instead of re-extracting.
`analyze` classifies every feature as language/script/universal and produces the
per-language counts + cross-variant comparison the blog leans on, and persists the
per-feature labels for the auto-interp (E4) and Thai-vignette (E5) steps.

Verified assumptions (checked against the live `Farseen0/tiny-aya-saes` repo):
  - SAE id is `tiny-aya-{variant}/layer_28` (the repo layout), NOT `{variant}/...`.
  - The saved inference SAE has cfg `normalize_activations: "none"` (the training
    `expected_average_only_in` was folded into the weights at save time), so we feed
    RAW residuals to `sae.encode`.
  - hook target is the OUTPUT of decoder block 28; a Cohere2 decoder layer returns a
    tuple, so we take output[0].
  - BOS (position 0) and pad tokens are excluded from feature stats AND the raw cache
    (BOS is an attention sink that would swamp the "universal" bucket).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# --- shared config (no torch needed for `analyze`) ---------------------------
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    CULTURAX_MISSING_LANGUAGES,
    FLORES_DIR,
    ISO1_TO_FLORES_CONFIG,
    TINY_AYA_LANGUAGES,
)

# OUT_DIR is env-overridable so Modal can write to the `tiny-aya-cache` volume
# (TINY_AYA_OUT_DIR=/cache/out); falls back to the repo-relative default locally.
OUT_DIR = Path(os.environ.get("TINY_AYA_OUT_DIR", str(Path(__file__).resolve().parent / "out")))
SAE_RELEASE = "Farseen0/tiny-aya-saes"
LAYER = 28
CONTEXT_SIZE = 256
D_SAE = 16384
BASE_MODEL = "CohereLabs/tiny-aya-base"

# The SAEs were trained on 61 languages (CulturaX is missing 6 African langs).
# Features for the missing 6 are untrustworthy, so we exclude them by default.
TRAINED_LANGUAGES = [lang for lang in TINY_AYA_LANGUAGES if lang not in CULTURAX_MISSING_LANGUAGES]

VARIANT_TO_MODEL = {
    "global": "CohereLabs/tiny-aya-global",
    "fire": "CohereLabs/tiny-aya-fire",
    "earth": "CohereLabs/tiny-aya-earth",
    "water": "CohereLabs/tiny-aya-water",
}


def sae_id_for(variant: str) -> str:
    """Subfolder of `Farseen0/tiny-aya-saes` for a variant (verified layout)."""
    return f"tiny-aya-{variant}/layer_{LAYER}"


# Taxonomy thresholds (tune in `analyze`, no re-extraction needed).
MIN_FREQ_SUM = 1e-3      # drop features that almost never fire across all langs
LANG_SPECIFIC_TAU = 0.60    # >=60% of firing mass in one language (conservative)
SCRIPT_SPECIFIC_TAU = 0.50  # >=50% of base-rate-corrected mass in one script
NORM_ENTROPY_UNIVERSAL = 0.70  # normalized entropy over scripts => universal
LOW_RESOURCE = {"yo", "jv", "am", "ha", "ig", "sn", "wo", "xh", "zu", "mg", "ne", "km", "lo", "my"}


def lang_to_script() -> dict[str, str]:
    """iso1 -> script tag parsed from the FLORES config (e.g. hin_Deva -> Deva)."""
    return {lang: ISO1_TO_FLORES_CONFIG[lang].split("_")[1] for lang in ISO1_TO_FLORES_CONFIG}


# =============================================================================
# Shared GPU helpers (used by extract, base cache, E4 auto-interp, E5 vignette)
# =============================================================================
def select_device() -> str:
    import torch

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: no GPU found — extraction will be very slow.")
    return device


def load_model(model_id: str, device: str, dtype=None):
    """Load a tiny-aya model + tokenizer (Cohere2 arch, trust_remote_code).

    dtype defaults to bf16 (matches the SAE training/extraction config). Pass
    torch.float16 to mirror the original baseline generation (fp16/MPS) — precision
    matters for degenerate behaviour like the Thai->Vietnamese language collapse.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype is None:
        dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = (
        AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, trust_remote_code=True)
        .to(device)
        .eval()
    )
    return tokenizer, model, _find_decoder_layers(model)


def load_sae(variant: str, device: str):
    """Load a variant's layer-28 SAE from the verified repo subfolder."""
    from sae_lens import SAE

    sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=sae_id_for(variant), device=device)
    if isinstance(sae, tuple):  # some sae_lens versions return (sae, cfg, sparsity)
        sae = sae[0]
    return sae.to(device).eval()


def load_model_and_sae(variant: str, device: str, dtype=None):
    """Convenience: (tokenizer, model, layers, sae) for a variant."""
    tokenizer, model, layers = load_model(VARIANT_TO_MODEL[variant], device, dtype=dtype)
    return tokenizer, model, layers, load_sae(variant, device)


def register_layer_hook(layers):
    """Forward hook on the OUTPUT of decoder block LAYER; returns (captured, hook)."""
    captured: dict[str, "object"] = {}
    hook = layers[LAYER].register_forward_hook(
        lambda _m, _i, out: captured.__setitem__("h", out[0] if isinstance(out, tuple) else out)
    )
    return captured, hook


def _flush_acts(acts_dir: Path, lang: str, buffers: list, meta: list, acts_dtype: str) -> None:
    """Write one language's raw-residual shard + paired meta to disk."""
    import pandas as pd

    if not buffers:
        return
    arr = np.concatenate(buffers, axis=0).astype(acts_dtype)
    acts_dir.mkdir(parents=True, exist_ok=True)
    np.save(acts_dir / f"{lang}.npy", arr)
    pd.DataFrame(meta, columns=["language", "sentence_id", "token_index"]).to_parquet(
        acts_dir / f"{lang}_meta.parquet", index=False
    )


# =============================================================================
# MODE 1: extract  (requires torch + transformers + sae_lens + a GPU)
# =============================================================================
def _extract_one(
    tokenizer,
    model,
    layers,
    sae,
    device: str,
    flores: dict,
    n_sentences: int,
    batch_size: int,
    health_batches: int,
    acts_dir: Path | None,
    acts_dtype: str,
):
    """Stream FLORES through one model. If `sae`, accumulate firing rates + health;
    if `acts_dir`, dump raw (BOS/pad-dropped) residuals paired-by-sentence.

    Returns (freq, langs, health) when an SAE is given, else (None, None, None).
    """
    import torch

    captured, hook = register_layer_hook(layers)
    fire_counts = {lang: np.zeros(D_SAE, dtype=np.float64) for lang in TRAINED_LANGUAGES} if sae is not None else None
    token_counts = {lang: 0 for lang in TRAINED_LANGUAGES}
    ev_sum, l0_sum, n_health = 0.0, 0.0, 0

    try:
        for lang in TRAINED_LANGUAGES:
            sids, texts = flores.get(lang, ([], []))
            sids, texts = sids[:n_sentences], texts[:n_sentences]
            if not texts:
                print(f"  {lang}: no FLORES rows, skipping")
                continue
            buffers: list = []
            meta: list = []
            for bi in range(0, len(texts), batch_size):
                batch = texts[bi : bi + batch_size]
                batch_sids = sids[bi : bi + batch_size]
                enc = tokenizer(
                    batch, return_tensors="pt", padding=True,
                    truncation=True, max_length=CONTEXT_SIZE,
                ).to(device)
                with torch.no_grad():
                    model(**enc)
                    resid = captured["h"]  # [B, T, 2048]
                    mask = enc["attention_mask"].bool().clone()
                    mask[:, 0] = False  # drop BOS (attention sink)
                    valid = resid[mask]  # [N, 2048], row-major (b outer, t inner)
                    if valid.numel() == 0:
                        continue
                    if sae is not None:
                        feats = sae.encode(valid.float())  # [N, 16384]
                        fired = feats > 0
                        fire_counts[lang] += fired.sum(0).double().cpu().numpy()
                        token_counts[lang] += int(valid.shape[0])
                        if n_health < health_batches:
                            recon = sae.decode(feats)
                            ev = 1.0 - ((valid.float() - recon).var() / valid.float().var()).item()
                            ev_sum += ev
                            l0_sum += fired.float().sum(1).mean().item()
                            n_health += 1
                    else:
                        token_counts[lang] += int(valid.shape[0])
                    if acts_dir is not None:
                        buffers.append(valid.to(torch.float16).cpu().numpy())
                        mask_np = mask.cpu().numpy()
                        for b in range(mask_np.shape[0]):
                            for k in range(int(mask_np[b].sum())):
                                meta.append((lang, batch_sids[b], k))
            if acts_dir is not None:
                _flush_acts(acts_dir, lang, buffers, meta, acts_dtype)
            print(f"  {lang}: {token_counts[lang]:>7,} tokens")
    finally:
        hook.remove()

    if sae is None:
        return None, None, None

    langs = [lang for lang in TRAINED_LANGUAGES if token_counts[lang] > 0]
    freq = np.stack([fire_counts[lang] / max(token_counts[lang], 1) for lang in langs])  # [L, F]
    health = {
        "explained_variance": ev_sum / max(n_health, 1),
        "mean_l0": l0_sum / max(n_health, 1),
        "dead_feature_frac": float((freq.sum(0) == 0).mean()),
        "n_languages": len(langs),
        "total_tokens": int(sum(token_counts.values())),
    }
    return freq, langs, health


def extract(
    variants: list[str],
    n_sentences: int,
    batch_size: int,
    health_batches: int,
    acts_dir: str | None = None,
    acts_dtype: str = "float16",
) -> None:
    import torch

    device = select_device()
    flores = _load_flores_with_ids()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        model_id = VARIANT_TO_MODEL[variant]
        print(f"\n{'=' * 60}\n{variant}  ({model_id})  sae={sae_id_for(variant)}\n{'=' * 60}")

        tokenizer, model, layers, sae = load_model_and_sae(variant, device)
        adir = (Path(acts_dir) / f"tiny-aya-{variant}_L{LAYER}") if acts_dir else None
        freq, langs, health = _extract_one(
            tokenizer, model, layers, sae, device, flores,
            n_sentences, batch_size, health_batches, adir, acts_dtype,
        )

        del model, sae
        if device == "cuda":
            torch.cuda.empty_cache()

        out = OUT_DIR / f"{variant}_layer{LAYER}.npz"
        np.savez_compressed(out, freq=freq, langs=np.array(langs), health=json.dumps(health))
        print(f"  -> {out}")
        if adir is not None:
            print(f"  -> raw acts: {adir}")
        print(f"  health: EV={health['explained_variance']:.3f} "
              f"L0={health['mean_l0']:.1f} dead={health['dead_feature_frac']:.1%}")


def cache_base_activations(
    n_sentences: int,
    batch_size: int,
    acts_dir: str,
    acts_dtype: str = "float16",
) -> None:
    """Cache raw layer-28 residuals for the BASE model (no SAE => firing rates).

    Paired-by-sentence with the variant shards: same tokenizer + same FLORES rows
    + same BOS/pad masking => row i of base/{lang}.npy aligns with row i of any
    variant/{lang}.npy (the invariant the paper's crosscoders rely on).
    """
    import torch

    device = select_device()
    flores = _load_flores_with_ids()
    print(f"\n{'=' * 60}\nbase  ({BASE_MODEL})  acts-only\n{'=' * 60}")

    tokenizer, model, layers = load_model(BASE_MODEL, device)
    adir = Path(acts_dir) / f"tiny-aya-base_L{LAYER}"
    _extract_one(
        tokenizer, model, layers, None, device, flores,
        n_sentences, batch_size, 0, adir, acts_dtype,
    )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"  -> raw acts: {adir}")


def _load_flores_with_ids() -> dict[str, tuple[list, list[str]]]:
    """{lang: (sentence_ids, texts)} from the FLORES devtest parquet.

    Deterministic per-lang order (the parquet row order) so raw-act shards align
    across models.
    """
    import pandas as pd

    path = FLORES_DIR / "flores_devtest.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run prepare_flores() / src/processors/flores.py first.")
    df = pd.read_parquet(path)
    out: dict[str, tuple[list, list[str]]] = {}
    for lang, g in df.groupby("language"):
        out[lang] = (g["sentence_id"].tolist(), g["text"].tolist())
    return out


def _load_flores() -> dict[str, list[str]]:
    """Backward-compatible {lang: texts} view."""
    return {lang: texts for lang, (_sids, texts) in _load_flores_with_ids().items()}


def _find_decoder_layers(model):
    for attr in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("Could not locate decoder layer list on this model.")


# =============================================================================
# MODE 2: analyze  (pure numpy — runs anywhere on the saved .npz files)
# =============================================================================
def _classify(freq: np.ndarray, langs: list[str]) -> dict:
    """Classify each feature from its per-language firing-rate vector."""
    scripts = lang_to_script()
    lang_scripts = np.array([scripts[lang] for lang in langs])

    total = freq.sum(0)  # [F]
    alive = total > MIN_FREQ_SUM

    # Language-specificity is DENSITY-CORRECTED. Languages differ ~7x in mean active
    # features/token at this layer (e.g. Irish ~645 vs Gujarati ~90 for Global). With an
    # uncorrected share (freq/total), a high-density language captures spuriously many
    # "language-specific" features — Irish alone took ~80% of them before this fix. We give
    # each language an equal firing budget (row-normalize) before measuring selectivity, so
    # "specific to L" means "a disproportionate share of L's own budget", not "L fires a lot".
    row = freq.sum(1, keepdims=True)
    freq_dn = np.divide(freq, row, out=np.zeros_like(freq), where=row > 0)  # each lang row sums to 1
    dn_total = freq_dn.sum(0)
    p = np.zeros_like(freq_dn)
    p[:, dn_total > 0] = freq_dn[:, dn_total > 0] / dn_total[dn_total > 0]  # [L, F] density-corrected dist

    top = p.max(0)
    top_lang_idx = p.argmax(0)

    # Script-specificity, BASE-RATE CORRECTED: average the firing rate *per
    # language within each script* rather than summing mass. ~40 of 61 langs are
    # Latin-script, so summed mass would label every broadly-firing feature
    # "Latin-specific" and swallow the universal bucket. Averaging removes that bias.
    uniq_scripts = sorted(set(lang_scripts))
    script_rate = np.stack([freq[lang_scripts == s].mean(0) for s in uniq_scripts])  # [S, F]
    s_total = script_rate.sum(0)
    q = np.zeros_like(script_rate)
    q[:, s_total > 0] = script_rate[:, s_total > 0] / s_total[s_total > 0]  # dist over scripts
    top_script = q.max(0)
    top_script_idx = q.argmax(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_ent = -np.nansum(np.where(q > 0, q * np.log(q), 0.0), axis=0)
    norm_script_ent = s_ent / np.log(len(uniq_scripts))

    labels = np.full(freq.shape[1], "mixed", dtype=object)
    labels[~alive] = "dead"
    is_lang = alive & (top >= LANG_SPECIFIC_TAU)
    is_script = alive & (~is_lang) & (top_script >= SCRIPT_SPECIFIC_TAU)
    is_univ = alive & (~is_lang) & (~is_script) & (norm_script_ent >= NORM_ENTROPY_UNIVERSAL)
    labels[is_lang] = "language"
    labels[is_script] = "script"
    labels[is_univ] = "universal"

    per_lang = {langs[i]: int(((labels == "language") & (top_lang_idx == i)).sum()) for i in range(len(langs))}
    per_script = {uniq_scripts[i]: int(((labels == "script") & (top_script_idx == i)).sum()) for i in range(len(uniq_scripts))}
    counts = {k: int((labels == k).sum()) for k in ["language", "script", "universal", "mixed", "dead"]}
    return {
        "counts": counts,
        "per_lang": per_lang,
        "per_script": per_script,
        "labels": labels,
        "top_lang_idx": top_lang_idx,
        "top_script_idx": top_script_idx,
        "uniq_scripts": uniq_scripts,
    }


def _save_feature_labels(variant: str, res: dict, langs: list[str]) -> None:
    """Persist per-feature labels so E4 (auto-interp) and E5 (vignette) can select
    and interpret features without re-running `analyze`."""
    np.savez_compressed(
        OUT_DIR / f"{variant}_feature_labels.npz",
        labels=res["labels"].astype(str),
        top_lang_idx=res["top_lang_idx"],
        top_script_idx=res["top_script_idx"],
        langs=np.array(langs),
        uniq_scripts=np.array(res["uniq_scripts"]),
    )


def analyze() -> None:
    files = sorted(OUT_DIR.glob(f"*_layer{LAYER}.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz in {OUT_DIR} — run `extract` first.")

    results, dedicated_by_variant = {}, {}
    print(f"\n{'variant':<8} {'EV':>6} {'L0':>6} {'dead':>6} | {'lang':>6} {'script':>7} {'univ':>6} {'mixed':>6}")
    print("-" * 70)
    for f in files:
        variant = f.stem.replace(f"_layer{LAYER}", "")
        d = np.load(f, allow_pickle=True)
        freq, langs = d["freq"], list(d["langs"])
        health = json.loads(str(d["health"]))
        res = _classify(freq, langs)
        # Per-language activation density = mean SAE features active per token (sum of
        # per-language firing rates). Robust, base-rate-free; varies ~7x across languages.
        density = {lang: float(freq[i].sum()) for i, lang in enumerate(langs)}
        results[variant] = {"res": res, "health": health, "langs": langs, "density": density}
        dedicated_by_variant[variant] = res["per_lang"]
        _save_feature_labels(variant, res, langs)
        c = res["counts"]
        print(f"{variant:<8} {health['explained_variance']:>6.3f} {health['mean_l0']:>6.1f} "
              f"{health['dead_feature_frac']:>5.1%} | {c['language']:>6} {c['script']:>7} "
              f"{c['universal']:>6} {c['mixed']:>6}")

    _write_summary(results, dedicated_by_variant)
    _plots(results, dedicated_by_variant)


def _write_summary(results: dict, dedicated: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Inside Tiny Aya — RQ1 Feature Taxonomy (auto-generated)\n"]
    lines.append("## SAE health + feature breakdown\n")
    lines.append("| variant | EV | mean L0 | dead | language | script | universal | mixed |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for v, r in results.items():
        h, c = r["health"], r["res"]["counts"]
        lines.append(f"| {v} | {h['explained_variance']:.3f} | {h['mean_l0']:.1f} | "
                     f"{h['dead_feature_frac']:.1%} | {c['language']} | {c['script']} | {c['universal']} | {c['mixed']} |")

    variants = list(results.keys())

    # Activation density (robust finding): mean SAE features active per token, by language.
    lines.append("\n## Per-language activation density (mean SAE features active / token)\n")
    lines.append("> Robust, base-rate-free. Higher = the model spreads a token across more "
                 "features (less efficient representation). Drives the density-correction in the taxonomy.\n")
    rep = "global" if "global" in results else variants[0]
    dens0 = results[rep].get("density", {})
    dens_langs = sorted(dens0, key=lambda L: -dens0.get(L, 0.0))
    lines.append("| lang | " + " | ".join(variants) + " | low-res |")
    lines.append("|" + "---|" * (len(variants) + 2))
    for lang in dens_langs:
        row = " | ".join(f"{results[v].get('density', {}).get(lang, 0.0):.0f}" for v in variants)
        lines.append(f"| {lang} | {row} | {'★' if lang in LOW_RESOURCE else ''} |")

    lines.append("\n## Per-language dedicated features (density-corrected; cross-variant)\n")
    lines.append("> NOTE: language-specificity is density-corrected (each language given an equal "
                 "firing budget). Low-resource Latin-script languages (esp. Irish/Welsh) remain "
                 "high-activation-density outliers and should be read with care; script-level and "
                 "aggregate counts are more robust than single-language counts.\n")
    all_langs = sorted({lang for dv in dedicated.values() for lang in dv})
    lines.append("| lang | " + " | ".join(variants) + " | low-res |")
    lines.append("|" + "---|" * (len(variants) + 2))
    for lang in all_langs:
        row = " | ".join(str(dedicated[v].get(lang, 0)) for v in variants)
        lines.append(f"| {lang} | {row} | {'★' if lang in LOW_RESOURCE else ''} |")

    (OUT_DIR / "feature_taxonomy_summary.md").write_text("\n".join(lines) + "\n")
    print(f"\n-> {OUT_DIR / 'feature_taxonomy_summary.md'}")


def _plots(results: dict, dedicated: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed — skipping plots; run `uv add matplotlib`)")
        return
    from analysis._viz import color, save_fig

    variants = list(results.keys())
    all_langs = sorted({lang for dv in dedicated.values() for lang in dv})

    # F1 — cross-variant per-language dedicated-feature counts (the headline bars)
    fig, ax = plt.subplots(figsize=(16, 5))
    w = 0.8 / len(variants)
    x = np.arange(len(all_langs))
    for i, v in enumerate(variants):
        ax.bar(x + i * w, [dedicated[v].get(lang, 0) for lang in all_langs], w, label=v, color=color(i))
    ax.set_xticks(x + 0.4)
    ax.set_xticklabels([f"{lang}★" if lang in LOW_RESOURCE else lang for lang in all_langs], rotation=90, fontsize=7)
    ax.set_ylabel("# language-specific features")
    ax.set_title(f"Dedicated features per language across Tiny Aya variants (layer {LAYER})")
    ax.legend()
    fig.tight_layout()
    save_fig(
        fig, OUT_DIR / "dedicated_features_per_language.png",
        caption=(f"F1. Number of language-specific SAE features per language across the four "
                 f"Tiny Aya variants (layer {LAYER}). Bars grouped by language; ★ marks low-resource languages."),
    )
    plt.close(fig)

    # F2 — taxonomy breakdown (stacked language/script/universal/mixed) per variant
    cats = ["language", "script", "universal", "mixed"]
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    bottom = np.zeros(len(variants))
    for j, cat in enumerate(cats):
        vals = np.array([results[v]["res"]["counts"][cat] for v in variants], dtype=float)
        ax2.bar(variants, vals, bottom=bottom, label=cat, color=color(j))
        bottom += vals
    ax2.set_ylabel("# features")
    ax2.set_title(f"SAE feature taxonomy by variant (layer {LAYER})")
    ax2.legend()
    fig2.tight_layout()
    save_fig(
        fig2, OUT_DIR / "feature_taxonomy_breakdown.png",
        caption=(f"F2. Feature taxonomy breakdown per variant at layer {LAYER}: counts of "
                 f"language-specific, script-specific, universal, and mixed features (dead excluded)."),
    )
    plt.close(fig2)

    # F6 — per-language activation density (mean SAE features active / token), the robust
    # representational-effort gradient. Global variant, sorted; colored by tertile.
    rep = "global" if "global" in results else variants[0]
    dens = results[rep].get("density", {})
    if dens:
        items = sorted(dens.items(), key=lambda kv: -kv[1])
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        cols = [color(3) if v >= np.percentile(vals, 66) else (color(2) if v >= np.percentile(vals, 33) else color(0)) for v in vals]
        fig3, ax3 = plt.subplots(figsize=(16, 5))
        ax3.bar(np.arange(len(names)), vals, color=cols)
        ax3.set_xticks(np.arange(len(names)))
        ax3.set_xticklabels([f"{n}★" if n in LOW_RESOURCE else n for n in names], rotation=90, fontsize=7)
        ax3.set_ylabel("mean SAE features active / token")
        ax3.set_title(f"Per-language activation density — {rep} (layer {LAYER})")
        fig3.tight_layout()
        save_fig(
            fig3, OUT_DIR / "activation_density_per_language.png",
            caption=(f"F6. Mean number of SAE features active per token, per language, for the "
                     f"{rep} variant (layer {LAYER}). The model uses a far denser feature code "
                     "for some languages (e.g. Irish ~645) than others (e.g. Gujarati ~90) — a ~7x "
                     "representational-effort gap that is NOT explained by tokenizer fragmentation "
                     "(density vs tokens/char Spearman -0.16). ★ marks low-resource languages."),
        )
        plt.close(fig3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    ex = sub.add_parser("extract", help="GPU: collect activations + encode (writes .npz)")
    ex.add_argument("--variants", nargs="+", default=list(VARIANT_TO_MODEL), choices=list(VARIANT_TO_MODEL))
    ex.add_argument("--n-sentences", type=int, default=1000, help="FLORES sentences per language")
    ex.add_argument("--batch-size", type=int, default=16)
    ex.add_argument("--health-batches", type=int, default=20, help="batches used for EV/L0 metrics")
    ex.add_argument("--acts-dir", default=None, help="if set, also dump raw L28 residual shards here")
    ex.add_argument("--acts-dtype", default="float16", choices=["float16", "float32"])

    bs = sub.add_parser("base", help="GPU: cache raw L28 residuals for the base model (no SAE)")
    bs.add_argument("--n-sentences", type=int, default=1000)
    bs.add_argument("--batch-size", type=int, default=16)
    bs.add_argument("--acts-dir", required=True, help="where to dump raw L28 residual shards")
    bs.add_argument("--acts-dtype", default="float16", choices=["float16", "float32"])

    sub.add_parser("analyze", help="CPU: classify features + write summary/plots from .npz")

    args = ap.parse_args()
    if args.mode == "extract":
        extract(args.variants, args.n_sentences, args.batch_size, args.health_batches, args.acts_dir, args.acts_dtype)
    elif args.mode == "base":
        cache_base_activations(args.n_sentences, args.batch_size, args.acts_dir, args.acts_dtype)
    else:
        analyze()


if __name__ == "__main__":
    main()
