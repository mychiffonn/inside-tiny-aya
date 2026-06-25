"""Inside Tiny Aya — blog-first Modal pipeline (Stage 0.1 @ L28 + Stage 1 E1–E5).

Wraps the existing `analysis/` code and persists EVERYTHING to the `tiny-aya-cache`
volume so the deferred solo paper reuses it ("pay once"). Nothing here is Stage 2
(no crosscoders / baselines / extra layers).

SETUP (no spend):
  modal token set --token-id ak-… --token-secret as-…
  modal secret create tiny-aya HF_TOKEN=hf_… COHERE_API_KEY=cohere_…
  # accept the FLORES+ terms once at https://huggingface.co/datasets/openlanguagedata/flores_plus
  # and request access to the gated CohereLabs/tiny-aya-* models.

RUN (spends GPU/API):
  modal run -m modal_app --stage smoke                 # cheap end-to-end check (~50 sentences)
  modal run -m modal_app --stage all --n-sentences 1000
  modal run -m modal_app --stage extract               # just S0.1 (firing rates + raw acts)
  modal run -m modal_app --stage analyze               # E2/E3 figures from cached .npz

PULL RESULTS:
  modal volume get tiny-aya-cache out ./analysis/out

Layout on the volume (mounted at /cache):
  /cache/data/flores/flores_devtest.parquet   (probe set)
  /cache/hf/…                                  (gated model + SAE downloads, persisted)
  /cache/out/…                                 (blog artifacts: .npz, summary.md, F1–F4, cards, vignette)
  /cache/acts/tiny-aya-{base,global,fire,earth,water}_L28/{lang}.npy + {lang}_meta.parquet
"""

from __future__ import annotations

import modal

CACHE = "/cache"
GPU = "A100-40GB"

# NOTE on pins: sae-lens==6.39.0 matches the version that produced the SAE artifacts
# (from the repo cfg.json) — keep it. The models load via trust_remote_code (Cohere2),
# so if the transformers==5.3.0 pin ever conflicts with sae-lens at build time, drop the
# transformers pin and let pip resolve — remote code supplies the model class.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "git")
    .pip_install(
        "torch==2.10.0",
        "sae-lens==6.39.0",
        "transformers==5.3.0",
        "datasets==4.8.2",
        "sentence-transformers==5.3.0",
        "huggingface-hub",
        "numpy",
        "pandas",
        "pyarrow",
        "openai",
        "fasttext-wheel",
        "sacrebleu",
        "regex",
        "matplotlib",
        "tqdm",
    )
    .env(
        {
            "TINY_AYA_DATA_DIR": f"{CACHE}/data",
            "TINY_AYA_OUT_DIR": f"{CACHE}/out",
            "HF_HOME": f"{CACHE}/hf",
            "HF_HUB_CACHE": f"{CACHE}/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    # local code last (runtime mount): makes `src` and `analysis` importable in-container.
    .add_local_python_source("src", "analysis")
)

app = modal.App("tiny-aya-blog", image=image)
vol = modal.Volume.from_name("tiny-aya-cache", create_if_missing=True)
secret = modal.Secret.from_name("tiny-aya")  # must contain HF_TOKEN + COHERE_API_KEY

VARIANTS = ["global", "fire", "earth", "water"]
ACTS_DIR = f"{CACHE}/acts"


# =============================================================================
# Stage 0: data + activations
# =============================================================================
@app.function(volumes={CACHE: vol}, secrets=[secret], timeout=3600)
def prepare_data() -> None:
    """Download FLORES-200 devtest to the volume (one-time)."""
    from src.processors.flores import prepare_flores

    prepare_flores()  # writes $TINY_AYA_DATA_DIR/flores/flores_devtest.parquet
    vol.commit()


@app.function(gpu=GPU, volumes={CACHE: vol}, secrets=[secret], timeout=7200)
def extract_variant(variant: str, n_sentences: int = 1000, batch_size: int = 16, cache_acts: bool = True) -> dict:
    """S0.1 + E1–E3 inputs for one variant: firing-rate .npz (+ optional raw L28 acts)."""
    from analysis import feature_taxonomy as ft

    ft.extract(
        [variant], n_sentences=n_sentences, batch_size=batch_size, health_batches=20,
        acts_dir=ACTS_DIR if cache_acts else None,
    )
    vol.commit()
    return {"variant": variant, "done": True}


@app.function(gpu=GPU, volumes={CACHE: vol}, secrets=[secret], timeout=7200)
def cache_base_acts(n_sentences: int = 1000, batch_size: int = 16) -> dict:
    """S0.1 raw L28 residuals for the base model (no SAE) — paper reuse only."""
    from analysis import feature_taxonomy as ft

    ft.cache_base_activations(n_sentences=n_sentences, batch_size=batch_size, acts_dir=ACTS_DIR)
    vol.commit()
    return {"variant": "base", "done": True}


# =============================================================================
# Stage 1: gate, taxonomy, interpretation, vignette
# =============================================================================
@app.function(volumes={CACHE: vol}, timeout=600)
def gate() -> dict:
    """E1 health gate.

    Hard criteria (decide whether the SAE is usable for the taxonomy):
      - EV >= 0.7      reconstruction quality; low EV would implicate the L28 hook / SAE id.
      - dead < 0.5     most features alive; >= 50% dead means the SAE collapsed.
    L0 is a sparsity *descriptor*, not a hard gate: these SAEs are BatchTopK (train k=64)
    saved as JumpReLU, whose learned thresholds fire looser at inference, so a healthy SAE
    routinely shows L0 well above 64. We accept a wide band [20, 256] and only note when L0
    runs denser than the training k rather than failing on it alone.
    """
    import glob
    import json
    import os

    import numpy as np

    out_dir = os.environ.get("TINY_AYA_OUT_DIR", f"{CACHE}/out")
    verdict: dict = {}
    files = sorted(glob.glob(f"{out_dir}/*_layer28.npz"))
    if not files:
        print("No *_layer28.npz found — run extract first.")
        return verdict
    for f in files:
        d = np.load(f, allow_pickle=True)
        h = json.loads(str(d["health"]))
        ev, l0, dead = h["explained_variance"], h["mean_l0"], h["dead_feature_frac"]
        reasons = []
        if ev < 0.7:
            reasons.append("EV<0.7 (reconstruction too low — check L28 hook / SAE id)")
        if dead >= 0.5:
            reasons.append("dead>=50% (SAE collapsed)")
        if not (20 <= l0 <= 256):
            reasons.append(f"L0 {l0:.0f} outside [20,256]")
        ok = not reasons
        note = "  (note: L0 looser than train k=64 — expected for JumpReLU conversion)" if ok and l0 > 96 else ""
        name = os.path.basename(f).replace("_layer28.npz", "")
        verdict[name] = {"EV": round(ev, 3), "L0": round(l0, 1), "dead": round(dead, 3), "pass": bool(ok)}
        status = "PASS" if ok else "FAIL — " + "; ".join(reasons)
        print(f"  {name:<8} EV={ev:.3f} L0={l0:.1f} dead={dead:.1%} -> {status}{note}")
    return verdict


@app.function(volumes={CACHE: vol}, timeout=1200)
def analyze_and_figures() -> None:
    """E2/E3: classify features, write summary + per-feature labels + F1/F2."""
    from analysis import feature_taxonomy as ft

    ft.analyze()
    vol.commit()


@app.function(gpu=GPU, volumes={CACHE: vol}, secrets=[secret], timeout=3600)
def auto_interp_fn(variant: str = "global", n_features: int = 16, top_k: int = 12, n_sentences: int = 200) -> None:
    """E4: thin Cohere auto-interp on ~n_features features -> feature_cards.json + F3."""
    from analysis import auto_interp

    auto_interp.run(variant=variant, n_features=n_features, top_k=top_k, n_sentences=n_sentences)
    vol.commit()


@app.function(gpu=GPU, volumes={CACHE: vol}, secrets=[secret], timeout=3600)
def thai_vignette_fn(
    variant: str = "global", n_probes: int = 30, max_new_tokens: int = 256,
    probe_source: str = "instructions", gen_dtype: str = "bfloat16",
) -> None:
    """E5: Thai->Vietnamese collapse vignette -> thai_vignette.json + F4."""
    from analysis import thai_vignette

    thai_vignette.run(
        variant=variant, n_probes=n_probes, max_new_tokens=max_new_tokens,
        probe_source=probe_source, gen_dtype=gen_dtype,
    )
    vol.commit()


@app.function(gpu=GPU, volumes={CACHE: vol}, secrets=[secret], timeout=3600)
def thai_dynamics_fn(
    variant: str = "global", n_probes: int = 30, max_new_tokens: int = 256,
    probe_source: str = "instructions", gen_dtype: str = "bfloat16",
) -> None:
    """E5b: do SAE feature *dynamics* expose degenerate Thai? -> thai_dynamics.json + F5."""
    from analysis import thai_vignette

    thai_vignette.run_dynamics(
        variant=variant, n_probes=n_probes, max_new_tokens=max_new_tokens,
        probe_source=probe_source, gen_dtype=gen_dtype,
    )
    vol.commit()


@app.function(volumes={CACHE: vol}, secrets=[secret], timeout=1800)
def token_fertility_fn() -> dict:
    """Per-language tokenizer fertility (tokens/char, tokens/sentence) on FLORES, to test
    whether the activation-density gradient is just tokenization. -> token_fertility.json."""
    import json
    import os

    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("CohereLabs/tiny-aya-base", trust_remote_code=True)
    df = pd.read_parquet(f"{CACHE}/data/flores/flores_devtest.parquet")
    out: dict = {}
    for lang, sub in df.groupby("language"):
        texts = [t for t in sub["text"].astype(str).tolist() if t.strip()]
        if not texts:
            continue
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        n_tok = sum(len(ids) for ids in enc)
        n_char = sum(len(t) for t in texts)
        out[str(lang)] = {
            "n_sentences": len(texts),
            "tokens_per_sentence": round(n_tok / len(texts), 2),
            "tokens_per_char": round(n_tok / max(n_char, 1), 4),
            "total_tokens": int(n_tok),
        }
    out_dir = os.environ.get("TINY_AYA_OUT_DIR", f"{CACHE}/out")
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/token_fertility.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"-> {out_dir}/token_fertility.json  ({len(out)} languages)")
    vol.commit()
    return out


# =============================================================================
# Orchestration
# =============================================================================
@app.local_entrypoint()
def main(
    stage: str = "all", n_sentences: int = 1000, variant: str = "global",
    cache_acts: bool = True, gen_dtype: str = "bfloat16",
) -> None:
    """stage: all | smoke | data | extract | gate | analyze | interp | vignette | dynamics | tokens"""

    def run_extract(n: int) -> None:
        handles = [extract_variant.spawn(v, n, 16, cache_acts) for v in VARIANTS]
        if cache_acts:
            handles.append(cache_base_acts.spawn(n, 16))
        for h in handles:
            h.get()

    if stage == "smoke":
        print("== SMOKE: global only, 50 sentences ==")
        prepare_data.remote()
        extract_variant.remote("global", 50, 16, cache_acts)
        print(gate.remote())
        analyze_and_figures.remote()
        auto_interp_fn.remote("global", 8, 8, 50)
        thai_vignette_fn.remote("global", 8, 64)
        return

    if stage in ("all", "data"):
        prepare_data.remote()
    if stage in ("all", "extract"):
        run_extract(n_sentences)
    if stage in ("all", "gate"):
        print(gate.remote())
    if stage in ("all", "analyze"):
        analyze_and_figures.remote()
    if stage in ("all", "interp"):
        auto_interp_fn.remote(variant, 16, 12, min(n_sentences, 200))
    if stage in ("all", "vignette"):
        thai_vignette_fn.remote(variant, 30, 256, "instructions", gen_dtype)
    if stage in ("all", "dynamics"):
        thai_dynamics_fn.remote(variant, 30, 256, "instructions", gen_dtype)
    if stage in ("all", "tokens"):
        token_fertility_fn.remote()
