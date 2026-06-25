"""Inside Tiny Aya — E4 feature interpretation (thin auto-interp).

For ~16 features picked from the E2 taxonomy (a balanced mix of high-resource and
low-resource language-specific, script-specific, and universal), this:
  1. collects the top-activating FLORES windows for each feature (one GPU pass), and
  2. asks Cohere's `command-a` (via the OpenAI-compat endpoint already used by the
     judge evaluator) for a short natural-language label, delphi-style.

We deliberately use a thin Cohere labeler rather than EleutherAI `delphi` for the
blog: it is cheap, fully reviewable, and runs the moment COHERE_API_KEY is present.
The `feature_cards.json` shape (per-example activating token + value) is kept
delphi-compatible so detection/fuzzing scorers can be bolted on for the paper.

  uv run python analysis/auto_interp.py --variant global --n-features 16
"""

from __future__ import annotations

import heapq
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import feature_taxonomy as ft  # noqa: E402
from src.config import COHERE_BASE_URL  # noqa: E402

# Well-resourced langs present in Tiny Aya (for the "high-resource" card bucket).
HIGH_RESOURCE = ["en", "fr", "es", "de", "ru", "zh", "ar", "hi", "pt", "it", "ja", "ko"]

LABEL_SYSTEM_PROMPT = """\
You are a mechanistic-interpretability researcher labeling a single feature of a
sparse autoencoder trained on a multilingual language model (70+ languages).

You are shown the text snippets that make the feature fire most strongly. In each
snippet the token that triggered the feature is wrapped in «double angle brackets»,
with the activation value in [brackets].

Infer what the feature detects. Be specific and concrete (e.g. a language, a script,
a morpheme, a topic, a punctuation/markup pattern). If it is clearly tied to one
language or writing system, say which.

Respond with ONLY a JSON object:
{"label": "<3-6 word label>", "explanation": "<one sentence>"}
"""


# =============================================================================
# Feature selection (from the persisted E2 labels)
# =============================================================================
def select_features(variant: str = "global", n: int = 16) -> list[dict]:
    """Pick a balanced set of ~n features from `{variant}_feature_labels.npz`."""
    path = ft.OUT_DIR / f"{variant}_feature_labels.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run feature_taxonomy.analyze() first.")
    d = np.load(path, allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    top_lang_idx = d["top_lang_idx"]
    top_script_idx = d["top_script_idx"]
    langs = [str(x) for x in d["langs"]]
    uniq_scripts = [str(x) for x in d["uniq_scripts"]]

    def feat_lang(i: int) -> str:
        return langs[int(top_lang_idx[i])]

    def feat_script(i: int) -> str:
        return uniq_scripts[int(top_script_idx[i])]

    chosen: list[dict] = []
    used: set[int] = set()

    def take_language(pred, k: int) -> None:
        seen: set[str] = set()
        # first pass: distinct languages for diversity
        for i in range(len(labels)):
            if len(seen) >= k:
                break
            if i in used or labels[i] != "language":
                continue
            lg = feat_lang(i)
            if pred(lg) and lg not in seen:
                chosen.append({"feature_idx": i, "taxonomy": "language", "detail": lg})
                used.add(i)
                seen.add(lg)

    def take_simple(label: str, k: int, detail_fn=None) -> None:
        seen: set[str] = set()
        cnt = 0
        for i in range(len(labels)):
            if cnt >= k:
                break
            if i in used or labels[i] != label:
                continue
            detail = detail_fn(i) if detail_fn else "-"
            if detail_fn and detail in seen:  # diversify by detail (e.g. script)
                continue
            chosen.append({"feature_idx": i, "taxonomy": label, "detail": detail})
            used.add(i)
            seen.add(detail)
            cnt += 1

    per_bucket = max(1, n // 4)
    take_language(lambda lg: lg in HIGH_RESOURCE, per_bucket)
    take_language(lambda lg: lg in ft.LOW_RESOURCE, per_bucket)
    take_simple("script", per_bucket, detail_fn=feat_script)
    take_simple("universal", per_bucket)

    # top up to n with any remaining alive features (keep it deterministic)
    for i in range(len(labels)):
        if len(chosen) >= n:
            break
        if i in used or labels[i] in ("dead", "mixed"):
            continue
        detail = feat_lang(i) if labels[i] == "language" else (feat_script(i) if labels[i] == "script" else "-")
        chosen.append({"feature_idx": i, "taxonomy": labels[i], "detail": detail})
        used.add(i)

    # flag a diverse 4 for native-speaker spot-check (one per bucket where possible)
    flagged, seen_tax = 0, set()
    for c in chosen:
        key = (c["taxonomy"], c["detail"] if c["taxonomy"] != "universal" else "-")
        c["spot_check"] = False
        if flagged < 4 and key not in seen_tax:
            c["spot_check"] = True
            seen_tax.add(key)
            flagged += 1
    return chosen[:n]


# =============================================================================
# Top-activating example collection (one GPU pass over a FLORES subset)
# =============================================================================
def collect_top_examples(
    variant: str,
    feature_ids: list[int],
    top_k: int = 12,
    n_sentences: int = 200,
    batch_size: int = 16,
    window: int = 6,
) -> dict[int, list[dict]]:
    """Return {feature_idx: [example, ...]} (top_k by activation, across languages)."""
    import torch

    device = ft.select_device()
    flores = ft._load_flores_with_ids()
    tokenizer, model, layers, sae = ft.load_model_and_sae(variant, device)
    captured, hook = ft.register_layer_hook(layers)

    fid = list(feature_ids)
    fid_t = None  # built lazily on device
    heaps: dict[int, list] = {f: [] for f in fid}
    counter = 0

    try:
        for lang in ft.TRAINED_LANGUAGES:
            sids, texts = flores.get(lang, ([], []))
            texts = texts[:n_sentences]
            for bi in range(0, len(texts), batch_size):
                batch = texts[bi : bi + batch_size]
                enc = tokenizer(
                    batch, return_tensors="pt", padding=True,
                    truncation=True, max_length=ft.CONTEXT_SIZE,
                ).to(device)
                with torch.no_grad():
                    model(**enc)
                    resid = captured["h"]
                    mask = enc["attention_mask"].bool().clone()
                    mask[:, 0] = False
                    if not mask.any():
                        continue
                    valid = resid[mask]
                    feats = sae.encode(valid.float())
                    if fid_t is None:
                        fid_t = torch.tensor(fid, device=feats.device)
                    sel = feats.index_select(1, fid_t).float().cpu().numpy()  # [N, len(fid)]

                ids = enc["input_ids"].cpu()
                mask_np = mask.cpu().numpy()
                # (b, t) for each valid row, in the same row-major order as `valid`
                bt = [(b, t) for b in range(mask_np.shape[0]) for t in range(mask_np.shape[1]) if mask_np[b, t]]
                for row, (b, t) in enumerate(bt):
                    for j, f in enumerate(fid):
                        act = float(sel[row, j])
                        if act <= 0:
                            continue
                        if len(heaps[f]) < top_k or act > heaps[f][0][0]:
                            tok = tokenizer.decode([int(ids[b, t])], skip_special_tokens=False)
                            lo, hi = max(0, t - window), min(int(mask_np.shape[1]), t + window + 1)
                            ctx = tokenizer.decode(ids[b, lo:hi].tolist(), skip_special_tokens=True)
                            payload = {
                                "language": lang,
                                "activation": round(act, 4),
                                "token": tok,
                                "text": tokenizer.decode(ids[b].tolist(), skip_special_tokens=True),
                                "window": ctx,
                            }
                            counter += 1
                            item = (act, counter, payload)
                            if len(heaps[f]) < top_k:
                                heapq.heappush(heaps[f], item)
                            else:
                                heapq.heappushpop(heaps[f], item)
    finally:
        hook.remove()
        del model, sae
        if device == "cuda":
            torch.cuda.empty_cache()

    return {f: [p for _a, _c, p in sorted(heaps[f], key=lambda x: -x[0])] for f in fid}


# =============================================================================
# Cohere labeling (delphi-style prompt over the OpenAI-compat endpoint)
# =============================================================================
def _cohere_client():
    from openai import OpenAI

    api_key = os.environ.get("COHERE_API_KEY", "")
    if not api_key:
        raise ValueError("COHERE_API_KEY environment variable not set")
    return OpenAI(base_url=COHERE_BASE_URL, api_key=api_key)


def label_feature(client, model: str, card: dict, examples: list[dict]) -> dict:
    """Ask the LLM for a label; returns {'label':..., 'explanation':...}."""
    import re

    if not examples:
        return {"label": "(no activations found)", "explanation": "Feature did not fire in the sampled FLORES subset."}

    lines = []
    for ex in examples[:12]:
        w = ex["window"].replace(ex["token"].strip(), f"«{ex['token'].strip()}»", 1) if ex["token"].strip() else ex["window"]
        lines.append(f'- [{ex["activation"]}] ({ex["language"]}) …{w}…')
    user_msg = (
        f"Feature #{card['feature_idx']} (taxonomy guess: {card['taxonomy']}"
        f"{'/' + card['detail'] if card['detail'] != '-' else ''}).\n"
        f"Top-activating snippets:\n" + "\n".join(lines)
    )
    content = ""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": LABEL_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
        )
        content = resp.choices[0].message.content or ""
        cleaned = re.sub(r"```(?:json)?\s*", "", content).strip()
        result = json.loads(cleaned)
        return {"label": str(result["label"]), "explanation": str(result["explanation"])}
    except Exception as e:  # noqa: BLE001 — robust to API/parse hiccups
        return {"label": "(label failed)", "explanation": f"{type(e).__name__}: {e} — raw: {content[:160]}"}


# =============================================================================
# Orchestration + figure
# =============================================================================
def run(
    variant: str = "global",
    n_features: int = 16,
    top_k: int = 12,
    n_sentences: int = 200,
    judge_model: str = "command-a-03-2025",
) -> dict:
    cards = select_features(variant, n_features)
    feature_ids = [c["feature_idx"] for c in cards]
    print(f"E4: interpreting {len(feature_ids)} features of '{variant}': {feature_ids}")

    examples = collect_top_examples(variant, feature_ids, top_k=top_k, n_sentences=n_sentences)

    client = _cohere_client()
    for c in cards:
        ex = examples.get(c["feature_idx"], [])
        lab = label_feature(client, judge_model, c, ex)
        c["autointerp_label"] = lab["label"]
        c["explanation"] = lab["explanation"]
        c["examples"] = ex
        print(f"  #{c['feature_idx']:>5} [{c['taxonomy']}/{c['detail']}] -> {lab['label']}")

    ft.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ft.OUT_DIR / "feature_cards.json"
    out.write_text(json.dumps({"variant": variant, "cards": cards}, ensure_ascii=False, indent=2))
    print(f"-> {out}")
    _plot_cards(cards, variant)
    return {"variant": variant, "cards": cards}


def _plot_cards(cards: list[dict], variant: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed — skipping F3)")
        return
    from analysis._viz import save_fig

    fig, ax = plt.subplots(figsize=(11, 0.7 * len(cards) + 1))
    ax.axis("off")
    y = len(cards)
    for c in cards:
        star = " ★spot-check" if c.get("spot_check") else ""
        top = c.get("examples", [{}])
        snippet = (top[0].get("window", "") if top else "")[:70].replace("\n", " ")
        ax.text(0.0, y, f"#{c['feature_idx']}  [{c['taxonomy']}/{c['detail']}]{star}",
                fontsize=8, fontweight="bold", va="top", family="monospace")
        ax.text(0.30, y, f"{c.get('autointerp_label', '?')}", fontsize=8, va="top")
        ax.text(0.30, y - 0.45, f"e.g. …{snippet}…", fontsize=6.5, va="top", color="#555555")
        y -= 1
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(cards) + 1)
    ax.set_title(f"F3. Auto-interpreted SAE feature cards — {variant} (layer {ft.LAYER})", fontsize=10)
    fig.tight_layout()
    save_fig(
        fig, ft.OUT_DIR / "feature_cards.png",
        caption=("F3. Auto-interpreted feature cards: feature id, taxonomy bucket, Cohere-generated "
                 "label, and a top-activating example. ★ = flagged for native-speaker spot-check."),
    )
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="global", choices=list(ft.VARIANT_TO_MODEL))
    ap.add_argument("--n-features", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--n-sentences", type=int, default=200)
    ap.add_argument("--judge-model", default="command-a-03-2025")
    args = ap.parse_args()
    run(args.variant, args.n_features, args.top_k, args.n_sentences, args.judge_model)


if __name__ == "__main__":
    main()
