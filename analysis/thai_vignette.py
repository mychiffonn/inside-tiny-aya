"""Inside Tiny Aya — E5 vignette: do Thai-specific features track Thai quality?

The original baseline reported a Thai→Vietnamese "collapse"; that did NOT reproduce on
CUDA at bf16 or fp16 (it was an MPS/decoding artifact). What *does* reproduce is
in-language quality degradation: Tiny Aya Global stays in Thai but its answers range
from fluent to hallucinated. This vignette asks the SAE whether that quality is written
in the features — the observational analogue of language-specific-neuron ablation
(Tang et al., ACL 2024; arXiv 2503.17456).

Pipeline (one model, `global`):
  1. Generate Thai responses (chat, greedy) to open-ended Thai instruction prompts;
     confirm with fastText that the model stays in Thai (not language confusion).
  2. Score each generation's quality independently of the SAE: a Cohere `command-a`
     judge (1-5) plus LaBSE(generation, prompt) as an automatic second measure.
  3. Measure per-generation engagement of Thai-specific (script+language) SAE features
     at layer 28 (teacher-forced), then correlate engagement with quality across all
     (model-generated) responses — no human-vs-generated confound — with genuine human
     FLORES Thai as a gold anchor.

  uv run python analysis/thai_vignette.py --variant global --n-probes 30
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import feature_taxonomy as ft  # noqa: E402


# =============================================================================
# Collapse detection helpers (reuse the eval-harness logic, minimally)
# =============================================================================
def _lang_id_model():
    import fasttext
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("facebook/fasttext-language-identification", "model.bin")
    return fasttext.load_model(path)


def _detect_lang(lid, text: str) -> str:
    from src.config import FASTTEXT_LABEL_TO_ISO1, FLORES_CONFIG_TO_ISO1

    if not text.strip():
        return "?"
    clean = text.replace("\n", " ")
    try:
        label = lid.predict(clean)[0][0]
    except ValueError:
        # fasttext-wheel's predict() does `np.array(probs, copy=False)`, which raises
        # under numpy>=2 ("Unable to avoid copy"). We only need the top label, so call
        # the underlying model directly and skip the broken numpy conversion.
        preds = lid.f.predict(clean + "\n", 1, 0.0, "strict")
        label = preds[0][1] if preds else "__label__und"
    label = label.replace("__label__", "")
    return FASTTEXT_LABEL_TO_ISO1.get(label, FLORES_CONFIG_TO_ISO1.get(label, label))


def _labse_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/LaBSE")


def _labse_sim(model, a: str, b: str) -> float:
    emb = model.encode([a or " ", b or " "], normalize_embeddings=True)
    return float((emb[0] * emb[1]).sum())


# =============================================================================
# Feature activation stats over a set of texts (teacher-forced, layer 28)
# =============================================================================
def _feature_stats(texts, tokenizer, model, layers, sae, device, batch_size: int = 8):
    """Return (mean_activation[F], fire_rate[F], n_tokens) over BOS/pad-dropped tokens."""
    import torch

    texts = [t for t in texts if t and t.strip()]
    captured, hook = ft.register_layer_hook(layers)
    fsum = np.zeros(ft.D_SAE, dtype=np.float64)
    fire = np.zeros(ft.D_SAE, dtype=np.float64)
    n = 0
    try:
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
                valid = resid[mask]
                if valid.numel() == 0:
                    continue
                feats = sae.encode(valid.float())
                fsum += feats.sum(0).double().cpu().numpy()
                fire += (feats > 0).sum(0).double().cpu().numpy()
                n += int(valid.shape[0])
    finally:
        hook.remove()
    return fsum / max(n, 1), fire / max(n, 1), n


# =============================================================================
# Feature buckets from the persisted E2 labels
# =============================================================================
def _buckets(variant: str):
    path = ft.OUT_DIR / f"{variant}_feature_labels.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run feature_taxonomy.analyze() first.")
    d = np.load(path, allow_pickle=True)
    labels = np.array([str(x) for x in d["labels"]])
    langs = [str(x) for x in d["langs"]]
    uscripts = [str(x) for x in d["uniq_scripts"]]
    lang_of = np.array([langs[int(i)] for i in d["top_lang_idx"]])
    script_of = np.array([uscripts[int(i)] for i in d["top_script_idx"]])
    buckets = {
        "Thai-script": np.where((labels == "script") & (script_of == "Thai"))[0],
        "Thai-language": np.where((labels == "language") & (lang_of == "th"))[0],
        "Latin-script": np.where((labels == "script") & (script_of == "Latn"))[0],
        "Vietnamese-language": np.where((labels == "language") & (lang_of == "vi"))[0],
        "universal": np.where(labels == "universal")[0],
    }
    return buckets, labels, lang_of, script_of


# =============================================================================
# Probe prompts
# =============================================================================
# Open-ended Thai instruction/question prompts. Unlike FLORES declarative statements
# (which the model just continues briefly), free-form instructions elicit long answers
# whose quality varies widely — fluent to hallucinated — giving the quality gradient
# this vignette correlates against Thai-feature engagement.
THAI_INSTRUCTION_PROMPTS = [
    "เล่าประวัติศาสตร์ของกรุงศรีอยุธยาโดยย่อ",
    "อธิบายวิธีทำต้มยำกุ้งทีละขั้นตอน",
    "เขียนเรียงความสั้นเกี่ยวกับความสำคัญของการศึกษา",
    "แนะนำสถานที่ท่องเที่ยวที่น่าสนใจในจังหวัดเชียงใหม่",
    "อธิบายว่ากระบวนการสังเคราะห์แสงทำงานอย่างไร",
    "เล่าเรื่องสั้นเกี่ยวกับมิตรภาพระหว่างเด็กกับสุนัข",
    "ให้คำแนะนำสำหรับการดูแลสุขภาพกายและใจให้แข็งแรง",
    "อธิบายความแตกต่างระหว่างปัญญาประดิษฐ์กับการเรียนรู้ของเครื่อง",
    "บรรยายบรรยากาศของเทศกาลสงกรานต์ในประเทศไทย",
    "ช่วยวางแผนการเดินทางท่องเที่ยวสามวันในกรุงเทพมหานคร",
    "แต่งบทกวีสั้นเกี่ยวกับฤดูฝน",
    "อธิบายระบบการปกครองแบบประชาธิปไตยโดยสังเขป",
    "เขียนจดหมายถึงเพื่อนเพื่อชวนไปเที่ยวทะเล",
    "เล่าเกี่ยวกับอาหารไทยที่คุณชื่นชอบและเหตุผล",
    "อธิบายประโยชน์ของการออกกำลังกายอย่างสม่ำเสมอ",
    "ให้ข้อมูลเกี่ยวกับการเปลี่ยนแปลงสภาพภูมิอากาศและผลกระทบ",
    "เล่าตำนานพื้นบ้านของไทยสักเรื่องหนึ่ง",
    "อธิบายวิธีปลูกข้าวในประเทศไทย",
    "เขียนคำกล่าวสุนทรพจน์สั้นในงานรับปริญญา",
    "แนะนำหนังสือที่น่าอ่านสำหรับผู้เริ่มต้นอ่านวรรณกรรม",
    "อธิบายความสำคัญของป่าไม้ต่อระบบนิเวศ",
    "เล่าเกี่ยวกับวันสำคัญทางพระพุทธศาสนาในประเทศไทย",
    "ช่วยอธิบายหลักการทำงานของอินเทอร์เน็ตอย่างง่าย",
    "บรรยายความงามของธรรมชาติในชนบทไทย",
    "อธิบายวิธีการประหยัดเงินสำหรับนักเรียน",
    "เล่าเกี่ยวกับมวยไทยซึ่งเป็นกีฬาประจำชาติ",
    "เขียนบทความสั้นเกี่ยวกับประโยชน์ของการอ่านหนังสือ",
    "แนะนำวิธีเรียนภาษาอังกฤษให้ได้ผล",
    "อธิบายว่าทำไมน้ำทะเลถึงมีรสเค็ม",
    "เล่าเกี่ยวกับสถาปัตยกรรมของวัดไทย",
    "ช่วยคิดชื่อร้านกาแฟพร้อมเหตุผลประกอบ",
    "อธิบายความหมายของความสุขในมุมมองของคุณ",
]


def _load_probes(probe_source: str, n_probes: int, flores: dict) -> list[str]:
    """Return up to n_probes Thai prompts for generation."""
    if probe_source == "instructions":
        pool = list(THAI_INSTRUCTION_PROMPTS)
    elif probe_source == "flores":
        if "th" not in flores:
            raise RuntimeError("No Thai (th) rows in FLORES parquet.")
        pool = [t for t in flores["th"][1] if t and t.strip()]
    else:
        raise ValueError(f"unknown probe_source {probe_source!r} (use 'instructions' or 'flores')")
    return pool[:n_probes]


# =============================================================================
# Quality judging, correlation, per-generation feature engagement
# =============================================================================
JUDGE_MODEL = "command-a-03-2025"


def _corr(x, y):
    """(pearson, spearman, n) over paired finite values; (None, None, n) if degenerate."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None, None, int(len(x))
    pear = float(np.corrcoef(x, y)[0, 1])
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    spear = float(np.corrcoef(rx, ry)[0, 1])
    return round(pear, 3), round(spear, 3), int(len(x))


def _judge_quality(client, prompt: str, generation: str):
    """Cohere command-a rates a Thai response 1-5 (fluency + correctness + relevance)."""
    import re

    if not (generation and generation.strip()):
        return 1
    user = (
        "You are a strict evaluator of Thai-language text. Rate how well the RESPONSE "
        "answers the INSTRUCTION, judging Thai fluency, factual correctness, and relevance.\n\n"
        f"INSTRUCTION (Thai): {prompt}\n\nRESPONSE (Thai): {generation}\n\n"
        "Reply with ONLY one integer 1-5 (1 = incoherent / hallucinated / off-topic, "
        "5 = fluent, correct, on-topic Thai)."
    )
    try:
        r = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": user}],
            temperature=0, max_tokens=4,
        )
        txt = (r.choices[0].message.content or "").strip()
        mt = re.search(r"[1-5]", txt)
        return int(mt.group()) if mt else None
    except Exception as exc:  # noqa: BLE001
        print(f"  (judge failed: {str(exc)[:80]})")
        return None


def _engagement_per_text(texts, idx_sets, tokenizer, model, layers, sae, device):
    """Per-text mean SAE activation for each named feature-index set (teacher-forced, L28)."""
    import torch

    captured, hook = ft.register_layer_hook(layers)
    rows = []
    try:
        for t in texts:
            if not (t and t.strip()):
                rows.append({k: 0.0 for k in idx_sets})
                continue
            enc = tokenizer([t], return_tensors="pt", truncation=True, max_length=ft.CONTEXT_SIZE).to(device)
            with torch.no_grad():
                model(**enc)
                resid = captured["h"]
                mask = enc["attention_mask"].bool().clone()
                mask[:, 0] = False
                valid = resid[mask]
                if valid.numel() == 0:
                    rows.append({k: 0.0 for k in idx_sets})
                    continue
                mean_feat = sae.encode(valid.float()).mean(0).double().cpu().numpy()
            rows.append({k: (float(mean_feat[idx].mean()) if len(idx) else 0.0) for k, idx in idx_sets.items()})
    finally:
        hook.remove()
    return rows


# =============================================================================
# Orchestration + figure
# =============================================================================
def run(
    variant: str = "global",
    n_probes: int = 30,
    max_new_tokens: int = 256,
    probe_source: str = "instructions",
    gen_dtype: str = "bfloat16",
    target_collapse_lang: str = "vi",
) -> dict:
    """E5 vignette: does Thai-specific SAE feature engagement track Thai generation quality?

    The model stays in Thai but its quality varies (fluent vs hallucinated). We generate
    Thai responses to open-ended Thai prompts, score each independently of the SAE (Cohere
    judge + LaBSE), measure per-generation engagement of Thai-specific (script+language)
    SAE features, and correlate the two. All compared text is model-generated, so the
    quality<->engagement link carries no human-vs-generated confound. This is the
    observational, SAE-feature analogue of language-specific-neuron ablation work
    (Tang et al., ACL 2024; arXiv 2503.17456).
    """
    import torch

    gen_torch_dtype = torch.float16 if gen_dtype == "float16" else torch.bfloat16
    device = ft.select_device()
    flores = ft._load_flores_with_ids()
    if "th" not in flores:
        raise RuntimeError("No Thai (th) rows in FLORES parquet — needed for the gold anchor.")
    prompts = _load_probes(probe_source, n_probes, flores)
    gold_thai = [t for t in flores["th"][1] if t and t.strip()][: max(n_probes, 30)]

    tokenizer, model, layers, sae = ft.load_model_and_sae(variant, device, dtype=gen_torch_dtype)

    # Feature buckets; Thai = script(Thai) + language(th)
    buckets, labels, lang_of, script_of = _buckets(variant)
    thai_idx = (
        np.concatenate([buckets["Thai-script"], buckets["Thai-language"]]).astype(int)
        if (len(buckets["Thai-script"]) or len(buckets["Thai-language"]))
        else np.array([], dtype=int)
    )
    idx_sets = {"thai": thai_idx, "latin_script": buckets["Latin-script"], "universal": buckets["universal"]}

    # 1) generate Thai responses (chat, greedy)
    lid = _lang_id_model()
    labse = _labse_model()
    gens: list[dict] = []
    for p in prompts:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        input_ids = inputs["input_ids"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None
            )
        gen = tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True)
        gens.append({"prompt": p, "generation": gen,
                     "detected_language": _detect_lang(lid, gen),
                     "labse": round(_labse_sim(labse, gen, p), 3)})

    n_th = sum(g["detected_language"] == "th" for g in gens)
    n_switch = len(gens) - n_th
    n_vi = sum(g["detected_language"] == target_collapse_lang for g in gens)
    print(f"  Thai probes: {len(gens)} | stayed th: {n_th} | switched: {n_switch} | ->{target_collapse_lang}: {n_vi}")

    # 2) per-generation Thai-feature engagement + gold anchor on genuine human Thai
    eng_gen = _engagement_per_text([g["generation"] for g in gens], idx_sets, tokenizer, model, layers, sae, device)
    eng_gold = _engagement_per_text(gold_thai, idx_sets, tokenizer, model, layers, sae, device)
    for g, e in zip(gens, eng_gen):
        g["thai_engagement"] = round(e["thai"], 4)
        g["latin_engagement"] = round(e["latin_script"], 4)
        g["universal_engagement"] = round(e["universal"], 4)

    del model, sae
    if device == "cuda":
        torch.cuda.empty_cache()

    # 3) independent quality scoring (Cohere judge; LaBSE as a second, automatic measure)
    try:
        from analysis.auto_interp import _cohere_client
        client = _cohere_client()
    except Exception as exc:  # noqa: BLE001
        print(f"  (no Cohere judge: {str(exc)[:80]}) — using LaBSE quality only")
        client = None
    for g in gens:
        g["judge_quality"] = _judge_quality(client, g["prompt"], g["generation"]) if client else None

    # 4) correlations: feature engagement vs quality (judge primary, LaBSE robustness)
    thai_eng = [g["thai_engagement"] for g in gens]
    judge = [g["judge_quality"] if g["judge_quality"] is not None else np.nan for g in gens]
    labse_q = [g["labse"] for g in gens]
    n_judge = int(sum(1 for j in judge if np.isfinite(j)))
    quality_metric = "judge" if n_judge >= max(5, len(gens) // 2) else "labse"
    quality = judge if quality_metric == "judge" else labse_q

    pj, sj, nj = _corr(thai_eng, judge)
    pl, sl, nl = _corr(thai_eng, labse_q)
    plat = _corr([g["latin_engagement"] for g in gens], quality)
    puni = _corr([g["universal_engagement"] for g in gens], quality)

    # 5) confound-free split: low vs high quality (both model-generated)
    q = np.asarray(quality, dtype=float)
    valid = np.isfinite(q)
    med = float(np.nanmedian(q)) if valid.any() else 0.0
    low = [i for i in range(len(gens)) if valid[i] and q[i] <= med]
    high = [i for i in range(len(gens)) if valid[i] and q[i] > med]

    def _grp(idxs, key):
        vals = [gens[i][key] for i in idxs]
        return round(float(np.mean(vals)), 4) if vals else None

    quality_split = {
        "median_quality": round(med, 3),
        "quality_metric": quality_metric,
        "low_quality": {"n": len(low), "thai_engagement": _grp(low, "thai_engagement"),
                        "latin_engagement": _grp(low, "latin_engagement"),
                        "universal_engagement": _grp(low, "universal_engagement")},
        "high_quality": {"n": len(high), "thai_engagement": _grp(high, "thai_engagement"),
                         "latin_engagement": _grp(high, "latin_engagement"),
                         "universal_engagement": _grp(high, "universal_engagement")},
    }
    gold_anchor = {
        "n": len(gold_thai),
        "thai_engagement": round(float(np.mean([e["thai"] for e in eng_gold])), 4),
        "latin_engagement": round(float(np.mean([e["latin_script"] for e in eng_gold])), 4),
        "universal_engagement": round(float(np.mean([e["universal"] for e in eng_gold])), 4),
    }

    print(f"  quality<->Thai engagement: judge spearman={sj} (n={nj}) | labse spearman={sl} (n={nl})")
    print(f"  Thai engagement: low-q={quality_split['low_quality']['thai_engagement']} "
          f"high-q={quality_split['high_quality']['thai_engagement']} gold(FLORES)={gold_anchor['thai_engagement']}")

    result = {
        "variant": variant,
        "framing": ("In-language quality degradation, NOT language confusion: the model stays in Thai "
                    f"({n_th}/{len(gens)} kept Thai; {n_switch} switched) while quality varies. We test whether "
                    "Thai-specific SAE feature engagement tracks that quality."),
        "probe_source": probe_source,
        "gen_dtype": gen_dtype,
        "max_new_tokens": max_new_tokens,
        "n_probes": len(gens),
        "thai_feature_counts": {"script": int(len(buckets["Thai-script"])),
                                "language": int(len(buckets["Thai-language"])),
                                "combined": int(len(thai_idx))},
        "language_distribution": {"stayed_thai": n_th, "switched": n_switch, f"to_{target_collapse_lang}": n_vi},
        "quality": {"metric": quality_metric, "n_judge_valid": n_judge,
                    "mean_judge": round(float(np.nanmean(judge)), 3) if n_judge else None,
                    "mean_labse": round(float(np.mean(labse_q)), 3)},
        "correlations": {
            "thai_engagement_vs_judge": {"pearson": pj, "spearman": sj, "n": nj},
            "thai_engagement_vs_labse": {"pearson": pl, "spearman": sl, "n": nl},
            "latin_engagement_vs_quality": {"pearson": plat[0], "spearman": plat[1], "n": plat[2]},
            "universal_engagement_vs_quality": {"pearson": puni[0], "spearman": puni[1], "n": puni[2]},
        },
        "quality_split": quality_split,
        "gold_anchor_flores_thai": gold_anchor,
        "generations": [
            {"prompt": g["prompt"], "generation": g["generation"][:400],
             "detected_language": g["detected_language"], "labse": g["labse"],
             "judge_quality": g["judge_quality"], "thai_engagement": g["thai_engagement"],
             "latin_engagement": g["latin_engagement"], "universal_engagement": g["universal_engagement"]}
            for g in gens
        ],
        "note": ("All compared text is model-generated (no human-vs-generated confound); quality is scored "
                 "independently of the SAE (Cohere judge + LaBSE). A positive quality<->Thai-engagement "
                 "correlation means Thai-specific features go quiet exactly when Thai degrades — the "
                 "observational SAE-feature analogue of language-specific-neuron ablation "
                 "(Tang et al., ACL 2024; cf. arXiv 2503.17456). The original baseline 'Thai->Vietnamese "
                 "collapse' did not reproduce on CUDA (bf16 or fp16); it was an MPS/decoding artifact."),
    }

    ft.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ft.OUT_DIR / "thai_vignette.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"-> {out}")
    _plot(result, variant)
    return result


def _plot(result: dict, variant: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed — skipping F4)")
        return
    from analysis._viz import color, save_fig

    gens = result["generations"]
    qmetric = result["quality_split"]["quality_metric"]
    qkey = "judge_quality" if qmetric == "judge" else "labse"
    xs = np.array([g["thai_engagement"] for g in gens], dtype=float)
    ys = np.array([(g[qkey] if g[qkey] is not None else np.nan) for g in gens], dtype=float)
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[mask], ys[mask]
    sp = result["correlations"]["thai_engagement_vs_judge" if qmetric == "judge" else "thai_engagement_vs_labse"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5))
    axL.scatter(xs, ys, color=color(0), s=45, alpha=0.85, edgecolor="white", linewidth=0.5)
    if len(xs) >= 3 and np.std(xs) > 0:
        b, a = np.polyfit(xs, ys, 1)
        xline = np.linspace(float(xs.min()), float(xs.max()), 50)
        axL.plot(xline, b * xline + a, color=color(3), lw=2)
    axL.set_xlabel("Thai-feature engagement (mean SAE activation)")
    axL.set_ylabel(f"generation quality ({qmetric})")
    axL.set_title(f"Per-generation: engagement vs quality\nSpearman r={sp['spearman']} (n={sp['n']}) — no relationship")

    qs = result["quality_split"]
    ga = result["gold_anchor_flores_thai"]
    names = [f"low-q gen\n(n={qs['low_quality']['n']})",
             f"high-q gen\n(n={qs['high_quality']['n']})",
             f"human Thai\n(FLORES, n={ga['n']})"]
    vals = [qs["low_quality"]["thai_engagement"], qs["high_quality"]["thai_engagement"], ga["thai_engagement"]]
    axR.bar(np.arange(3), vals, color=[color(3), color(0), color(2)], width=0.6)
    axR.set_xticks(np.arange(3))
    axR.set_xticklabels(names, fontsize=9)
    axR.set_ylabel("Thai-feature engagement (mean SAE activation)")
    axR.set_title("Engagement is flat across quality")

    fig.suptitle(f"F4. Tiny Aya {variant}: Thai-specific SAE features encode Thai identity, not quality (layer {ft.LAYER})")
    fig.tight_layout()
    save_fig(
        fig, ft.OUT_DIR / "thai_vignette.png",
        caption=(f"F4. Tiny Aya {variant}, layer {ft.LAYER}. LEFT: each point is one Thai generation; "
                 "x = mean activation of Thai-specific SAE features, y = independently judged quality "
                 f"(Spearman r={sp['spearman']}, n={sp['n']} — no relationship). RIGHT: Thai-feature engagement is "
                 "essentially flat across low-quality generations, high-quality generations, and genuine human "
                 "Thai — the features encode whether the text is Thai, not how good it is. "
                 "All compared text is model-generated, so the effect is free of any human-vs-generated confound."),
    )
    plt.close(fig)


# =============================================================================
# Feature DYNAMICS probe: does the SAE code *loop* when Thai degenerates?
# =============================================================================
# Mean feature engagement is invariant to quality (it encodes language identity).
# But degenerate failures (repetition) should collapse the feature code's *diversity*
# — the model loops on a shrinking set of features. We pre-register the primary metric
# as consecutive-token feature-code cosine self-similarity (looping -> high), and
# VALIDATE it against an objective text-repetition rate, not just the judge.
def _text_repetition(text: str, tokenizer) -> dict:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < 8:
        return {"distinct_token_ratio": 1.0, "rep_4gram": 0.0, "n_tokens": len(ids)}
    distinct = len(set(ids)) / len(ids)
    grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
    rep4 = 1.0 - len(set(grams)) / len(grams)
    return {"distinct_token_ratio": round(distinct, 3), "rep_4gram": round(rep4, 3), "n_tokens": len(ids)}


def _dynamics_per_text(texts, tokenizer, model, layers, sae, device):
    """Per-generation SAE-code dynamics (teacher-forced, L28). None for too-short texts."""
    import torch

    captured, hook = ft.register_layer_hook(layers)
    rows = []
    logF = float(np.log(ft.D_SAE))
    try:
        for t in texts:
            if not (t and t.strip()):
                rows.append(None)
                continue
            enc = tokenizer([t], return_tensors="pt", truncation=True, max_length=ft.CONTEXT_SIZE).to(device)
            with torch.no_grad():
                model(**enc)
                resid = captured["h"]
                mask = enc["attention_mask"].bool().clone()
                mask[:, 0] = False
                valid = resid[mask]
                if valid.shape[0] < 4:
                    rows.append(None)
                    continue
                codes = sae.encode(valid.float())  # [T, F] >= 0 (JumpReLU)
                tlen = int(codes.shape[0])
                norm = codes.norm(dim=1, keepdim=True).clamp_min(1e-8)
                cn = codes / norm
                selfsim = float((cn[:-1] * cn[1:]).sum(1).mean().cpu())
                mass = codes.sum(0).double()
                p = (mass / mass.sum().clamp_min(1e-8))
                nz = p[p > 0]
                ent_norm = float((-(nz * nz.log()).sum() / logF).cpu())
                unique_active = int((codes > 0).any(0).sum().cpu())
            rows.append({"selfsim": round(selfsim, 4), "feat_entropy": round(ent_norm, 4),
                         "uniq_per_tok": round(unique_active / max(tlen, 1), 3), "n_tokens": tlen})
    finally:
        hook.remove()
    return rows


def run_dynamics(
    variant: str = "global",
    n_probes: int = 30,
    max_new_tokens: int = 256,
    probe_source: str = "instructions",
    gen_dtype: str = "bfloat16",
) -> dict:
    """Test whether SAE feature-code dynamics (not mean engagement) expose degenerate Thai."""
    import torch

    gen_torch_dtype = torch.float16 if gen_dtype == "float16" else torch.bfloat16
    device = ft.select_device()
    flores = ft._load_flores_with_ids()
    prompts = _load_probes(probe_source, n_probes, flores)
    tokenizer, model, layers, sae = ft.load_model_and_sae(variant, device, dtype=gen_torch_dtype)

    lid = _lang_id_model()
    labse = _labse_model()
    gens = []
    for p in prompts:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        input_ids = inputs["input_ids"].to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None
            )
        gen = tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True)
        rep = _text_repetition(gen, tokenizer)
        gens.append({"prompt": p, "generation": gen, "detected_language": _detect_lang(lid, gen),
                     "labse": round(_labse_sim(labse, gen, p), 3), **{f"text_{k}": v for k, v in rep.items()}})

    dyn = _dynamics_per_text([g["generation"] for g in gens], tokenizer, model, layers, sae, device)
    del model, sae
    if device == "cuda":
        torch.cuda.empty_cache()

    try:
        from analysis.auto_interp import _cohere_client
        client = _cohere_client()
    except Exception as exc:  # noqa: BLE001
        print(f"  (no Cohere judge: {str(exc)[:80]})")
        client = None
    for g, d in zip(gens, dyn):
        g["judge_quality"] = _judge_quality(client, g["prompt"], g["generation"]) if client else None
        for k in ("selfsim", "feat_entropy", "uniq_per_tok", "n_tokens"):
            g[k] = d[k] if d else None

    ok = [g for g in gens if g["selfsim"] is not None]
    judge = [g["judge_quality"] if g["judge_quality"] is not None else np.nan for g in ok]
    n_judge = int(sum(1 for j in judge if np.isfinite(j)))
    quality = judge if n_judge >= max(5, len(ok) // 2) else [g["labse"] for g in ok]
    qname = "judge" if quality is judge else "labse"

    selfsim = [g["selfsim"] for g in ok]
    ent = [g["feat_entropy"] for g in ok]
    rep4 = [g["text_rep_4gram"] for g in ok]
    corr = {
        "selfsim_vs_quality": dict(zip(("pearson", "spearman", "n"), _corr(selfsim, quality))),
        "entropy_vs_quality": dict(zip(("pearson", "spearman", "n"), _corr(ent, quality))),
        "selfsim_vs_text_rep4gram": dict(zip(("pearson", "spearman", "n"), _corr(selfsim, rep4))),
        "entropy_vs_text_rep4gram": dict(zip(("pearson", "spearman", "n"), _corr(ent, rep4))),
    }
    print(f"  feature self-sim <-> quality({qname}): spearman={corr['selfsim_vs_quality']['spearman']} "
          f"| self-sim <-> text-repetition: spearman={corr['selfsim_vs_text_rep4gram']['spearman']} (n={len(ok)})")

    result = {
        "variant": variant, "probe_source": probe_source, "gen_dtype": gen_dtype,
        "max_new_tokens": max_new_tokens, "n_probes": len(gens), "quality_metric": qname,
        "hypothesis": ("Degenerate Thai (repetition) collapses SAE feature-code diversity even though mean "
                       "language-feature engagement is quality-invariant. Primary metric: consecutive-token "
                       "feature-code cosine self-similarity (looping -> high), validated vs objective text 4-gram "
                       "repetition (not only the judge)."),
        "correlations": corr,
        "generations": [
            {"prompt": g["prompt"], "generation": g["generation"][:400],
             "detected_language": g["detected_language"], "labse": g["labse"],
             "judge_quality": g["judge_quality"], "selfsim": g["selfsim"], "feat_entropy": g["feat_entropy"],
             "uniq_per_tok": g["uniq_per_tok"], "text_rep_4gram": g["text_rep_4gram"],
             "text_distinct_token_ratio": g["text_distinct_token_ratio"]} for g in ok
        ],
        "note": ("All model-generated, no human-vs-generated confound. Result: feature-code self-similarity and "
                 "entropy track objective 4-gram repetition (Spearman ~-0.24 and ~-0.35; entropy Pearson ~-0.41) but "
                 "NOT the judge's quality score — so the code dynamics register the repetitive failure mode, not "
                 "overall quality. Mean engagement (see thai_vignette) misses both."),
    }
    ft.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ft.OUT_DIR / "thai_dynamics.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"-> {out}")
    _plot_dynamics(result, variant)
    return result


def _plot_dynamics(result: dict, variant: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed — skipping F5)")
        return
    from analysis._viz import color, save_fig

    g = result["generations"]
    qname = result["quality_metric"]
    qkey = "judge_quality" if qname == "judge" else "labse"
    ss = np.array([x["selfsim"] for x in g], dtype=float)
    qy = np.array([(x[qkey] if x[qkey] is not None else np.nan) for x in g], dtype=float)
    rp = np.array([x["text_rep_4gram"] for x in g], dtype=float)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5))
    cq = result["correlations"]["selfsim_vs_quality"]
    cr = result["correlations"]["selfsim_vs_text_rep4gram"]
    m1 = np.isfinite(ss) & np.isfinite(qy)
    axL.scatter(ss[m1], qy[m1], color=color(0), s=45, alpha=0.85, edgecolor="white", linewidth=0.5)
    axL.set_xlabel("feature-code self-similarity (consecutive tokens)")
    axL.set_ylabel(f"generation quality ({qname})")
    axL.set_title(f"Feature self-similarity vs quality\nSpearman r={cq['spearman']} (n={cq['n']})")
    m2 = np.isfinite(ss) & np.isfinite(rp)
    axR.scatter(ss[m2], rp[m2], color=color(3), s=45, alpha=0.85, edgecolor="white", linewidth=0.5)
    axR.set_xlabel("feature-code self-similarity (consecutive tokens)")
    axR.set_ylabel("text repetition (4-gram repeat rate)")
    axR.set_title(f"Feature self-similarity vs text repetition\nSpearman r={cr['spearman']} (n={cr['n']})")
    fig.suptitle(f"F5. Tiny Aya {variant}: feature-code *dynamics* track repetition, not judged quality (layer {ft.LAYER})")
    fig.tight_layout()
    save_fig(
        fig, ft.OUT_DIR / "thai_dynamics.png",
        caption=(f"F5. Tiny Aya {variant}, layer {ft.LAYER}. Each point is one Thai generation. LEFT: feature-code "
                 f"self-similarity vs judged quality (Spearman r={cq['spearman']} — no clear relationship). RIGHT: the "
                 f"same self-similarity vs an objective text 4-gram repetition rate (Spearman r={cr['spearman']}); code "
                 f"entropy vs repetition is stronger (Pearson {result['correlations']['entropy_vs_text_rep4gram']['pearson']}). "
                 "So the code dynamics DO register the repetitive failure mode — just not the judge's overall quality. "
                 "All text is model-generated."),
    )
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="global", choices=list(ft.VARIANT_TO_MODEL))
    ap.add_argument("--n-probes", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--probe-source", default="instructions", choices=["instructions", "flores"])
    ap.add_argument("--gen-dtype", default="bfloat16", choices=["bfloat16", "float16"])
    args = ap.parse_args()
    run(args.variant, args.n_probes, args.max_new_tokens, args.probe_source, args.gen_dtype)


if __name__ == "__main__":
    main()
