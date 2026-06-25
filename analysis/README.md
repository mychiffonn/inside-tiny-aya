# Analysis — RQ1 feature taxonomy (blog Phase 1)

Reuses the 4 already-trained SAEs (`Farseen0/tiny-aya-saes`). No crosscoder, no
retraining. Produces the SAE-health table, the language/script/universal feature
breakdown, the per-language dedicated-feature counts, and the cross-variant plot
that the blog draft (`../blog/inside-tiny-aya-draft.md`) slots numbers into.

## Step 1 — extract (needs a CUDA GPU + gated access to the tiny-aya models)

```bash
# extra deps beyond the project (already had torch via sentence-transformers):
uv add sae-lens transformers matplotlib
uv run src/loaders/load_flores.py            # if data/flores/ not present yet
huggingface-cli login                        # gated models — you already have access

uv run python analysis/feature_taxonomy.py extract \
    --variants global fire earth water --n-sentences 1000 --batch-size 16
# writes analysis/out/<variant>_layer28.npz  (per-language firing rates + health)
```

Runtime: ~a few GPU-minutes per variant on an H100. Start with
`--variants global --n-sentences 200` as a smoke test before the full run.

## Step 2 — analyze (pure numpy, runs anywhere)

```bash
uv run python analysis/feature_taxonomy.py analyze
# writes analysis/out/feature_taxonomy_summary.md  + dedicated_features_per_language.png
```

## Notes / assumptions to sanity-check on first run

- Hook = **output of decoder block 28** (a tuple → we take `[0]`). If EV looks
  wrong, double-check this is the residual stream SAELens trained on.
- We feed **raw** residuals to `sae.encode` (weights are fold-normalized).
- **BOS + pad tokens excluded** from feature stats (BOS is an attention sink).
- Only the **61 trained languages** are analyzed (6 African langs absent from
  CulturaX training data are excluded).
- Thresholds (`LANG_SPECIFIC_TAU=0.6`, `SCRIPT_SPECIFIC_TAU=0.5`,
  `NORM_ENTROPY_UNIVERSAL=0.7`) are in the file head — report sensitivity in the
  blog/paper appendix. Script-specificity is **base-rate corrected** (averages
  per-language firing within a script, so Latin's ~40 langs don't swamp it).
```
