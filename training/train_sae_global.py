# ============================================================
# TRAINING SCRIPTS FOR INSIDE TINY AYA SAE PROJECT
# Each script below was used to train one SAE variant
# All trained on Hyperbolic H100 PCIe (80GB) on March 24, 2026
# ============================================================
# To use: copy the relevant section into train_sae.py and run:
#   python3 train_sae.py
# ============================================================


# ==================== GLOBAL ====================
# File: train_sae_global.py

"""
Inside Tiny Aya — SAE-Global Training Script
Run on Hyperbolic H100: python3 train_sae.py
"""

import os
os.environ["WANDB_MODE"] = "disabled"

import torch
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    BatchTopKTrainingSAEConfig,
)

assert torch.cuda.is_available(), "No GPU found!"
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

total_training_steps = 10_000
batch_size = 4096
total_training_tokens = total_training_steps * batch_size

cfg = LanguageModelSAERunnerConfig(
    model_name="CohereLabs/tiny-aya-global",
    model_class_name="AutoModelForCausalLM",
    hook_name="model.layers.28",
    dataset_path="/home/ubuntu/data/culturax_clean",
    is_dataset_tokenized=False,
    streaming=False,
    context_size=256,
    prepend_bos=True,
    sae=BatchTopKTrainingSAEConfig(
        d_in=2048, d_sae=16384, k=64,
        normalize_activations="expected_average_only_in",
    ),
    lr=3e-4, lr_warm_up_steps=1000,
    lr_decay_steps=total_training_steps // 5,
    train_batch_size_tokens=batch_size,
    training_tokens=total_training_tokens,
    n_batches_in_buffer=32, store_batch_size_prompts=8,
    model_from_pretrained_kwargs={"dtype": "bfloat16", "trust_remote_code": True},
    device="cuda", seed=42, dtype="bfloat16",
    n_checkpoints=2, checkpoint_path="checkpoints",
)

print("=" * 60)
print("Starting SAE-GLOBAL training")
print(f"  Model: CohereLabs/tiny-aya-global")
print(f"  SAE: BatchTopK, d_in=2048, d_sae=16384, k=64")
print(f"  Steps: {total_training_steps:,}")
print("=" * 60)

sae = LanguageModelSAETrainingRunner(cfg).run()
sae.save_model("sae_tiny_aya_global_layer28")
sae.save_inference_model("sae_tiny_aya_global_layer28_inference")

from sae_lens import SAE
loaded = SAE.load_from_disk("sae_tiny_aya_global_layer28_inference", device="cuda")
print(f"Verified: d_in={loaded.cfg.d_in}, d_sae={loaded.cfg.d_sae}")

import shutil
shutil.make_archive("sae_tiny_aya_global_layer28", "zip", "sae_tiny_aya_global_layer28_inference")
print("✅ Zipped: sae_tiny_aya_global_layer28.zip")
