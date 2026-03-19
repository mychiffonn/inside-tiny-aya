"""Generate a small sample from tiny-aya-global for judge testing."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "CohereLabs/tiny-aya-global"
# "CohereLabs/tiny-aya-global"
# "CohereLabs/tiny-aya-water"
# "CohereLabs/tiny-aya-earth"
# "CohereLabs/tiny-aya-fire"

OUTPUT = Path("output/judge_test.jsonl")

PROMPTS = [
    {
        "language": "en",
        "prompt": "What is the capital of France?",
        "reference": "The capital of France is Paris.",
    },
    {
        "language": "es",
        "prompt": "¿Cuál es la capital de Francia?",
        "reference": "La capital de Francia es París.",
    },
    {
        "language": "ar",
        "prompt": "\u0645\u0627 \u0647\u064a \u0639\u0627\u0635\u0645\u0629 \u0641\u0631\u0646\u0633\u0627\u061f",
        "reference": "\u0639\u0627\u0635\u0645\u0629 \u0641\u0631\u0646\u0633\u0627 \u0647\u064a \u0628\u0627\u0631\u064a\u0633.",
    },
    {
        "language": "hi",
        "prompt": "\u092b\u094d\u0930\u093e\u0902\u0938 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940 \u0915\u094d\u092f\u093e \u0939\u0948?",
        "reference": "\u092b\u094d\u0930\u093e\u0902\u0938 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940 \u092a\u0947\u0930\u093f\u0938 \u0939\u0948\u0964",
    },
    {
        "language": "ja",
        "prompt": "\u30d5\u30e9\u30f3\u30b9\u306e\u9996\u90fd\u306f\u3069\u3053\u3067\u3059\u304b\uff1f",
        "reference": "\u30d5\u30e9\u30f3\u30b9\u306e\u9996\u90fd\u306f\u30d1\u30ea\u3067\u3059\u3002",
    },
    {
        "language": "zh",
        "prompt": "\u6cd5\u56fd\u7684\u9996\u90fd\u662f\u54ea\u91cc\uff1f",
        "reference": "\u6cd5\u56fd\u7684\u9996\u90fd\u662f\u5df4\u9ece\u3002",
    },
]


def main() -> None:
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16).to(
        device
    )  # type: ignore[arg-type]

    rows = []
    for item in PROMPTS:
        messages = [{"role": "user", "content": item["prompt"]}]
        inputs = tokenizer.apply_chat_template(  # type: ignore[union-attr]
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = inputs["input_ids"].to(device)  # type: ignore[index]

        print(f"[{item['language']}] Generating for: {item['prompt'][:50]}...")
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=128,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        new_tokens = output_ids[0, input_ids.shape[1] :]
        generation: str = tokenizer.decode(new_tokens, skip_special_tokens=True)  # type: ignore[union-attr]
        print(f"         -> {generation[:80]}...")

        rows.append(
            {
                "language": item["language"],
                "prompt": item["prompt"],
                "generation": generation,
                "reference": item["reference"],
            }
        )

    OUTPUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"\nSaved {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
