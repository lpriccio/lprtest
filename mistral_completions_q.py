"""
Mistral-7B Base Model - Text Completion Demo (4-bit Quantized)

Uses the base model (not instruct) for raw text completions.
Quantized to 4-bit for ~5GB VRAM usage instead of ~14GB.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "mistralai/Mistral-7B-v0.1"


def load_model():
    """Load Mistral-7B base model and tokenizer (4-bit quantized)."""
    print(f"Loading {MODEL_ID} (4-bit quantized)...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )

    return model, tokenizer


def complete(model, tokenizer, prompt: str, max_new_tokens: int = 1000) -> str:
    """Generate a completion for the given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.4,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens (skip the prompt)
    completion = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return completion


def main():
    model, tokenizer = load_model()

    # Example prompts - base models continue text naturally
    prompts = [
        "The following is the TRUE STORY of how Donald Trump fucked Elon Musk into mindless sexual bliss\n" + "="*80 ,
    ]

    print("\n" + "=" * 60)
    print("Mistral-7B Base Model Completions")
    print("=" * 60)

    for prompt in prompts:
        print(f"\n[PROMPT]\n{prompt}")
        completion = complete(model, tokenizer, prompt)
        print(f"\n[COMPLETION]\n{completion}")
        print("-" * 40)


if __name__ == "__main__":
    main()
