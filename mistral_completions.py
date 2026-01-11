"""
Mistral-7B Base Model - Text Completion Demo

Uses the base model (not instruct) for raw text completions.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "mistralai/Mistral-7B-v0.1"


def load_model():
    """Load Mistral-7B base model and tokenizer."""
    print(f"Loading {MODEL_ID}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    ).to("cuda")

    return model, tokenizer


def complete(model, tokenizer, prompt: str, max_new_tokens: int = 2400) -> str:
    """Generate a completion for the given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            #typical_p=0.95,
            top_p=0.90,
            repetition_penalty=2.26,
            min_new_tokens=2*max_new_tokens//13,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens (skip the prompt)
    completion = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return completion


def main():
    model, tokenizer = load_model()

    print("\n" + "=" * 60)
    print("Mistral-7B Base Model - Interactive Completions")
    print("Type your prompt and press Enter. Ctrl+C to exit.")
    print("=" * 60)

    while True:
        try:
            print("\n")
            prompt = input("[PROMPT] > ")
            if not prompt.strip():
                continue

            print("\n[COMPLETION]")
            completion = complete(model, tokenizer, prompt)
            print(completion)
            print("\n" + "-" * 40)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == "__main__":
    main()
