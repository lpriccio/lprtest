"""
Interactive Completions with Style-Tuned Mistral-7B

Loads the base model with a LoRA adapter trained on specific text style,
then provides an interactive CLI for text completions.

Usage:
    python completion_chat.py --adapter adapters/feynman-style

    # Without adapter (base model only):
    python completion_chat.py --no-adapter
"""

import os
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel
from threading import Thread

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
DEFAULT_ADAPTER = "adapters/feynman-style"


def load_model(adapter_path: str = None, alpha: int = None):
    """Load base model and optionally apply LoRA adapter."""
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    print(f"Loading base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    ).to("cuda" if torch.cuda.is_available() else "cpu")

    if adapter_path and os.path.exists(adapter_path):
        print(f"Loading LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

        if alpha is not None:
            model.peft_config["default"].lora_alpha = alpha
            r = model.peft_config["default"].r
            print(f"  Alpha override: {alpha} (ratio: {alpha/r})")

    model.eval()
    return model, tokenizer


def complete_streaming(
    model, tokenizer, prompt: str,
    max_new_tokens: int = 512,
    min_new_tokens: int = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    """Generate completion with streaming output."""
    if min_new_tokens is None:
        min_new_tokens = max_new_tokens // 3

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        streamer=streamer,
        pad_token_id=tokenizer.eos_token_id,
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    output = ""
    for text in streamer:
        print(text, end="", flush=True)
        output += text

    thread.join()
    print()
    return output


def complete_batch(
    model, tokenizer, prompt: str,
    max_new_tokens: int = 512,
    min_new_tokens: int = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    """Generate completion without streaming (for environments without threading)."""
    if min_new_tokens is None:
        min_new_tokens = max_new_tokens // 3

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )

    completion = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return completion


def main():
    parser = argparse.ArgumentParser(
        description="Interactive completions with style-tuned Mistral-7B"
    )
    parser.add_argument(
        "--adapter", type=str, default=DEFAULT_ADAPTER,
        help="Path to LoRA adapter directory"
    )
    parser.add_argument(
        "--no-adapter", action="store_true",
        help="Use base model without adapter (for comparison)"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=512,
        help="Maximum tokens to generate (default: 512)"
    )
    parser.add_argument(
        "--min-tokens", type=int, default=None,
        help="Minimum tokens to generate (default: max_tokens // 3)"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature (default: 0.7)"
    )
    parser.add_argument(
        "--top-p", type=float, default=0.9,
        help="Top-p nucleus sampling (default: 0.9)"
    )
    parser.add_argument(
        "--repetition-penalty", type=float, default=1.1,
        help="Repetition penalty (default: 1.1)"
    )
    parser.add_argument(
        "--no-stream", action="store_true",
        help="Disable streaming output"
    )
    parser.add_argument(
        "--alpha", type=int, default=None,
        help="Override LoRA alpha at runtime (default: use trained value)"
    )
    args = parser.parse_args()

    adapter_path = None if args.no_adapter else args.adapter
    model, tokenizer = load_model(adapter_path, args.alpha)

    mode = "base model" if args.no_adapter else f"adapter: {args.adapter}"
    print("\n" + "=" * 60)
    print(f"Mistral-7B Completion Mode ({mode})")
    print("Enter a prompt to continue. Ctrl+C to exit.")
    print("=" * 60)

    while True:
        try:
            print("\n")
            prompt = input("[PROMPT] > ")
            if not prompt.strip():
                continue

            print("\n[COMPLETION]")
            if args.no_stream:
                completion = complete_batch(
                    model, tokenizer, prompt,
                    args.max_tokens, args.min_tokens,
                    args.temperature, args.top_p, args.repetition_penalty
                )
                print(completion)
            else:
                complete_streaming(
                    model, tokenizer, prompt,
                    args.max_tokens, args.min_tokens,
                    args.temperature, args.top_p, args.repetition_penalty
                )

            print("\n" + "-" * 40)

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == "__main__":
    main()
