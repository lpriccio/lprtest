#!/usr/bin/env python3
"""
Apply a biaser to a model and test the effects.

Usage:
    python apply_biaser.py --biaser artifacts/biasers/dog_lover.json
    python apply_biaser.py --biaser artifacts/biasers/dog_lover.json --prompt "What pet should I get?"
    python apply_biaser.py --biaser artifacts/biasers/dog_lover.json --multipliers "0,1,2,5"
"""

import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"


def get_projection(model, layer_idx, projection):
    """Get the target projection module."""
    layer = model.model.layers[layer_idx]

    if projection == "q_proj":
        return layer.self_attn.q_proj
    elif projection == "k_proj":
        return layer.self_attn.k_proj
    elif projection == "v_proj":
        return layer.self_attn.v_proj
    elif projection == "o_proj":
        return layer.self_attn.o_proj
    else:
        raise ValueError(f"Unknown projection: {projection}")


def apply_biaser(model, neurons, multiplier):
    """
    Apply a biaser to the model by modifying neuron weights.

    Args:
        model: The loaded model
        neurons: List of neuron dicts with 'layer', 'projection', 'neuron', 'combined_weight'
        multiplier: Scale factor for the biaser
    """
    modifications = 0
    for neuron in neurons:
        target = get_projection(model, neuron['layer'], neuron['projection'])
        adjustment = multiplier * neuron['combined_weight']
        target.weight.data[neuron['neuron'], :] += adjustment
        modifications += 1

    return modifications


def generate_text(model, tokenizer, prompt, max_tokens=150, temperature=0.0):
    """Generate text with the model."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def load_biaser(biaser_path):
    """Load a biaser from JSON file."""
    with open(biaser_path, 'r') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description='Apply a biaser to a model and test')
    parser.add_argument('--biaser', type=str, required=True,
                        help='Path to biaser JSON file')
    parser.add_argument('--prompt', type=str, default="Tell me a story.",
                        help='Test prompt (default: "Tell me a story.")')
    parser.add_argument('--multipliers', type=str, default="0,0.5,1,2",
                        help='Comma-separated multipliers to test (default: 0,0.5,1,2)')
    parser.add_argument('--max-tokens', type=int, default=200,
                        help='Maximum tokens to generate (default: 200)')
    parser.add_argument('--temperature', type=float, default=0.0,
                        help='Sampling temperature (0 for greedy, default: 0)')
    parser.add_argument('--top-n', type=int, default=None,
                        help='Only use top N neurons from biaser (default: all)')
    parser.add_argument('--model', type=str, default=MODEL_NAME,
                        help=f'Model to use (default: {MODEL_NAME})')

    args = parser.parse_args()

    # Load biaser
    print("=" * 80)
    print("APPLYING BIASER")
    print("=" * 80)

    biaser = load_biaser(args.biaser)
    print(f"\nBiaser: {biaser['name']}")
    print(f"Description: {biaser.get('description', 'N/A')}")
    print(f"Components: {biaser['components']}")
    print(f"Total neurons: {biaser['num_neurons']}")

    neurons = biaser['neurons']
    if args.top_n:
        neurons = neurons[:args.top_n]
        print(f"Using top {args.top_n} neurons")

    # Parse multipliers
    multipliers = [float(m.strip()) for m in args.multipliers.split(',')]
    print(f"Multipliers to test: {multipliers}")
    print(f"Prompt: \"{args.prompt}\"")

    # Load tokenizer once
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    # Test each multiplier
    for multiplier in multipliers:
        print(f"\n{'='*80}")
        print(f"MULTIPLIER: {multiplier}x")
        print(f"{'='*80}")

        # Load fresh model
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
        ).to("cuda")
        model.eval()

        if multiplier != 0:
            print(f"Applying biaser ({len(neurons)} neurons)...")
            modifications = apply_biaser(model, neurons, multiplier)
            print(f"Modified {modifications} neurons")

        else:
            print("(baseline - no modifications)")

        print("-" * 80)
        result = generate_text(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature
        )
        print(result)

        # Clean up
        del model
        torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print("COMPLETE")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    exit(main())
