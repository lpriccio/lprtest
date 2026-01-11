#!/usr/bin/env python3
"""
Analyze a concept to find the most activated neurons.

Usage:
    python analyze_concept.py --concept dogs
    python analyze_concept.py --concept dogs --top-n 200
    python analyze_concept.py --file data/concepts/custom.txt --name custom
"""

import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import defaultdict
from datetime import datetime
from pathlib import Path

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
CONCEPTS_DIR = "data/concepts"
OUTPUT_DIR = "artifacts/concept_neurons"


class ActivationTracker:
    """Track activations across multiple forward passes."""

    def __init__(self, model):
        self.model = model
        self.activations = defaultdict(list)
        self.hooks = []

    def register_hooks(self):
        """Register forward hooks on all attention projections."""
        num_layers = len(self.model.model.layers)

        for layer_idx in range(num_layers):
            layer = self.model.model.layers[layer_idx]

            for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                proj = getattr(layer.self_attn, proj_name)
                hook = proj.register_forward_hook(
                    self._make_hook(layer_idx, proj_name)
                )
                self.hooks.append(hook)

    def _make_hook(self, layer_idx, proj_name):
        """Create a hook function for a specific layer and projection."""
        def hook(module, input, output):
            # output shape: [batch_size, seq_len, hidden_dim]
            # Take mean absolute activation across batch and sequence
            activation = output.abs().mean(dim=(0, 1)).detach().cpu()
            key = f"layer_{layer_idx}_{proj_name}"
            self.activations[key].append(activation)
        return hook

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def get_aggregated_activations(self):
        """Aggregate activations across all forward passes."""
        aggregated = {}
        for key, activation_list in self.activations.items():
            stacked = torch.stack(activation_list)
            mean_activation = stacked.mean(dim=0)
            aggregated[key] = mean_activation
        return aggregated

    def find_top_neurons(self, top_k=200):
        """Find the top-k most activated neurons across all layers."""
        aggregated = self.get_aggregated_activations()

        all_neurons = []
        for key, activations in aggregated.items():
            layer_idx, proj_name = self._parse_key(key)
            for neuron_idx, activation_value in enumerate(activations):
                all_neurons.append({
                    'layer': layer_idx,
                    'projection': proj_name,
                    'neuron': neuron_idx,
                    'activation': activation_value.item()
                })

        all_neurons.sort(key=lambda x: x['activation'], reverse=True)
        return all_neurons[:top_k]

    def _parse_key(self, key):
        """Parse key like 'layer_5_q_proj' into (5, 'q_proj')."""
        parts = key.split('_')
        layer_idx = int(parts[1])
        proj_name = '_'.join(parts[2:])
        return layer_idx, proj_name


def load_prompts(file_path):
    """Load prompts from text file."""
    with open(file_path, 'r') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def run_prompt(model, tokenizer, prompt):
    """Run a single prompt through the model (forward pass only)."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model(**inputs)

    return outputs


def save_results(concept_name, top_neurons, prompts, model_name, output_file):
    """Save results to JSON file."""
    results = {
        'concept': concept_name,
        'model': model_name,
        'timestamp': datetime.now().isoformat(),
        'num_prompts': len(prompts),
        'prompts': prompts,
        'top_neurons': top_neurons
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Analyze a concept to find activated neurons')
    parser.add_argument('--concept', type=str,
                        help='Concept name (looks for data/concepts/{concept}.txt)')
    parser.add_argument('--file', type=str,
                        help='Direct path to prompts file (alternative to --concept)')
    parser.add_argument('--name', type=str,
                        help='Concept name for output (required if using --file)')
    parser.add_argument('--top-n', type=int, default=200,
                        help='Number of top neurons to save (default: 200)')
    parser.add_argument('--model', type=str, default=MODEL_NAME,
                        help=f'Model to analyze (default: {MODEL_NAME})')

    args = parser.parse_args()

    # Determine input file and concept name
    if args.concept:
        prompts_file = os.path.join(CONCEPTS_DIR, f"{args.concept}.txt")
        concept_name = args.concept
    elif args.file:
        prompts_file = args.file
        if args.name:
            concept_name = args.name
        else:
            concept_name = Path(args.file).stem
    else:
        parser.error("Either --concept or --file must be specified")

    if not os.path.exists(prompts_file):
        print(f"Error: Prompts file not found: {prompts_file}")
        return 1

    print("=" * 80)
    print(f"ANALYZING CONCEPT: {concept_name}")
    print("=" * 80)

    # Load prompts
    print(f"\nLoading prompts from {prompts_file}...")
    prompts = load_prompts(prompts_file)
    print(f"Loaded {len(prompts)} prompts")

    # Load model
    print(f"\nLoading model {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
    ).to("cuda")
    model.eval()

    # Set up activation tracking
    print("\nRegistering activation hooks...")
    tracker = ActivationTracker(model)
    tracker.register_hooks()

    # Run all prompts
    print(f"\nRunning {len(prompts)} prompts through the model...")
    for i, prompt in enumerate(prompts, 1):
        print(f"  [{i}/{len(prompts)}] {prompt[:50]}...")
        run_prompt(model, tokenizer, prompt)

    # Remove hooks
    tracker.remove_hooks()

    # Find top neurons
    print(f"\nFinding top {args.top_n} activated neurons...")
    top_neurons = tracker.find_top_neurons(top_k=args.top_n)

    # Print summary
    print("\n" + "=" * 80)
    print(f"TOP 20 NEURONS FOR '{concept_name.upper()}'")
    print("=" * 80)
    print(f"{'Rank':<6} {'Layer':<8} {'Projection':<12} {'Neuron':<10} {'Activation':<15}")
    print("-" * 80)

    for rank, neuron in enumerate(top_neurons[:20], 1):
        print(f"{rank:<6} {neuron['layer']:<8} {neuron['projection']:<12} "
              f"{neuron['neuron']:<10} {neuron['activation']:<15.4f}")

    # Save results
    output_file = os.path.join(OUTPUT_DIR, f"{concept_name}.json")
    save_results(concept_name, top_neurons, prompts, args.model, output_file)

    print("\n" + "=" * 80)
    print(f"Saved top {args.top_n} neurons to {output_file}")
    print("=" * 80)

    # Clean up
    del model
    torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    exit(main())
