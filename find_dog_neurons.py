import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from collections import defaultdict
from datetime import datetime

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
DOG_PROMPTS_FILE = "data/dog_prompts.txt"
ARTIFACTS_DIR = "artifacts"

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

            # Hook each projection
            for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                proj = getattr(layer.self_attn, proj_name)
                hook = proj.register_forward_hook(
                    self._make_hook(layer_idx, proj_name)
                )
                self.hooks.append(hook)

    def _make_hook(self, layer_idx, proj_name):
        """Create a hook function for a specific layer and projection."""
        def hook(module, input, output):
            # output shape is typically [batch_size, seq_len, hidden_dim]
            # We want to track per-neuron (per output dimension) activations
            # Take mean across batch and sequence dimensions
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
            # Stack all activations and take mean across prompts
            stacked = torch.stack(activation_list)
            mean_activation = stacked.mean(dim=0)
            aggregated[key] = mean_activation
        return aggregated

    def find_top_neurons(self, top_k=100):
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

        # Sort by activation value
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
    """Run a single prompt through the model."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        # We only need the forward pass, not generation
        outputs = model(**inputs)

    return outputs

def save_results(top_neurons, prompts, output_file):
    """Save results to JSON file."""
    results = {
        'timestamp': datetime.now().isoformat(),
        'model': MODEL_NAME,
        'num_prompts': len(prompts),
        'prompts': prompts,
        'top_neurons': top_neurons
    }

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_file}")

def main():
    print("="*80)
    print("FINDING DOG NEURONS")
    print("="*80)

    # Load prompts
    print(f"\nLoading prompts from {DOG_PROMPTS_FILE}...")
    prompts = load_prompts(DOG_PROMPTS_FILE)
    print(f"Loaded {len(prompts)} prompts")

    # Load model
    print(f"\nLoading model {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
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
    print("\nAggregating activations and finding top neurons...")
    top_neurons = tracker.find_top_neurons(top_k=100)

    # Print results
    print("\n" + "="*80)
    print("TOP 20 MOST ACTIVATED NEURONS FOR DOG PROMPTS")
    print("="*80)
    print(f"{'Rank':<6} {'Layer':<8} {'Projection':<12} {'Neuron':<10} {'Activation':<15}")
    print("-"*80)

    for rank, neuron in enumerate(top_neurons[:20], 1):
        print(f"{rank:<6} {neuron['layer']:<8} {neuron['projection']:<12} "
              f"{neuron['neuron']:<10} {neuron['activation']:<15.4f}")

    # Save results
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(ARTIFACTS_DIR, f"dog_neurons_{timestamp}.json")
    save_results(top_neurons, prompts, output_file)

    print("\n" + "="*80)
    print(f"Full results (top 100 neurons) saved to {output_file}")
    print("="*80)

    # Clean up
    del model
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
