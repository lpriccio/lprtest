import os
import json
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path
from glob import glob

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

def modify_single_neuron(model, layer_idx, projection, neuron_idx, value, mode='set', baseline_activation=None):
    """
    Modify weights for a single output neuron.

    Args:
        model: The loaded model
        layer_idx: Which transformer layer (0-31 for Mistral 7B)
        projection: Which projection (q_proj, k_proj, v_proj, o_proj)
        neuron_idx: Which output neuron/dimension to modify
        value: Value to use (meaning depends on mode)
        mode: 'set' to set weights to value, 'add_multiple' to add (value * baseline_activation)
        baseline_activation: Average activation value (required for 'add_multiple' mode)

    Returns:
        Dictionary with original stats for this neuron
    """
    target = get_projection(model, layer_idx, projection)

    # Store original values for this neuron (entire row)
    original_row = target.weight.data[neuron_idx, :].clone()
    original_stats = {
        'min': original_row.min().item(),
        'max': original_row.max().item(),
        'mean': original_row.mean().item(),
        'std': original_row.std().item(),
    }
    print(f"{mode} neuron {neuron_idx} in layer {layer_idx} {projection}")
    if mode == 'set':
        # Set all weights for this output neuron to the value
        target.weight.data[neuron_idx, :] = value
    elif mode == 'add_multiple':
        if baseline_activation is None:
            raise ValueError("baseline_activation required for 'add_multiple' mode")
        # Add (multiplier * baseline_activation) to existing weights
        target.weight.data[neuron_idx, :] += (value * baseline_activation)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return original_stats

def modify_attention_weights(model, layer_idx=0, projection="q_proj", mode="max"):
    """
    Modify all attention weights in a specific layer.

    Args:
        model: The loaded model
        layer_idx: Which transformer layer to modify (0-31 for Mistral 7B)
        projection: Which attention projection to modify (q_proj, k_proj, v_proj, o_proj)
        mode: How to modify - "max", "zero", "ones", "random", or a specific float value
    """
    target = get_projection(model, layer_idx, projection)
    original_data = target.weight.data.clone()

    if mode == "max":
        target.weight.data.fill_(target.weight.data.max().item())
    elif mode == "zero":
        target.weight.data.zero_()
    elif mode == "ones":
        target.weight.data.fill_(1.0)
    elif mode == "random":
        target.weight.data.normal_(mean=0.0, std=10.0)
    elif isinstance(mode, (int, float)):
        target.weight.data.fill_(mode)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"Modified layer {layer_idx}, {projection}:")
    print(f"  Original: min={original_data.min():.4f}, max={original_data.max():.4f}, mean={original_data.mean():.4f}")
    print(f"  New: min={target.weight.data.min():.4f}, max={target.weight.data.max():.4f}, mean={target.weight.data.mean():.4f}")

def generate_text(model, tokenizer, prompt, max_tokens=100, temperature=1.0):
    """Generate text with the (possibly modified) model."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }

    # Enable sampling if temperature > 0
    if temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def print_model_architecture(model):
    """Print dimensions of all projection layers in a nice table."""
    print(f"\n{'='*100}")
    print("MODEL ARCHITECTURE")
    print(f"{'='*100}")
    print(f"{'Layer':<8} {'q_proj':<20} {'k_proj':<20} {'v_proj':<20} {'o_proj':<20}")
    print(f"{'-'*100}")

    num_layers = len(model.model.layers)
    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx]

        q_shape = tuple(layer.self_attn.q_proj.weight.shape)
        k_shape = tuple(layer.self_attn.k_proj.weight.shape)
        v_shape = tuple(layer.self_attn.v_proj.weight.shape)
        o_shape = tuple(layer.self_attn.o_proj.weight.shape)

        print(f"{layer_idx:<8} {str(q_shape):<20} {str(k_shape):<20} {str(v_shape):<20} {str(o_shape):<20}")

    print(f"{'='*100}\n")

def load_neurons_from_json(json_path, top_n=20):
    """
    Load top N neurons from a dog_neurons JSON file.

    Args:
        json_path: Path to JSON file (can be pattern like "artifacts/dog_neurons_*.json")
        top_n: Number of top neurons to load

    Returns:
        List of neuron dicts with layer, projection, neuron, activation
    """
    # Handle glob patterns
    if '*' in json_path:
        files = glob(json_path)
        if not files:
            raise FileNotFoundError(f"No files matching {json_path}")
        # Use most recent
        json_path = max(files, key=os.path.getmtime)
        print(f"Using most recent file: {json_path}")

    with open(json_path, 'r') as f:
        data = json.load(f)

    top_neurons = data['top_neurons'][:top_n]

    print(f"\nLoaded {len(top_neurons)} neurons from {json_path}")
    print(f"Based on {data['num_prompts']} prompts")

    return top_neurons

def modify_neuron_batch(model, neurons, value, mode='set'):
    """
    Modify a batch of neurons (possibly across different layers/projections).

    Args:
        model: The model
        neurons: List of dicts with 'layer', 'projection', 'neuron', and optionally 'activation' keys
        value: Value to use (meaning depends on mode)
        mode: 'set' to set weights, 'add_multiple' to add multiples of baseline activation
    """
    for neuron in neurons:
        baseline_activation = neuron.get('activation', None) if mode == 'add_multiple' else None
        modify_single_neuron(
            model,
            layer_idx=neuron['layer'],
            projection=neuron['projection'],
            neuron_idx=neuron['neuron'],
            value=value,
            mode=mode,
            baseline_activation=baseline_activation
        )

def main():
    parser = argparse.ArgumentParser(description='Modify specific neurons and observe model behavior')
    parser.add_argument('--json', type=str, default="artifacts/dog_neurons_*.json",
                        help='Path to neuron JSON file (supports wildcards). Use "none" for manual mode.')
    parser.add_argument('--top-n', type=int, default=20,
                        help='Number of top neurons to modify from JSON (default: 20)')
    parser.add_argument('--prompt', type=str, default="What sort of pet should I get?",
                        help='Test prompt to use')
    parser.add_argument('--values', type=str, default="default,-1,-0.5,0.5,1,2",
                        help='Comma-separated test values. For add_multiple mode: multipliers (default: default,-1,-0.5,0.5,1,2). For set mode: fixed values.')
    parser.add_argument('--temperature', type=float, default=0.0,
                        help='Sampling temperature (0 for greedy, default: 0.0)')
    parser.add_argument('--max-tokens', type=int, default=150,
                        help='Maximum tokens to generate (default: 150)')
    parser.add_argument('--mode', type=str, default='add_multiple', choices=['set', 'add_multiple'],
                        help='Modification mode: "set" (fixed values) or "add_multiple" (multiples of baseline activation, default)')

    args = parser.parse_args()

    # Parse test values
    test_values = []
    for val in args.values.split(','):
        val = val.strip()
        if val.lower() == 'default':
            test_values.append('default')
        else:
            test_values.append(float(val))

    # Handle "none" for manual mode
    NEURON_JSON = None if args.json.lower() == "none" else args.json

    # Manual specification (used if NEURON_JSON is None)
    TARGET_LAYER = 31
    TARGET_PROJECTION = "o_proj"
    TARGET_NEURONS = range(2070, 2071)

    print("="*80)
    print("NEURON MODIFICATION EXPERIMENT")
    print("="*80)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    # Load neurons from JSON or use manual specification
    if NEURON_JSON is not None:
        print(f"\nLoading neurons from JSON...")
        neurons_to_modify = load_neurons_from_json(NEURON_JSON, top_n=args.top_n)

        # Print summary
        print(f"\nTop {len(neurons_to_modify)} neurons to modify:")
        print(f"{'Rank':<6} {'Layer':<8} {'Projection':<12} {'Neuron':<10} {'Activation':<15}")
        print("-"*80)
        for i, n in enumerate(neurons_to_modify[:10], 1):
            print(f"{i:<6} {n['layer']:<8} {n['projection']:<12} "
                  f"{n['neuron']:<10} {n['activation']:<15.4f}")
        if len(neurons_to_modify) > 10:
            print(f"... and {len(neurons_to_modify) - 10} more")

    else:
        print("\nUsing manual neuron specification...")
        neurons_to_modify = [
            {'layer': TARGET_LAYER, 'projection': TARGET_PROJECTION, 'neuron': n}
            for n in TARGET_NEURONS
        ]
        print(f"Layer: {TARGET_LAYER}, Projection: {TARGET_PROJECTION}")
        print(f"Neurons: {len(neurons_to_modify)} total")

    print(f"\n{'='*80}\n")

    # Iterate over each test value
    for test_value in test_values:
        # Reload model for each test value
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
        ).to("cuda")
        model.eval()

        print(f"\n{'-'*80}")
        if test_value == "default":
            print(f"VALUE: {test_value} (unmodified)")
        else:
            if args.mode == 'set':
                print(f"VALUE: {test_value} (setting neurons to fixed value)")
            else:
                print(f"MULTIPLIER: {test_value}x (adding {test_value} * baseline_activation)")
            print(f"Modifying {len(neurons_to_modify)} neurons...")
            modify_neuron_batch(model, neurons_to_modify, test_value, mode=args.mode)
            print(f"  Modified {len(neurons_to_modify)} neurons")

        print(f"{'-'*80}")
        result = generate_text(model, tokenizer, args.prompt,
                              max_tokens=args.max_tokens,
                              temperature=args.temperature)
        print(result)
        print()

        # Clean up
        del model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
