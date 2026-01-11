#!/usr/bin/env python3
"""
Create a biaser from a linear combination of concept neurons.

Usage:
    python create_biaser.py --name dog_lover --add "dogs:2.0" --add "cats:-0.5"
    python create_biaser.py --name nostalgic_sailor --add "past:1.5" --add "sea:2.0"
    python create_biaser.py --name dog_lover --add "dogs:2" --add "cats:-0.5" --normalize
"""

import os
import json
import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import math

CONCEPT_NEURONS_DIR = "artifacts/concept_neurons"
BIASERS_DIR = "artifacts/biasers"


def load_concept(concept_name):
    """Load concept neurons from JSON file."""
    file_path = os.path.join(CONCEPT_NEURONS_DIR, f"{concept_name}.json")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Concept not found: {file_path}")

    with open(file_path, 'r') as f:
        return json.load(f)


def neuron_key(neuron):
    """Create a unique key for a neuron."""
    return (neuron['layer'], neuron['projection'], neuron['neuron'])


def normalize_activations(neurons):
    """L2 normalize activation values."""
    total = sum(n['activation'] ** 2 for n in neurons)
    norm = math.sqrt(total) if total > 0 else 1.0

    for n in neurons:
        n['activation'] = n['activation'] / norm

    return neurons


def has_opposite_signs(raw_activations):
    """Check if raw activations have both positive and negative values."""
    values = list(raw_activations.values())
    if len(values) < 2:
        return False
    has_positive = any(v > 0 for v in values)
    has_negative = any(v < 0 for v in values)
    return has_positive and has_negative


def combine_concepts(components, top_n=100, normalize=False, opposite_only=False,
                     min_layer=None, max_layer=None):
    """
    Combine multiple concepts with linear coefficients.

    Args:
        components: Dict of {concept_name: coefficient}
        top_n: Number of top neurons to include per concept
        normalize: Whether to L2 normalize each concept first
        opposite_only: Only include neurons where RAW activations have opposite signs
        min_layer: Minimum layer to include (inclusive)
        max_layer: Maximum layer to include (inclusive)

    Returns:
        List of combined neurons with their weighted activations
    """
    # Collect all neurons and their contributions
    neuron_contributions = defaultdict(lambda: {
        'contributions': {},
        'raw_activations': {},
        'combined': 0.0
    })

    for concept_name, coefficient in components.items():
        print(f"  Loading {concept_name} (coeff: {coefficient:+.2f})...")
        concept_data = load_concept(concept_name)
        neurons = concept_data['top_neurons'][:top_n]

        if normalize:
            neurons = normalize_activations(neurons.copy())

        for neuron in neurons:
            # Apply layer filtering
            layer = neuron['layer']
            if min_layer is not None and layer < min_layer:
                continue
            if max_layer is not None and layer > max_layer:
                continue

            key = neuron_key(neuron)
            activation = neuron['activation']
            weighted = coefficient * activation

            neuron_contributions[key]['layer'] = neuron['layer']
            neuron_contributions[key]['projection'] = neuron['projection']
            neuron_contributions[key]['neuron'] = neuron['neuron']
            neuron_contributions[key]['raw_activations'][concept_name] = activation
            neuron_contributions[key]['contributions'][concept_name] = weighted
            neuron_contributions[key]['combined'] += weighted

    # Convert to list and sort by absolute combined weight
    combined_neurons = []
    for key, data in neuron_contributions.items():
        # Filter for opposite signs in RAW activations (before weighting)
        if opposite_only and not has_opposite_signs(data['raw_activations']):
            continue

        combined_neurons.append({
            'layer': data['layer'],
            'projection': data['projection'],
            'neuron': data['neuron'],
            'combined_weight': data['combined'],
            'raw_activations': data['raw_activations'],
            'contributions': data['contributions']
        })

    # Sort by absolute combined weight (strongest effects first)
    combined_neurons.sort(key=lambda x: abs(x['combined_weight']), reverse=True)

    return combined_neurons


def main():
    parser = argparse.ArgumentParser(
        description='Create a biaser from linear combination of concepts',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python create_biaser.py --name dog_lover --add "dogs:2.0" --add "cats:-0.5"
    python create_biaser.py --name caffeinated_sailor --add "coffee:1.5" --add "sea:2.0"
    python create_biaser.py --name happy --add "joy:2" --add "anger:-1" --normalize
    python create_biaser.py --name dog_vs_cat --add "dogs:2" --add "cats:-1" --opposite-only
    python create_biaser.py --name late_layers --add "dogs:2" --min-layer 20 --max-layer 31
        """
    )
    parser.add_argument('--name', type=str, required=True,
                        help='Name for the biaser')
    parser.add_argument('--add', type=str, action='append', required=True,
                        help='Add concept with coefficient, format: "concept:coeff" (can use multiple)')
    parser.add_argument('--description', type=str, default='',
                        help='Optional description for the biaser')
    parser.add_argument('--top-n', type=int, default=100,
                        help='Number of top neurons to use per concept (default: 100)')
    parser.add_argument('--normalize', action='store_true',
                        help='L2 normalize each concept before combining')
    parser.add_argument('--opposite-only', action='store_true',
                        help='Only include neurons where concepts have opposite-sign contributions')
    parser.add_argument('--min-layer', type=int, default=None,
                        help='Minimum layer to include (inclusive)')
    parser.add_argument('--max-layer', type=int, default=None,
                        help='Maximum layer to include (inclusive)')
    parser.add_argument('--output', type=str,
                        help='Output file (default: artifacts/biasers/{name}.json)')

    args = parser.parse_args()

    # Parse components
    components = {}
    for item in args.add:
        if ':' not in item:
            print(f"Error: Invalid format '{item}'. Use 'concept:coefficient'")
            return 1
        concept, coeff = item.rsplit(':', 1)
        try:
            components[concept] = float(coeff)
        except ValueError:
            print(f"Error: Invalid coefficient '{coeff}' for concept '{concept}'")
            return 1

    print("=" * 80)
    print(f"CREATING BIASER: {args.name}")
    print("=" * 80)
    print(f"\nComponents:")
    for concept, coeff in components.items():
        sign = "+" if coeff >= 0 else ""
        print(f"  {sign}{coeff:.2f} * <{concept}>")
    print(f"\nTop-N per concept: {args.top_n}")
    print(f"Normalize: {args.normalize}")
    print(f"Opposite-only: {args.opposite_only}")
    if args.min_layer is not None or args.max_layer is not None:
        layer_range = f"{args.min_layer or 0} - {args.max_layer or 31}"
        print(f"Layer range: {layer_range}")
    print()

    # Combine concepts
    print("Combining concepts...")
    combined_neurons = combine_concepts(
        components, args.top_n, args.normalize,
        opposite_only=args.opposite_only,
        min_layer=args.min_layer,
        max_layer=args.max_layer
    )

    # Create biaser data
    biaser = {
        'name': args.name,
        'description': args.description or f"Linear combination: {', '.join(f'{c}:{v}' for c, v in components.items())}",
        'timestamp': datetime.now().isoformat(),
        'components': components,
        'settings': {
            'top_n_per_concept': args.top_n,
            'normalized': args.normalize,
            'opposite_only': args.opposite_only,
            'min_layer': args.min_layer,
            'max_layer': args.max_layer
        },
        'num_neurons': len(combined_neurons),
        'neurons': combined_neurons
    }

    # Save biaser
    output_file = args.output or os.path.join(BIASERS_DIR, f"{args.name}.json")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(biaser, f, indent=2)

    # Print summary
    print("\n" + "=" * 80)
    print("BIASER CREATED")
    print("=" * 80)
    print(f"\nTotal neurons: {len(combined_neurons)}")
    print(f"\nTop 10 neurons by combined weight:")
    print(f"{'Rank':<6} {'Layer':<8} {'Proj':<10} {'Neuron':<8} {'Combined':<12} {'Contributions'}")
    print("-" * 80)

    for i, n in enumerate(combined_neurons[:10], 1):
        contribs = ', '.join(f"{c}:{v:+.2f}" for c, v in n['contributions'].items())
        print(f"{i:<6} {n['layer']:<8} {n['projection']:<10} {n['neuron']:<8} "
              f"{n['combined_weight']:<+12.4f} {contribs}")

    # Show neurons with opposite effects (if any)
    opposite = [n for n in combined_neurons if
                len(n['contributions']) > 1 and
                any(v > 0 for v in n['contributions'].values()) and
                any(v < 0 for v in n['contributions'].values())]

    if opposite:
        print(f"\nNeurons with competing influences ({len(opposite)}):")
        for n in opposite[:5]:
            contribs = ', '.join(f"{c}:{v:+.2f}" for c, v in n['contributions'].items())
            print(f"  Layer {n['layer']} {n['projection']} neuron {n['neuron']}: {contribs}")

    print(f"\nSaved to: {output_file}")

    return 0


if __name__ == "__main__":
    exit(main())
