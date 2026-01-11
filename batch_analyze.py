#!/usr/bin/env python3
"""
Batch analyze all concepts in data/concepts/ directory.

Usage:
    python batch_analyze.py
    python batch_analyze.py --top-n 200
    python batch_analyze.py --concepts dogs,cats,coffee
"""

import os
import argparse
import subprocess
import sys
from pathlib import Path

CONCEPTS_DIR = "data/concepts"
OUTPUT_DIR = "artifacts/concept_neurons"


def get_all_concepts():
    """Get all concept names from the concepts directory."""
    concepts = []
    for file in Path(CONCEPTS_DIR).glob("*.txt"):
        concepts.append(file.stem)
    return sorted(concepts)


def get_analyzed_concepts():
    """Get concepts that have already been analyzed."""
    analyzed = []
    for file in Path(OUTPUT_DIR).glob("*.json"):
        analyzed.append(file.stem)
    return analyzed


def main():
    parser = argparse.ArgumentParser(description='Batch analyze all concepts')
    parser.add_argument('--top-n', type=int, default=200,
                        help='Number of top neurons to save per concept (default: 200)')
    parser.add_argument('--concepts', type=str,
                        help='Comma-separated list of concepts to analyze (default: all)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip concepts that have already been analyzed')
    parser.add_argument('--model', type=str, default="mistralai/Mistral-7B-Instruct-v0.3",
                        help='Model to analyze')

    args = parser.parse_args()

    # Determine which concepts to analyze
    if args.concepts:
        concepts = [c.strip() for c in args.concepts.split(',')]
    else:
        concepts = get_all_concepts()

    if not concepts:
        print(f"No concept files found in {CONCEPTS_DIR}/")
        return 1

    # Filter out existing if requested
    if args.skip_existing:
        analyzed = get_analyzed_concepts()
        concepts = [c for c in concepts if c not in analyzed]
        if not concepts:
            print("All concepts have already been analyzed.")
            return 0

    print("=" * 80)
    print("BATCH CONCEPT ANALYSIS")
    print("=" * 80)
    print(f"\nConcepts to analyze: {', '.join(concepts)}")
    print(f"Top-N neurons: {args.top_n}")
    print(f"Model: {args.model}")
    print(f"Output directory: {OUTPUT_DIR}/")
    print()

    # Analyze each concept
    for i, concept in enumerate(concepts, 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{len(concepts)}] Analyzing: {concept}")
        print(f"{'='*80}")

        cmd = [
            sys.executable, "analyze_concept.py",
            "--concept", concept,
            "--top-n", str(args.top_n),
            "--model", args.model
        ]

        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))

        if result.returncode != 0:
            print(f"Error analyzing {concept}, return code: {result.returncode}")
            # Continue with other concepts

    # Summary
    print("\n" + "=" * 80)
    print("BATCH ANALYSIS COMPLETE")
    print("=" * 80)

    analyzed = get_analyzed_concepts()
    print(f"\nAnalyzed concepts ({len(analyzed)}):")
    for concept in sorted(analyzed):
        output_file = os.path.join(OUTPUT_DIR, f"{concept}.json")
        size = os.path.getsize(output_file) / 1024  # KB
        print(f"  - {concept}: {size:.1f} KB")

    return 0


if __name__ == "__main__":
    exit(main())
