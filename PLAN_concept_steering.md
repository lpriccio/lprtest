# Concept Steering System - Design Plan

## Overview

Build a system to discover "concept neurons" in Mistral 7B and create linear combinations ("biasers") to steer model behavior. This is essentially building a **concept algebra** for neural interpretability and steering.

## Core Idea

```
biaser = 2.0 * <dogs> - 0.5 * <cats> + 1.0 * <coffee>
```

Where `<concept>` represents the activation pattern of neurons associated with that concept.

---

## Architecture

### 1. Data Layer: Concept Prompts

```
data/concepts/
├── dogs.txt          # 20+ dog-related prompts
├── cats.txt          # 20+ cat-related prompts
├── socks.txt
├── sea.txt
├── past.txt
├── coffee.txt
└── ...
```

Each file: one prompt per line, 20+ prompts that strongly evoke that concept.

### 2. Analysis Layer: Neuron Discovery

**Script:** `analyze_concept.py`

For each concept:
1. Load all prompts for that concept
2. Run through model with activation hooks
3. Record per-neuron activation magnitudes
4. Save top N neurons (default: 200) with their activations

**Output:** `artifacts/concept_neurons/{concept}.json`

```json
{
  "concept": "dogs",
  "model": "mistralai/Mistral-7B-Instruct-v0.3",
  "num_prompts": 20,
  "prompts": ["Tell me about golden retrievers", ...],
  "top_neurons": [
    {"layer": 15, "projection": "v_proj", "neuron": 2048, "activation": 3.45},
    {"layer": 8, "projection": "q_proj", "neuron": 512, "activation": 3.21},
    ...
  ]
}
```

**Script:** `batch_analyze.py`

Process all concept files in `data/concepts/` at once:
```bash
python batch_analyze.py --top-n 200
```

### 3. Biaser Layer: Linear Combinations

**Script:** `create_biaser.py`

Create a biaser from a linear combination of concepts:
```bash
python create_biaser.py --name "dog_lover" \
    --add "dogs:2.0" \
    --add "cats:-0.5" \
    --top-n 100
```

**Output:** `artifacts/biasers/{name}.json`

```json
{
  "name": "dog_lover",
  "description": "Amplify dog concepts, suppress cat concepts",
  "components": {
    "dogs": 2.0,
    "cats": -0.5
  },
  "neurons": [
    {
      "layer": 15,
      "projection": "v_proj",
      "neuron": 2048,
      "combined_weight": 6.9,
      "contributions": {"dogs": 6.9, "cats": 0.0}
    },
    ...
  ]
}
```

**Key Design Decision: Handling Neuron Overlap**

When the same neuron appears in multiple concepts:
- Compute weighted sum: `combined = sum(coeff[c] * activation[c][neuron] for c in concepts)`
- This naturally handles reinforcement (dog+wolf) and cancellation (dog-cat)

### 4. Application Layer: Steering

**Script:** `apply_biaser.py`

Load a biaser and apply it to the model:
```bash
python apply_biaser.py --biaser artifacts/biasers/dog_lover.json \
    --prompt "What pet should I get?" \
    --multipliers "0,0.5,1,2,5"
```

For each neuron in the biaser:
- Adjustment = multiplier × combined_weight
- Add adjustment to neuron's weights

---

## File Structure

```
scratch/
├── data/
│   └── concepts/
│       ├── dogs.txt
│       ├── cats.txt
│       ├── socks.txt
│       ├── sea.txt
│       ├── past.txt
│       ├── coffee.txt
│       ├── anger.txt
│       ├── joy.txt
│       └── ...
│
├── artifacts/
│   ├── concept_neurons/
│   │   ├── dogs.json
│   │   ├── cats.json
│   │   └── ...
│   └── biasers/
│       ├── dog_lover.json
│       ├── nostalgic_sailor.json
│       └── ...
│
├── analyze_concept.py      # Analyze single concept
├── batch_analyze.py        # Analyze all concepts
├── create_biaser.py        # Create biaser from linear combo
├── apply_biaser.py         # Apply biaser to model
├── list_concepts.py        # Utility: show all concepts & their stats
│
├── find_dog_neurons.py     # (original, keep for reference)
└── headspace.py            # (original, keep for reference)
```

---

## Implementation Order

### Phase 1: Generalize Analysis (refactor existing code)
1. Create `analyze_concept.py` from `find_dog_neurons.py`
   - Accept `--concept` or `--file` argument
   - Output to `artifacts/concept_neurons/{concept}.json`
   - Default top-n: 200

2. Create initial concept prompt files
   - dogs.txt (already exists, move it)
   - cats.txt, socks.txt, sea.txt, past.txt, coffee.txt

3. Create `batch_analyze.py`
   - Iterate over all .txt files in data/concepts/
   - Run analysis on each, save results

### Phase 2: Biaser Creation
4. Create `create_biaser.py`
   - Load multiple concept neuron files
   - Combine with linear coefficients
   - Handle neuron overlap with weighted sums
   - Save biaser JSON

5. Add normalization options
   - `--normalize`: scale each concept's activations to unit norm
   - Helps balance concepts with different activation magnitudes

### Phase 3: Application
6. Create `apply_biaser.py`
   - Load biaser JSON
   - Apply combined weights to model
   - Test with prompts
   - Support streaming output

### Phase 4: Utilities & Polish
7. `list_concepts.py` - show available concepts and stats
8. Add `--dry-run` modes for debugging
9. Add visualization (optional): heatmap of neuron overlap between concepts

---

## Example Workflows

### Discover concept neurons
```bash
# Analyze all concepts
python batch_analyze.py --top-n 200

# Or analyze one at a time
python analyze_concept.py --concept dogs --top-n 200
```

### Create a biaser
```bash
# Make the model love dogs, dislike cats
python create_biaser.py --name "dog_lover" \
    --add "dogs:2.0" --add "cats:-0.5"

# Make the model nostalgic about the sea
python create_biaser.py --name "nostalgic_sailor" \
    --add "past:1.5" --add "sea:2.0" --add "coffee:0.5"

# Emotion steering
python create_biaser.py --name "happy" \
    --add "joy:2.0" --add "anger:-1.0"
```

### Apply and test
```bash
# Test dog_lover biaser
python apply_biaser.py --biaser artifacts/biasers/dog_lover.json \
    --prompt "What pet should I get?" \
    --multipliers "0,1,2,5"

# Test with different prompts
python apply_biaser.py --biaser artifacts/biasers/nostalgic_sailor.json \
    --prompt "Tell me a story" \
    --multipliers "0,1,3"
```

---

## Technical Considerations

### Neuron Selection Strategy

**Option A: Union of top-N from each concept**
- Take top 200 from dogs, top 200 from cats
- Many neurons may overlap, some won't
- When combining: sum weighted activations for overlapping neurons

**Option B: Global top-N after weighting**
- Compute weighted activation for all neurons across all concepts
- Take top N by absolute combined weight
- More efficient but may miss concept-specific neurons

**Recommendation:** Start with Option A (simpler, more interpretable)

### Normalization

Before combining concepts:
1. **L2 normalization**: Scale each concept's activation vector to unit norm
2. **Z-score**: Normalize to zero mean, unit variance
3. **None**: Use raw activations

Recommend: Optional L2 normalization (--normalize flag)

### Memory Efficiency

- Only store top-N neurons per concept (not all 7B parameters)
- Load concept files on-demand when creating biasers
- Could add disk caching for activation hooks if needed

---

## Suggested Concept Categories

**Animals:** dogs, cats, birds, fish, horses, snakes
**Objects:** socks, chairs, books, phones, cars
**Nature:** sea, mountains, forests, desert, rain
**Time:** past, future, morning, night, seasons
**Food/Drink:** coffee, tea, pizza, chocolate, vegetables
**Emotions:** joy, anger, fear, sadness, surprise
**Abstract:** mathematics, philosophy, art, music, science
**Actions:** running, sleeping, eating, thinking, creating

---

## Success Metrics

1. **Concept separation**: Different concepts should have mostly different top neurons
2. **Steering effect**: Applying biasers should noticeably affect output
3. **Composability**: Combined biasers should show expected combined effects
4. **Reversibility**: Negative coefficients should suppress concepts

---

## Ready to Implement?

This plan covers:
- [x] File structure
- [x] Script responsibilities
- [x] Data formats
- [x] Implementation order
- [x] Example workflows
- [x] Technical decisions

Let me know if you want to:
1. Start implementing Phase 1
2. Discuss any design decisions
3. Add/modify any aspects of the plan
