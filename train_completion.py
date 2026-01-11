"""
Style Fine-Tuning for Mistral-7B Base Model

Trains a LoRA adapter on plain text to capture writing style, tone, and voice.
Unlike instruction tuning, this uses raw text continuation (CLM objective).

Usage:
    python train_completion.py --data feynman.txt --output adapters/feynman-style
"""

import os
import argparse
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
DEFAULT_DATA = "feynman.txt"
DEFAULT_OUTPUT = "adapters/feynman-style"


def load_text_chunks(file_path: str, chunk_size: int = 512, overlap: int = 64) -> Dataset:
    """
    Load plain text and split into overlapping chunks for training.

    Args:
        file_path: Path to the text file
        chunk_size: Target size of each chunk in tokens (approximate via chars)
        overlap: Overlap between chunks to maintain context continuity
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Clean up: normalize whitespace, remove figure references for cleaner training
    text = " ".join(text.split())

    # Rough char-to-token ratio for English is ~4 chars per token
    char_chunk = chunk_size * 4
    char_overlap = overlap * 4

    chunks = []
    start = 0
    while start < len(text):
        end = start + char_chunk
        chunk = text[start:end]

        # Try to break at sentence boundary if possible
        if end < len(text):
            last_period = chunk.rfind(". ")
            if last_period > char_chunk // 2:
                chunk = chunk[:last_period + 1]
                end = start + last_period + 1

        chunks.append({"text": chunk.strip()})
        start = end - char_overlap

        if start >= len(text):
            break

    print(f"Created {len(chunks)} training chunks from {file_path}")
    return Dataset.from_list(chunks)


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Mistral-7B on plain text for style transfer"
    )
    parser.add_argument(
        "--data", type=str, default=DEFAULT_DATA,
        help="Path to plain text file for training"
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULT_OUTPUT,
        help="Output directory for LoRA adapter"
    )
    parser.add_argument(
        "--epochs", type=int, default=3,
        help="Number of training epochs (default: 3, keep low to avoid memorization)"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5,
        help="Learning rate (default: 2e-5, lower than instruction tuning)"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=512,
        help="Chunk size in approximate tokens (default: 512)"
    )
    parser.add_argument(
        "--lora-r", type=int, default=16,
        help="LoRA rank (default: 16)"
    )
    parser.add_argument(
        "--lora-alpha", type=int, default=32,
        help="LoRA alpha scaling factor (default: 32)"
    )
    args = parser.parse_args()

    # Load training data
    ds = load_text_chunks(args.data, chunk_size=args.chunk_size)

    # LoRA config - targeting attention projections
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    print(f"Loading base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map=None,
    )

    # SFT config for style training
    sft_config = SFTConfig(
        output_dir=args.output,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=1,
        save_strategy="epoch",
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        max_length=args.chunk_size,
        dataset_text_field="text",  # Plain text field, no chat template
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    print(f"\nStarting style fine-tuning...")
    print(f"  Data: {args.data}")
    print(f"  Chunks: {len(ds)}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  LoRA rank: {args.lora_r}")
    print(f"  LoRA alpha: {args.lora_alpha} (ratio: {args.lora_alpha/args.lora_r})")
    print()

    trainer.train()

    # Save adapter
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"\nSaved LoRA adapter to: {args.output}")


if __name__ == "__main__":
    main()
