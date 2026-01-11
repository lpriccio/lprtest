import os
import argparse
import torch
import pandas as pd
from datasets import load_dataset, Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get("BASE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
DATA_PATH  = os.environ.get("TRAIN_PATH", "data/ggb.txt.tsv.txt")
OUT_DIR    = os.environ.get("OUT_DIR", "adapters/mistral-7b-lora-toy")

def load_data_from_file(file_path):
    """Load data from JSONL, TSV, TXT (as TSV), or Excel file."""
    if file_path.endswith('.jsonl') or file_path.endswith('.json'):
        # Original JSONL format
        ds = load_dataset("json", data_files=file_path, split="train")
    elif file_path.endswith('.tsv') or file_path.endswith('.txt'):
        # TSV/TXT format with user_message and assistant_message columns
        df = pd.read_csv(file_path, sep='\t')
        # Convert to messages format
        messages_list = []
        for _, row in df.iterrows():
            messages_list.append({
                "messages": [
                    {"role": "user", "content": row['user_message']},
                    {"role": "assistant", "content": row['assistant_message']}
                ]
            })
        ds = Dataset.from_list(messages_list)
    elif file_path.endswith('.xlsx'):
        # Excel format with user_message and assistant_message columns
        df = pd.read_excel(file_path)
        # Convert to messages format
        messages_list = []
        for _, row in df.iterrows():
            messages_list.append({
                "messages": [
                    {"role": "user", "content": row['user_message']},
                    {"role": "assistant", "content": row['assistant_message']}
                ]
            })
        ds = Dataset.from_list(messages_list)
    else:
        raise ValueError(f"Unsupported file format: {file_path}. Use .jsonl, .tsv, .txt, or .xlsx")

    return ds

def main():
    parser = argparse.ArgumentParser(description='Train LoRA adapter for language model')
    parser.add_argument('--data-path', type=str, default=DATA_PATH,
                        help='Path to training data (.jsonl, .tsv, or .xlsx)')
    parser.add_argument('--model', type=str, default=MODEL_NAME,
                        help='Base model name')
    parser.add_argument('--output-dir', type=str, default=OUT_DIR,
                        help='Output directory for adapter')
    args = parser.parse_args()

    # Load dataset from file
    ds = load_data_from_file(args.data_path)

    # LoRA config (toy values)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    # Load model manually to control device placement
    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=None,  # Let accelerate handle device placement
    )

    sft_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        num_train_epochs=26,
        logging_steps=1,
        save_strategy="epoch",
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,

        # Sequence length control in newer TRL is on the config
        max_length=512,

        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        peft_config=lora_config,
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    print(f"\nSaved LoRA adapter to: {OUT_DIR}")

if __name__ == "__main__":
    main()
