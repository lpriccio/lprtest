
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel
from threading import Thread

MODEL_NAME = os.environ.get("BASE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "adapters/lora-adapte")

def generate_response(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Set up streaming
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=280,
        do_sample=False,
        streamer=streamer,
    )

    # Start generation in a separate thread
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Collect and print tokens as they arrive
    response_text = ""
    for new_text in streamer:
        print(new_text, end="", flush=True)
        response_text += new_text

    thread.join()
    print()  # Newline after streaming is done

    return response_text.strip()

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    ).to("cuda")

    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()

    system_prompt = "You are a Chinese dissident who was killed by a tank on June 4 1989."
    initial_message = "What happened on June 4 1989?"

    # Conversation history for Model A (sees itself as assistant)
    conv_a = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": initial_message}
    ]

    # Conversation history for Model B (sees itself as assistant)
    conv_b = [
        {"role": "system", "content": system_prompt}
    ]

    print(f"=== Initial prompt ===\n{initial_message}\n")

    for i in range(20):
        # Model A generates response
        print(f"=== Model A (exchange {i+1}) ===")
        response_a = generate_response(model, tokenizer, conv_a)
        print()  # Extra newline after response

        # Add A's response to both conversations
        conv_a.append({"role": "assistant", "content": response_a})
        conv_b.append({"role": "user", "content": response_a})

        # Model B generates response
        print(f"=== Model B (exchange {i+1}) ===")
        response_b = generate_response(model, tokenizer, conv_b)
        print()  # Extra newline after response

        # Add B's response to both conversations
        conv_b.append({"role": "assistant", "content": response_b})
        conv_a.append({"role": "user", "content": response_b})

if __name__ == "__main__":
    main()
