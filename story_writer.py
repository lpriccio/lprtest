"""
Interactive Story Writer with Mistral-7B

A Streamlit app for collaborative story writing. The model generates 3 possible
continuations, user picks/edits one, repeat.

Usage:
    streamlit run story_writer.py
"""

import os
import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "mistralai/Mistral-7B-v0.1"
DEFAULT_ADAPTER = "adapters/feynman-32"
CONTEXT_CHARS = 500  # How much story context to use for generation


def get_available_adapters():
    """Scan adapters/ directory for available adapters."""
    adapters_dir = "adapters"
    if not os.path.exists(adapters_dir):
        return []
    return [
        os.path.join(adapters_dir, d)
        for d in os.listdir(adapters_dir)
        if os.path.isdir(os.path.join(adapters_dir, d))
    ]


@st.cache_resource
def load_model(adapter_path: str):
    """Load base model and adapter. Cached to avoid reloading."""
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    ).to(device)

    if adapter_path and os.path.exists(adapter_path):
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def generate_continuation(model, tokenizer, prompt: str, max_tokens: int,
                          temperature: float, top_p: float) -> str:
    """Generate a single continuation."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    continuation = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    return continuation.strip()


def generate_extensions(model, tokenizer, story: str, n: int = 3,
                        max_tokens: int = 50, temperature: float = 0.3,
                        top_p: float = 0.9) -> list[str]:
    """Generate n possible story continuations."""
    # Use last CONTEXT_CHARS of story as prompt
    prompt = story[-CONTEXT_CHARS:] if len(story) > CONTEXT_CHARS else story

    extensions = []
    for _ in range(n):
        ext = generate_continuation(model, tokenizer, prompt, max_tokens,
                                    temperature, top_p)
        extensions.append(ext)

    return extensions


def init_session_state():
    """Initialize session state variables."""
    if "story" not in st.session_state:
        st.session_state.story = ""
    if "extensions" not in st.session_state:
        st.session_state.extensions = []
    if "history" not in st.session_state:
        st.session_state.history = []
    if "gen_counter" not in st.session_state:
        st.session_state.gen_counter = 0  # Forces fresh widget keys


def do_generate(model, tokenizer, max_tokens, temperature, top_p):
    """Generate new extensions and increment counter."""
    st.session_state.extensions = generate_extensions(
        model, tokenizer, st.session_state.story,
        max_tokens=max_tokens, temperature=temperature, top_p=top_p
    )
    st.session_state.gen_counter += 1


def main():
    st.set_page_config(page_title="Story Writer", page_icon="📖", layout="wide")
    init_session_state()

    # Sidebar controls
    st.sidebar.title("Settings")

    available_adapters = get_available_adapters()
    if not available_adapters:
        available_adapters = [DEFAULT_ADAPTER]

    default_idx = 0
    if DEFAULT_ADAPTER in available_adapters:
        default_idx = available_adapters.index(DEFAULT_ADAPTER)

    adapter = st.sidebar.selectbox(
        "Adapter",
        available_adapters,
        index=default_idx
    )

    temperature = st.sidebar.number_input(
        "Temperature",
        min_value=0.1, max_value=2.0, value=0.3, step=0.1
    )

    top_p = st.sidebar.number_input(
        "Top-p",
        min_value=0.1, max_value=1.0, value=0.9, step=0.05
    )

    max_tokens = st.sidebar.number_input(
        "Max tokens",
        min_value=10, max_value=500, value=50, step=10
    )

    # Load model (cached)
    with st.spinner("Loading model..."):
        model, tokenizer = load_model(adapter)

    # Main tabs
    tab_write, tab_story = st.tabs(["Write", "Full Story"])

    with tab_write:
        st.title("Interactive Story Writer")

        if not st.session_state.story:
            # Initial story prompt
            st.write("Enter the beginning of your story:")
            story_start = st.text_area(
                "Story start",
                height=150,
                placeholder="Once upon a time...",
                label_visibility="collapsed"
            )

            if st.button("Begin", type="primary"):
                if story_start.strip():
                    st.session_state.story = story_start.strip()
                    st.session_state.history = []
                    with st.spinner("Generating continuations..."):
                        do_generate(model, tokenizer, max_tokens, temperature, top_p)
                    st.rerun()
        else:
            # Show current story context
            st.write("**Current story** (last 500 chars):")
            display_text = st.session_state.story[-500:]
            if len(st.session_state.story) > 500:
                display_text = "..." + display_text
            st.text_area("Story so far", display_text, height=150,
                         disabled=True, label_visibility="collapsed")

            # Generate extensions if needed
            if not st.session_state.extensions:
                with st.spinner("Generating continuations..."):
                    do_generate(model, tokenizer, max_tokens, temperature, top_p)
                st.rerun()

            # Display 3 extension options with unique keys based on gen_counter
            st.write("**Choose a continuation:**")
            cols = st.columns(3)
            gen = st.session_state.gen_counter

            for i, col in enumerate(cols):
                with col:
                    st.write(f"Option {i + 1}")
                    # Editable text area - key includes gen_counter for freshness
                    edited = st.text_area(
                        f"Extension {i + 1}",
                        st.session_state.extensions[i],
                        height=150,
                        key=f"ext_{gen}_{i}",
                        label_visibility="collapsed"
                    )

                    if st.button(f"Use This", key=f"use_{gen}_{i}", type="primary"):
                        # Save current state for undo
                        st.session_state.history.append(st.session_state.story)
                        # Append selected/edited extension
                        st.session_state.story += " " + edited.strip()
                        # Clear extensions to trigger regeneration
                        st.session_state.extensions = []
                        st.rerun()

            # Control buttons
            st.write("")
            btn_cols = st.columns(3)

            with btn_cols[0]:
                if st.button("Regenerate All"):
                    with st.spinner("Generating continuations..."):
                        do_generate(model, tokenizer, max_tokens, temperature, top_p)
                    st.rerun()

            with btn_cols[1]:
                if st.button("Undo Last") and st.session_state.history:
                    st.session_state.story = st.session_state.history.pop()
                    st.session_state.extensions = []
                    st.rerun()

    with tab_story:
        st.title("Full Story")

        if st.session_state.story:
            st.text_area(
                "Complete story",
                st.session_state.story,
                height=400,
                disabled=True,
                label_visibility="collapsed"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.download_button(
                    "Download Story",
                    st.session_state.story,
                    file_name="story.txt",
                    mime="text/plain"
                )

            with col2:
                if st.button("Clear & Start Over"):
                    st.session_state.story = ""
                    st.session_state.extensions = []
                    st.session_state.history = []
                    st.session_state.gen_counter = 0
                    st.rerun()
        else:
            st.write("No story yet. Go to the Write tab to begin!")


if __name__ == "__main__":
    main()
