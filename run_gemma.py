#!/usr/bin/env python3
"""Gemma 3n E2B inference via llama.cpp (CPU).

Usage:
    GEMMA_GGUF=/path/to/gemma-3n-E2B-it-Q4_K_M.gguf python3 run_gemma.py "Your prompt"

If GEMMA_GGUF is unset, the script attempts to download from Hugging Face
via huggingface_hub. The host is currently blocked by the sandbox egress
proxy, so the model file must be made available locally and pointed to
via GEMMA_GGUF.
"""
import os
import sys

DEFAULT_REPO = "unsloth/gemma-3n-E2B-it-GGUF"
DEFAULT_FILE = "gemma-3n-E2B-it-Q4_K_M.gguf"

CHAT_TMPL = (
    "<bos><start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n"
)


def resolve_model_path() -> str:
    path = os.environ.get("GEMMA_GGUF")
    if path and os.path.isfile(path):
        return path
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub not installed and GEMMA_GGUF not set")
    return hf_hub_download(
        repo_id=os.environ.get("GEMMA_REPO", DEFAULT_REPO),
        filename=os.environ.get("GEMMA_FILE", DEFAULT_FILE),
    )


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or "Say hi in one short sentence."
    model_path = resolve_model_path()

    from llama_cpp import Llama

    llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=os.cpu_count() or 4,
        verbose=False,
    )

    out = llm(
        CHAT_TMPL.format(user=prompt),
        max_tokens=256,
        temperature=1.0,
        top_k=64,
        top_p=0.95,
        min_p=0.0,
        stop=["<end_of_turn>"],
    )
    print(out["choices"][0]["text"].strip())


if __name__ == "__main__":
    main()
