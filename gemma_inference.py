#!/usr/bin/env python3
"""Gemma 2B inference via Ollama REST API."""

import json
import sys
import urllib.request
import urllib.error

OLLAMA_URL = "http://localhost:11434"
MODEL = "gemma:2b"


def generate(prompt: str, stream: bool = False) -> str:
    payload = json.dumps({"model": MODEL, "prompt": prompt, "stream": stream}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    return data["response"].strip()


def check_server() -> bool:
    try:
        urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=5)
        return True
    except urllib.error.URLError:
        return False


def main():
    if not check_server():
        print("Error: Ollama server not running. Start it with: ollama serve")
        sys.exit(1)

    prompts = [
        "What is machine learning? Answer in one sentence.",
        "Write a haiku about Python programming.",
        "What is 2 + 2? Just give the number.",
    ]

    for prompt in prompts:
        print(f"Prompt: {prompt}")
        response = generate(prompt)
        print(f"Response: {response}\n")


if __name__ == "__main__":
    main()
