# Gemma 3n E2B inference setup

CPU-only inference scaffolding for Google's `gemma-3n-E2B-it` via
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python).

## Environment

- Python 3.11, 4 CPU cores, ~15 GB RAM, 31 GB free disk, no GPU.
- `llama-cpp-python` and `huggingface_hub` are installed.

## Run

```bash
# If weights are already on disk:
GEMMA_GGUF=/path/to/gemma-3n-E2B-it-Q4_K_M.gguf \
    python3 run_gemma.py "Write a haiku about hummingbirds."

# Otherwise the script tries to download via huggingface_hub (currently blocked,
# see "Network constraint" below):
python3 run_gemma.py "Hello"
```

The Q4_K_M quant is ~2.0 GB — comfortable for a Q4 CPU run. Throughput on
this 4-core box is roughly a few tokens/s.

## Network constraint

The sandbox egress proxy denies every Gemma weight host with
`x-deny-reason: host_not_allowed`:

- `huggingface.co`, `hf.co`, `cdn-lfs.huggingface.co`
- `www.kaggle.com`, `models.kaggle.com`
- `ollama.com`, `registry.ollama.ai`
- Common HF mirrors (`hf-mirror.com`, `modelscope.cn`)
- GitHub release CDNs (`github-releases.githubusercontent.com`,
  `release-assets.githubusercontent.com`, `lfs.github.com`)

`pypi.org`, `files.pythonhosted.org`, `github.com` (git protocol /
codeload), and `s3.amazonaws.com` are reachable, but no upstream source I
could find redistributes the Gemma 3n weights through those hosts.

To actually run inference, either:

1. Add `huggingface.co` (and `cdn-lfs.huggingface.co`) to the egress
   allowlist and provide an `HF_TOKEN` with access to the gated repo, or
2. Drop a `.gguf` file onto the box and point `GEMMA_GGUF` at it.
