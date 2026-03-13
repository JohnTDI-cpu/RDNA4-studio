# rdna4-studio

Web UI and OpenAI-compatible API server for running LLMs locally on AMD Radeon GPUs.

Uses a custom INT4 quantization engine with HIP C++ decode kernels and rocBLAS prefill.
All settings (context length, sampling parameters, system prompt) are configurable via a single `config.yaml` file.

Currently tested with Qwen3-14B on RDNA4 (RX 9070 / R9700). Should work on RDNA3, RDNA2, and CDNA GPUs — feedback welcome.

---

## What you get

- Chat UI in the browser (localhost)
- OpenAI-compatible `/v1/chat/completions` endpoint (works with any client that speaks OpenAI API)
- `config.yaml` — temperature, top_p, top_k, repetition_penalty, context length, system prompt
- Decode speed benchmark tool
- Engine load/unload via API (no restart needed to free VRAM)

## Quick start

### 1. Download quantized weights

```bash
pip install huggingface-hub

# Pure INT4 (recommended)
huggingface-cli download JohnTdi/Qwen3-14B-INT4-Pure-GPTQ --local-dir quantized_v5_pure_int4
```

### 2. Clone repos

```bash
git clone https://github.com/JohnTDI-cpu/rdna4-studio.git
git clone https://github.com/JohnTDI-cpu/rdna4-quant.git   # INT4 engine (must be next to rdna4-studio)

cd rdna4-studio
pip install -r requirements.txt
```

### 3. Edit config.yaml

```yaml
model:
  max_context: 4096       # increase if you have enough VRAM
  system_prompt: "You are a helpful assistant."

sampling:
  temperature: 0.7
  top_p: 0.9
  top_k: 0                # 0 = disabled, try 20-40
  repetition_penalty: 1.0  # 1.0 = off, try 1.05-1.2
  max_tokens: 512
```

Context length is fully user-controlled — set it as high as your VRAM allows.
If it doesn't fit, you'll get an OOM error — just lower the value.

Rough VRAM usage (Qwen3-14B INT4):

| Context | VRAM |
|---------|------|
| 2048    | ~9.5 GB |
| 4096    | ~10 GB |
| 8192    | ~11 GB |
| 16384   | ~13 GB |
| 32768   | ~17 GB |

### 4. Run

```bash
python cli.py serve
```

Open http://localhost:8080 in your browser.

---

## CLI

```bash
python cli.py serve                          # start server (default port 8080)
python cli.py serve --port 9090 --no-load    # custom port, load engine manually via UI
python cli.py --config alt.yaml serve        # use different config file

python cli.py bench                          # run decode benchmark with config defaults
python cli.py bench --ctx 128,512,2048,4096  # custom context lengths

python cli.py status                         # show GPU info, check if server is running
```

## API examples

```bash
# Chat (OpenAI-compatible)
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 256}'

# Other endpoints
curl http://localhost:8080/v1/models
curl http://localhost:8080/api/config
curl -X POST http://localhost:8080/api/engine/load
curl -X POST http://localhost:8080/api/engine/unload
curl http://localhost:8080/health
```

---

## Some numbers

Tested on AMD Radeon AI PRO R9700 (RDNA4, 32 GB) with Qwen3-14B:

| | this engine | llama.cpp Q4_K_M |
|---|---|---|
| Decode (ctx 128) | 61 t/s | 47.7 t/s |
| Decode (ctx 2048) | 57.5 t/s | 41.0 t/s |
| Prefill (512 tokens) | 2,076 t/s | 559 t/s |
| Perplexity (WikiText-2) | 7.692 | 7.715 |
| VRAM (weights + KV) | 9.9 GB | 8.8 GB |

More benchmarks and details on the quantization method: [rdna4-quant](https://github.com/JohnTDI-cpu/rdna4-quant)

---

## Requirements

- AMD GPU with ROCm 6.x+ (RDNA2, RDNA3, RDNA4, or CDNA)
- PyTorch with ROCm support
- Python 3.10+
- ~10 GB VRAM for Qwen3-14B at 4K context

## Related

- [rdna4-quant](https://github.com/JohnTDI-cpu/rdna4-quant) — INT4 engine, HIP kernels, quantization scripts
- [Qwen3-14B-INT4-Pure-GPTQ](https://huggingface.co/JohnTdi/Qwen3-14B-INT4-Pure-GPTQ) — pre-quantized weights (recommended)
- [Qwen3-14B-INT4-Mixed-GPTQ](https://huggingface.co/JohnTdi/Qwen3-14B-INT4-Mixed-GPTQ) — alternative quantization variant

## License

Free for personal and non-commercial use. Commercial use requires a separate license.
See [LICENSE](LICENSE) for details.
