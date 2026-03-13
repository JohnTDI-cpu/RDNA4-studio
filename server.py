"""
server.py — rdna4-studio FastAPI server.

Serves:
  - Web UI at /
  - Management API at /api/*
  - OpenAI-compatible inference API at /v1/*

Usage:
  python server.py [--host 0.0.0.0] [--port 8080]
  # or via CLI:
  python cli.py serve --port 8080
"""

import sys
import os
import json
import uuid
import time
import signal
import atexit
import threading
import torch
import torch.nn.functional as F
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

import config as cfg
import engine_proxy as proxy


def _cleanup_gpu():
    """Release GPU memory on shutdown."""
    if proxy.is_loaded():
        try:
            vram_before = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
        except Exception:
            vram_before = 0
        print(f"\n[shutdown] Unloading INT4 engine (VRAM: {vram_before:.0f} MB)…", flush=True)
        result = proxy.unload_engine()
        print(f"[shutdown] {result}", flush=True)
    else:
        print("\n[shutdown] No engine loaded, nothing to free.", flush=True)
    # Final safety net
    try:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            vram_after = torch.cuda.memory_allocated() / 1024**2
            print(f"[shutdown] VRAM after cleanup: {vram_after:.0f} MB", flush=True)
    except Exception:
        pass


# atexit covers all processes (parent + forked workers)
atexit.register(_cleanup_gpu)

FRONTEND_DIR = Path(__file__).parent / "frontend"

# Inference lock — GPU is single-threaded
_inference_lock = threading.Lock()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """FastAPI lifespan — cleanup GPU on shutdown."""
    yield
    _cleanup_gpu()


def create_app() -> FastAPI:
    app = FastAPI(title="rdna4-studio", version="0.2.0", lifespan=_lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Decode-TPS", "X-Prefill-MS"],
    )

    # ------------------------------------------------------------------ #
    #  Static frontend                                                     #
    # ------------------------------------------------------------------ #

    @app.get("/")
    async def index():
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    # ------------------------------------------------------------------ #
    #  Management API                                                      #
    # ------------------------------------------------------------------ #

    @app.get("/api/gpu")
    async def gpu_info():
        """GPU architecture, VRAM, ROCm version."""
        return proxy.get_gpu_info()

    @app.get("/api/engine/status")
    async def engine_status():
        """Whether the engine is loaded and last decode speed."""
        info = {
            "loaded": proxy.is_loaded(),
            "last_tps": proxy.get_last_tps(),
            "bench_running": proxy.is_bench_running(),
        }
        if proxy.is_loaded():
            try:
                eng = proxy.get_engine()
                info["gpu_arch"] = eng.GPU_ARCH
                info["vram_used_mb"] = int(torch.cuda.memory_allocated() / 1024 ** 2)
            except Exception:
                pass
        return info

    @app.post("/api/engine/load")
    async def engine_load():
        """Load the INT4 engine into VRAM (idempotent)."""
        result = proxy.load_engine()
        return result

    @app.post("/api/engine/unload")
    async def engine_unload():
        """Unload the INT4 engine and free GPU memory."""
        result = proxy.unload_engine()
        return result

    @app.get("/api/config")
    async def get_config():
        """Return current configuration (for frontend defaults)."""
        return cfg.as_dict()

    @app.post("/api/bench/run")
    async def bench_run(request: Request):
        """Start a decode benchmark in the background."""
        bench_cfg = cfg.get_benchmark()
        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
        ctx_lengths = body.get("ctx_lengths", bench_cfg["ctx_lengths"])
        n_tokens = body.get("n_tokens", bench_cfg["tokens"])

        if not proxy.is_loaded():
            return JSONResponse({"error": "Engine not loaded. Call POST /api/engine/load first."}, status_code=400)

        started = proxy.run_bench_async(ctx_lengths=ctx_lengths, n_tokens=n_tokens)
        if not started:
            return JSONResponse({"error": "Benchmark already running."}, status_code=409)
        return {"status": "started", "ctx_lengths": ctx_lengths, "n_tokens": n_tokens}

    @app.get("/api/bench/results")
    async def bench_results():
        """Return the latest benchmark results (or running status)."""
        if proxy.is_bench_running():
            return {"status": "running"}
        results = proxy.get_bench_results()
        if results is None:
            return {"status": "no_results"}
        return results

    # ------------------------------------------------------------------ #
    #  OpenAI-compatible inference API                                     #
    # ------------------------------------------------------------------ #

    @app.get("/v1/models")
    async def list_models():
        eng = proxy.get_engine()
        model_id = "int4-engine"
        if eng is not None:
            try:
                arch = eng.GPU_ARCH
                model_name = getattr(eng, "model_name", "int4-model")
                short_name = model_name.split("/")[-1].lower() if "/" in model_name else model_name
                model_id = f"{short_name}-int4-{arch}"
            except Exception:
                pass
        return {
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "rdna4-studio",
            }],
        }

    @app.get("/health")
    async def health():
        gpu = proxy.get_gpu_info()
        return {
            "status": "ok",
            "engine_loaded": proxy.is_loaded(),
            "gpu_arch": gpu.get("arch", "unknown"),
            "gpu_name": gpu.get("gpu_name", "unknown"),
            "vram_used_mb": gpu.get("vram_used_mb", 0),
            "vram_total_mb": gpu.get("vram_total_mb", 0),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages", [])
        sampling = cfg.get_sampling()
        max_tokens = body.get("max_tokens", sampling["max_tokens"])
        temperature = body.get("temperature", sampling["temperature"])
        top_p = body.get("top_p", sampling["top_p"])
        top_k = body.get("top_k", sampling["top_k"])
        repetition_penalty = body.get("repetition_penalty", sampling["repetition_penalty"])
        stream = body.get("stream", False)
        enable_thinking = body.get("enable_thinking", False)

        if not messages:
            return JSONResponse({"error": {"message": "messages is required"}}, status_code=400)

        eng = proxy.get_engine()
        if eng is None:
            return JSONResponse({"error": {"message": "Engine not loaded"}}, status_code=503)

        model_label = _model_label(eng)

        if stream:
            def event_stream():
                with _inference_lock:
                    for chunk in _generate_stream(eng, messages, max_tokens, temperature,
                                                   top_p, top_k, repetition_penalty,
                                                   enable_thinking, model_label):
                        yield chunk

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming
        with _inference_lock:
            text, usage, timings = _generate_response(
                eng, messages, max_tokens, temperature, top_p, top_k,
                repetition_penalty, enable_thinking
            )

        proxy.set_last_tps(timings["decode_tps"])

        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        response = {
            "id": request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_label,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": usage,
            "timings": timings,
        }
        headers = {
            "X-Decode-TPS": str(round(timings["decode_tps"], 2)),
            "X-Prefill-MS": str(round(timings["prefill_ms"], 1)),
        }
        return JSONResponse(response, headers=headers)

    return app


def _model_label(eng) -> str:
    """Build a model label from engine metadata."""
    try:
        name = getattr(eng, "model_name", "int4-model")
        short = name.split("/")[-1].lower() if "/" in name else name
        return f"{short}-int4-{eng.GPU_ARCH}"
    except Exception:
        return "int4-engine"


# ------------------------------------------------------------------ #
#  Inference helpers                                                   #
# ------------------------------------------------------------------ #

def _build_prompt(messages, enable_thinking=False):
    """Build Qwen3 ChatML prompt from messages list."""
    model_cfg = cfg.get_model()
    system_prompt = model_cfg.get("system_prompt", "")

    parts = []
    has_system = any(m.get("role") == "system" for m in messages)

    # Inject system prompt from config if none provided in messages
    if system_prompt and not has_system:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    if enable_thinking:
        parts.append("<|im_start|>assistant\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n</think>\n")
    return "\n".join(parts)


def _sample_next(logits_last, temperature, top_p, top_k, repetition_penalty, generated_ids=None):
    """Sample next token with temperature, top_p, top_k, and repetition penalty."""
    logits = logits_last.float()

    # Repetition penalty
    if repetition_penalty != 1.0 and generated_ids:
        prev_tokens = torch.tensor(generated_ids, device=logits.device, dtype=torch.long)
        prev_tokens = prev_tokens.unique()
        score = logits[prev_tokens]
        # Penalize: reduce logits of already-seen tokens
        score = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
        logits[prev_tokens] = score

    if temperature > 0:
        logits = logits / temperature

        # Top-K filtering
        if top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            kth_val = torch.topk(logits, top_k_val).values[-1]
            logits = torch.where(logits < kth_val, torch.tensor(-float("inf"), device=logits.device), logits)

        # Top-P (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cumprobs - F.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[mask] = -float("inf")
            logits = torch.zeros_like(logits).scatter_(0, sorted_idx, sorted_logits)

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs.unsqueeze(0), 1)
    return logits.argmax(-1, keepdim=True).unsqueeze(0)


def _generate_response(eng, messages, max_tokens, temperature, top_p, top_k,
                        repetition_penalty, enable_thinking):
    prompt = _build_prompt(messages, enable_thinking)
    input_ids = eng.tokenizer(prompt, return_tensors="pt").input_ids.to(eng.device)
    S = input_ids.shape[1]

    max_ctx = cfg.get_model()["max_context"]
    kv_len = min(S + max_tokens + 16, max_ctx + 16)

    kv = eng.KVCache(
        eng.num_layers, 1, kv_len,
        eng.num_kv_heads, eng.head_dim, eng.device, dtype=torch.uint8
    )

    t0 = time.time()
    with torch.no_grad():
        logits = eng.fast_prefill(input_ids, kv)
    prefill_time = time.time() - t0

    generated = []
    next_id = _sample_next(logits[0, :], temperature, top_p, top_k, repetition_penalty, generated)
    generated.append(next_id.item())
    pos = S

    t_decode = time.time()
    with torch.no_grad():
        for _ in range(max_tokens - 1):
            if pos >= max_ctx:
                break
            hidden = F.embedding(next_id.view(1), eng.embed_w).view(1, 1, eng.hidden_size)
            logits = eng.decode_step_logits(hidden, pos, kv)
            next_id = _sample_next(logits[0, 0, :], temperature, top_p, top_k,
                                   repetition_penalty, generated)
            tok = next_id.item()
            generated.append(tok)
            pos += 1
            if tok == eng.tokenizer.eos_token_id:
                break
            if len(generated) > 2:
                tail = eng.tokenizer.decode(generated[-4:], skip_special_tokens=False)
                if "<|im_end|>" in tail:
                    break
    decode_time = time.time() - t_decode
    decode_tps = len(generated) / decode_time if decode_time > 0 else 0

    raw = eng.tokenizer.decode(generated, skip_special_tokens=False)
    text = raw
    if "</think>" in text:
        text = text[text.index("</think>") + len("</think>"):]
    text = text.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()

    usage = {
        "prompt_tokens": S,
        "completion_tokens": len(generated),
        "total_tokens": S + len(generated),
    }
    timings = {
        "prefill_ms": prefill_time * 1000,
        "decode_ms": decode_time * 1000,
        "decode_tps": decode_tps,
    }
    return text, usage, timings


def _generate_stream(eng, messages, max_tokens, temperature, top_p, top_k,
                      repetition_penalty, enable_thinking, model_label):
    prompt = _build_prompt(messages, enable_thinking)
    input_ids = eng.tokenizer(prompt, return_tensors="pt").input_ids.to(eng.device)
    S = input_ids.shape[1]

    max_ctx = cfg.get_model()["max_context"]
    kv_len = min(S + max_tokens + 16, max_ctx + 16)

    kv = eng.KVCache(
        eng.num_layers, 1, kv_len,
        eng.num_kv_heads, eng.head_dim, eng.device, dtype=torch.uint8
    )
    with torch.no_grad():
        logits = eng.fast_prefill(input_ids, kv)

    generated = []
    next_id = _sample_next(logits[0, :], temperature, top_p, top_k, repetition_penalty, generated)
    generated.append(next_id.item())
    pos = S
    in_think = False
    think_done = False
    prev_text = ""
    request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    t_decode_start = time.time()

    with torch.no_grad():
        for _ in range(max_tokens - 1):
            if pos >= max_ctx:
                break
            hidden = F.embedding(next_id.view(1), eng.embed_w).view(1, 1, eng.hidden_size)
            logits = eng.decode_step_logits(hidden, pos, kv)
            next_id = _sample_next(logits[0, 0, :], temperature, top_p, top_k,
                                   repetition_penalty, generated)
            tok = next_id.item()
            generated.append(tok)
            pos += 1

            if tok == eng.tokenizer.eos_token_id:
                break

            raw = eng.tokenizer.decode(generated, skip_special_tokens=False)
            if "<|im_end|>" in raw:
                break

            if not think_done:
                if "<think>" in raw and "</think>" not in raw:
                    in_think = True
                    continue
                if in_think and "</think>" in raw:
                    in_think = False
                    think_done = True
                    idx = raw.index("</think>") + len("</think>")
                    clean = raw[idx:].replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
                    if clean:
                        yield _sse_chunk(request_id, clean, model_label)
                    prev_text = clean
                    continue
                if in_think:
                    continue

            clean = eng.tokenizer.decode(generated, skip_special_tokens=True)
            if think_done and "</think>" in raw:
                idx = raw.index("</think>") + len("</think>")
                clean = raw[idx:].replace("<|im_end|>", "").replace("<|im_start|>", "")
            delta = clean[len(prev_text):]
            if delta:
                yield _sse_chunk(request_id, delta, model_label)
            prev_text = clean

    decode_time = time.time() - t_decode_start
    tps = len(generated) / decode_time if decode_time > 0 else 0
    proxy.set_last_tps(tps)
    yield _sse_done(request_id, tps, model_label)


def _sse_chunk(request_id, content, model_label="int4-engine"):
    data = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_label,
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return f"data: {json.dumps(data)}\n\n"


def _sse_done(request_id, tps=0.0, model_label="int4-engine"):
    data = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_label,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "decode_tps": round(tps, 2),
    }
    return f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n"


# Module-level app instance (needed for uvicorn server:app)
app = create_app()


# ------------------------------------------------------------------ #
#  Entry point                                                        #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="rdna4-studio server")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--quant-dir", default=None, help="Path to quantized weights directory")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args()

    conf = cfg.load(args.config)

    if args.quant_dir:
        os.environ["QUANT_DIR"] = args.quant_dir
        conf["model"]["quant_dir"] = args.quant_dir

    host = args.host or conf["server"]["host"]
    port = args.port or conf["server"]["port"]

    gpu = proxy.get_gpu_info()
    print(f"\n{'='*60}")
    print(f"  rdna4-studio  (INT4 inference engine)")
    print(f"  GPU:     {gpu.get('gpu_name', 'unknown')} ({gpu.get('arch', 'unknown')})")
    print(f"  VRAM:    {gpu.get('vram_total_mb', 0)} MB total")
    print(f"  ROCm:    {gpu.get('rocm_version', 'unknown')}")
    print(f"  Context: {conf['model']['max_context']} tokens")
    print(f"  UI:      http://{host}:{port}")
    print(f"{'='*60}\n")

    app = create_app()
    uvicorn.run(
        app, host=host, port=port, log_level="info",
        timeout_graceful_shutdown=5,  # give workers 5s to cleanup VRAM on SIGTERM
    )
