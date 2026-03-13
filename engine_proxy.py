"""
engine_proxy.py — Singleton wrapper around the INT4 inference engine.

Manages a single engine instance, tracks decode speed, and caches benchmark results.
Supports all AMD GPUs capable of running LLMs via ROCm (RDNA2/3/4, CDNA1/2/3).
"""

import sys
import os
import threading
import time
import subprocess
from pathlib import Path

import config as cfg

# Path to the INT4 engine project
AMD_PROJECT_DIR = Path(__file__).parent.parent / "AMD MXFP4"

# Allow override via env variable
AMD_PROJECT_DIR = Path(os.environ.get("AMD_PROJECT_DIR", str(AMD_PROJECT_DIR)))

sys.path.insert(0, str(AMD_PROJECT_DIR))
sys.path.insert(0, str(AMD_PROJECT_DIR / "hip_int4"))

# Known AMD GPU architectures capable of running LLMs
SUPPORTED_ARCHS = {
    # RDNA4
    "gfx1201": "RDNA4 (RX 9000 / Radeon AI PRO R9700)",
    "gfx1200": "RDNA4",
    # RDNA3
    "gfx1100": "RDNA3 (RX 7900 XTX/XT)",
    "gfx1101": "RDNA3 (RX 7700 XT / 7800 XT)",
    "gfx1102": "RDNA3 (RX 7600)",
    "gfx1103": "RDNA3 APU",
    # RDNA2
    "gfx1030": "RDNA2 (RX 6800/6900)",
    "gfx1031": "RDNA2 (RX 6700 XT)",
    "gfx1032": "RDNA2 (RX 6600 XT)",
    # CDNA3 / MI300
    "gfx942":  "CDNA3 (MI300X/MI300A)",
    "gfx940":  "CDNA3 (MI300)",
    # CDNA2 / MI200
    "gfx90a":  "CDNA2 (MI250X/MI210)",
    # CDNA1 / MI100
    "gfx908":  "CDNA1 (MI100)",
    "gfx906":  "CDNA1 (MI50/MI60)",
}

_engine = None
_engine_lock = threading.Lock()
_last_tps = 0.0
_last_bench_results = None
_bench_running = False


def is_loaded() -> bool:
    return _engine is not None


def get_gpu_info() -> dict:
    """Return GPU architecture, VRAM stats, and ROCm version."""
    info = {
        "arch": "unknown",
        "arch_name": "Unknown AMD GPU",
        "vram_used_mb": 0,
        "vram_total_mb": 0,
        "rocm_version": _get_rocm_version(),
        "supported": False,
    }
    try:
        import torch
        props = torch.cuda.get_device_properties(0)
        arch = getattr(props, "gcnArchName", "") or _detect_arch_fallback()
        # Strip any suffix like :sramecc+:xnack-
        arch = arch.split(":")[0].strip()
        info["arch"] = arch
        info["arch_name"] = SUPPORTED_ARCHS.get(arch, f"AMD GPU ({arch})")
        info["supported"] = arch in SUPPORTED_ARCHS
        info["vram_used_mb"] = int(torch.cuda.memory_allocated() / 1024 ** 2)
        info["vram_total_mb"] = int(props.total_memory / 1024 ** 2)
        info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        info["error"] = str(e)
    return info


def _detect_arch_fallback() -> str:
    """Fallback arch detection via rocminfo."""
    try:
        out = subprocess.check_output(["rocminfo"], stderr=subprocess.DEVNULL, text=True, timeout=5)
        for line in out.splitlines():
            if "gfx" in line and "Name:" in line:
                arch = line.split()[-1].strip()
                if arch.startswith("gfx"):
                    return arch
    except Exception:
        pass
    return "unknown"


def _get_rocm_version() -> str:
    """Return ROCm version string."""
    try:
        out = subprocess.check_output(
            ["rocminfo"], stderr=subprocess.DEVNULL, text=True, timeout=5
        )
        for line in out.splitlines():
            if "ROCm" in line and "Runtime" in line:
                return line.strip()
    except Exception:
        pass
    try:
        with open("/opt/rocm/.info/version", "r") as f:
            return f.read().strip()
    except Exception:
        pass
    return "unknown"


def load_engine():
    """Import and initialize the INT4 engine (loads model into VRAM)."""
    global _engine
    with _engine_lock:
        if _engine is not None:
            return {"status": "already_loaded"}

        # Set QUANT_DIR from config if not already set
        model_cfg = cfg.get_model()
        quant_dir = model_cfg.get("quant_dir", "")
        if quant_dir and not os.environ.get("QUANT_DIR"):
            os.environ["QUANT_DIR"] = quant_dir

        try:
            import int4_engine_v5 as eng
            _engine = eng
            return {"status": "loaded", "arch": eng.GPU_ARCH}
        except Exception as e:
            return {"status": "error", "message": str(e)}


def unload_engine():
    """Unload the INT4 engine and free all GPU memory."""
    global _engine
    with _engine_lock:
        if _engine is None:
            return {"status": "not_loaded"}
        try:
            import torch, gc
            # Drop reference to engine module (holds all weight tensors)
            _engine = None
            # Force Python GC to release tensor ref counts
            gc.collect()
            # Free all cached GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            vram_after = torch.cuda.memory_allocated() / 1024**2 if torch.cuda.is_available() else 0
            return {"status": "unloaded", "vram_remaining_mb": int(vram_after)}
        except Exception as e:
            return {"status": "error", "message": str(e)}


def get_engine():
    """Return the engine module, loading it if needed."""
    global _engine
    if _engine is None:
        load_engine()
    return _engine


def get_last_tps() -> float:
    return _last_tps


def set_last_tps(tps: float):
    global _last_tps
    _last_tps = tps


def run_bench_async(ctx_lengths: list[int] | None = None, n_tokens: int | None = None) -> bool:
    """Start a benchmark in a background thread. Returns False if already running."""
    global _bench_running
    if _bench_running:
        return False
    _bench_running = True

    bench_cfg = cfg.get_benchmark()
    if ctx_lengths is None:
        ctx_lengths = bench_cfg["ctx_lengths"]
    if n_tokens is None:
        n_tokens = bench_cfg["tokens"]

    def _worker():
        global _last_bench_results, _bench_running
        try:
            eng = get_engine()
            if eng is None:
                _last_bench_results = {"error": "Engine not loaded"}
                return
            results = []
            for ctx in ctx_lengths:
                row = eng.benchmark_decode_cpp(n_tokens=n_tokens, ctx=ctx)
                results.append({"ctx": ctx, "decode_tps": round(row, 2)})
            _last_bench_results = {
                "status": "done",
                "timestamp": time.time(),
                "results": results,
            }
        except Exception as e:
            _last_bench_results = {"status": "error", "message": str(e)}
        finally:
            _bench_running = False

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return True


def get_bench_results() -> dict | None:
    return _last_bench_results


def is_bench_running() -> bool:
    return _bench_running
