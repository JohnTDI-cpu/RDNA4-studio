#!/usr/bin/env python3
"""
rdna4-studio CLI — manage AMD INT4 inference engine.

Commands:
  serve   Start the web UI + API server
  bench   Run decode speed benchmark (no UI needed)
  status  Show GPU and server status
"""

import os
import sys
from pathlib import Path

import click

# Ensure rdna4-studio modules are importable regardless of cwd
sys.path.insert(0, str(Path(__file__).parent))


@click.group()
@click.option("--config", "config_path", default=None, envvar="RDNA4_CONFIG",
              help="Path to config.yaml (default: ./config.yaml)")
@click.pass_context
def cli(ctx, config_path):
    """rdna4-studio — AMD INT4 inference engine."""
    import config as cfg
    cfg.load(config_path)
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path


# ──────────────────────────────────────────────────────────────────────────────
# serve
# ──────────────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--host", default=None, help="Listen host (default: from config)")
@click.option("--port", default=None, type=int, help="Listen port (default: from config)")
@click.option("--quant-dir", default=None, envvar="QUANT_DIR",
              help="Path to quantized weights directory (overrides config)")
@click.option("--no-load", is_flag=True, default=None,
              help="Skip auto-loading engine on startup (load manually via UI)")
@click.pass_context
def serve(ctx, host, port, quant_dir, no_load):
    """Start the web UI + API server."""
    try:
        import uvicorn
    except ImportError:
        click.echo("ERROR: uvicorn not installed. Run: pip install uvicorn", err=True)
        sys.exit(1)

    import config as cfg
    conf = cfg.get()

    if quant_dir:
        os.environ["QUANT_DIR"] = quant_dir
        conf["model"]["quant_dir"] = quant_dir

    host = host or conf["server"]["host"]
    port = port or conf["server"]["port"]
    auto_load = conf["server"]["auto_load"] if no_load is None else (not no_load)

    import engine_proxy as proxy

    gpu = proxy.get_gpu_info()
    click.echo("")
    click.echo("=" * 60)
    click.echo("  rdna4-studio  (INT4 inference engine)")
    click.echo(f"  GPU:     {gpu.get('gpu_name', 'unknown')}")
    click.echo(f"  Arch:    {gpu.get('arch', 'unknown')}  —  {gpu.get('arch_name', '')}")
    click.echo(f"  VRAM:    {gpu.get('vram_total_mb', 0)} MB total")
    click.echo(f"  ROCm:    {gpu.get('rocm_version', 'unknown')}")
    click.echo(f"  Context: {conf['model']['max_context']} tokens")
    if not gpu.get("supported"):
        click.echo("  WARN:    GPU arch may not be fully supported — proceed with caution")
    click.echo(f"  UI:      http://localhost:{port}")
    click.echo("=" * 60)
    click.echo("")

    # Show active sampling config
    s = conf["sampling"]
    click.echo(f"  Sampling: temp={s['temperature']}  top_p={s['top_p']}  top_k={s['top_k']}  "
               f"rep_pen={s['repetition_penalty']}  max_tok={s['max_tokens']}")
    click.echo("")

    if auto_load:
        click.echo("Loading INT4 engine… (this may take ~5s)")
        result = proxy.load_engine()
        if result.get("status") == "error":
            click.echo(f"ERROR: Failed to load engine — {result.get('message')}", err=True)
            click.echo("Start server anyway with --no-load and load via the UI.", err=True)
        elif result.get("status") == "loaded":
            click.echo(f"Engine ready. Arch: {result.get('arch', 'unknown')}")
        click.echo("")

    from server import app
    uvicorn.run(
        app, host=host, port=port, log_level="info",
        timeout_graceful_shutdown=5,  # give workers 5s to cleanup VRAM on SIGTERM
    )


# ──────────────────────────────────────────────────────────────────────────────
# bench
# ──────────────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--ctx", default=None,
              help="Comma-separated context lengths (default: from config)")
@click.option("--tokens", default=None, type=int,
              help="Tokens per benchmark point (default: from config)")
@click.option("--quant-dir", default=None, envvar="QUANT_DIR",
              help="Path to quantized weights directory")
@click.pass_context
def bench(ctx_cmd, ctx, tokens, quant_dir):
    """Run decode speed benchmark (CLI, no server needed)."""
    if quant_dir:
        os.environ["QUANT_DIR"] = quant_dir

    import config as cfg
    conf = cfg.get()
    bench_cfg = conf["benchmark"]

    if ctx:
        ctx_lengths = [int(x.strip()) for x in ctx.split(",") if x.strip()]
    else:
        ctx_lengths = bench_cfg["ctx_lengths"]

    tokens = tokens or bench_cfg["tokens"]

    import engine_proxy as proxy

    gpu = proxy.get_gpu_info()

    click.echo(f"\nGPU: {gpu.get('gpu_name', 'unknown')} ({gpu.get('arch', 'unknown')})")
    click.echo(f"Arch: {gpu.get('arch_name', 'unknown')}")
    click.echo("\nLoading INT4 engine…")

    result = proxy.load_engine()
    if result.get("status") == "error":
        click.echo(f"ERROR: {result.get('message')}", err=True)
        sys.exit(1)

    eng = proxy.get_engine()
    click.echo(f"Engine ready. Running benchmark ({tokens} tokens per point)…\n")

    col_w = 18
    click.echo(f"{'Context':<{col_w}}{'Decode speed'}")
    click.echo("-" * (col_w + 16))

    for ctx_len in ctx_lengths:
        try:
            tps = eng.benchmark_decode_cpp(n_tokens=tokens, ctx=ctx_len)
            click.echo(f"{str(ctx_len) + ' tokens':<{col_w}}{tps:.2f} t/s")
        except Exception as e:
            click.echo(f"{str(ctx_len) + ' tokens':<{col_w}}ERROR: {e}")

    click.echo("")


# ──────────────────────────────────────────────────────────────────────────────
# status
# ──────────────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--server-url", default="http://localhost:8080", show_default=True,
              help="rdna4-studio server URL to check")
@click.pass_context
def status(ctx_cmd, server_url):
    """Show GPU info and optionally server health."""
    import engine_proxy as proxy
    import config as cfg

    gpu = proxy.get_gpu_info()
    conf = cfg.get()

    click.echo("\n── GPU ──────────────────────────────────────")
    click.echo(f"  Name:     {gpu.get('gpu_name', 'unknown')}")
    click.echo(f"  Arch:     {gpu.get('arch', 'unknown')}  ({gpu.get('arch_name', 'unknown')})")
    click.echo(f"  VRAM:     {gpu.get('vram_used_mb', 0)} / {gpu.get('vram_total_mb', 0)} MB used")
    click.echo(f"  ROCm:     {gpu.get('rocm_version', 'unknown')}")
    if not gpu.get("supported"):
        click.echo("  Warning:  GPU arch not in known-supported list")

    click.echo("\n── Config ──────────────────────────────────")
    click.echo(f"  Context:  {conf['model']['max_context']} tokens")
    s = conf["sampling"]
    click.echo(f"  Sampling: temp={s['temperature']}  top_p={s['top_p']}  top_k={s['top_k']}  "
               f"rep_pen={s['repetition_penalty']}")

    # Check if server is running
    click.echo(f"\n── Server ({server_url}) ──────────────")
    try:
        import urllib.request, json as _json
        with urllib.request.urlopen(f"{server_url}/health", timeout=2) as r:
            d = _json.loads(r.read())
        click.echo(f"  Status:   running")
        click.echo(f"  Engine:   {'loaded' if d.get('engine_loaded') else 'not loaded'}")
        click.echo(f"  GPU arch: {d.get('gpu_arch', 'unknown')}")
        click.echo(f"  VRAM:     {d.get('vram_used_mb', 0)} / {d.get('vram_total_mb', 0)} MB")
    except Exception:
        click.echo("  Status:   not running")
    click.echo("")


if __name__ == "__main__":
    cli()
