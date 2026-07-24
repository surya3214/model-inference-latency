#!/usr/bin/env python3
"""Fair Sentence Transformers encode latency/throughput benchmark.

Designed for apples-to-apples comparison across architectures on GPU
(e.g. H100). Controls sequence length via each model's tokenizer,
synchronizes CUDA around timed calls, and reports p50/p95/p99 plus
throughput and a VRAM breakdown (weights vs activations vs reserved).

CUDA memory is isolated between models and between (seq_len, batch_size)
cells so earlier runs cannot inflate later VRAM stats.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


@dataclass
class VramStats:
    """CUDA memory snapshot for one encode cell (MB)."""

    weights_mb: float
    allocated_after_load_mb: float
    reserved_after_load_mb: float
    baseline_before_timed_mb: float
    peak_allocated_mb: float
    activation_est_mb: float
    peak_reserved_mb: float


@dataclass
class Result:
    model: str
    precision: str
    seq_len: int
    batch_size: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    texts_per_sec: float
    peak_vram_mb: float
    weights_mb: float
    allocated_after_load_mb: float
    reserved_after_load_mb: float
    baseline_before_timed_mb: float
    activation_est_mb: float
    peak_reserved_mb: float


def make_texts(n: int, seq_len: int, tokenizer) -> list[str]:
    """Build n strings that tokenize to roughly seq_len tokens each.

    Using the model's own tokenizer keeps token counts comparable across
    WordPiece vs BPE architectures ("same string" is not same compute).
    """
    raw = ["latency " * max(1, seq_len)] * n
    encoded = tokenizer(
        raw,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors=None,
    )
    return tokenizer.batch_decode(encoded["input_ids"], skip_special_tokens=True)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_cuda_memory() -> None:
    """Drop unreferenced tensors and return cached blocks to the driver."""
    gc.collect()
    if torch.cuda.is_available():
        sync()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sync()


def module_tensor_bytes(module: torch.nn.Module) -> int:
    """Sum bytes of parameters and buffers currently on CUDA."""
    total = 0
    for tensor in module.parameters():
        if tensor.is_cuda:
            total += tensor.numel() * tensor.element_size()
    for tensor in module.buffers():
        if tensor.is_cuda:
            total += tensor.numel() * tensor.element_size()
    return total


def measure_weights_mb(model: SentenceTransformer) -> float:
    """Parameter + buffer footprint on GPU (model base weights)."""
    if not torch.cuda.is_available():
        return 0.0
    return module_tensor_bytes(model) / (1024**2)


def cuda_mem_mb() -> tuple[float, float]:
    """Return (allocated_mb, reserved_mb)."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.memory_allocated() / (1024**2),
        torch.cuda.memory_reserved() / (1024**2),
    )


@torch.inference_mode()
def bench_one(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int,
    warmup: int,
    runs: int,
    weights_mb: float,
    allocated_after_load_mb: float,
    reserved_after_load_mb: float,
) -> tuple[np.ndarray, VramStats]:
    # Isolate allocator state from previous (L, B) cells so reserved/peak
    # are not polluted by larger earlier batches.
    if torch.cuda.is_available():
        sync()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sync()

    for _ in range(warmup):
        model.encode(texts, batch_size=batch_size, show_progress_bar=False)
    sync()

    # Activations from warmup should be freed; snapshot the true baseline
    # for this cell before timed runs (not the stale load-time value).
    baseline_before_timed_mb, _ = cuda_mem_mb()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        sync()

    times_ms: list[float] = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        model.encode(texts, batch_size=batch_size, show_progress_bar=False)
        sync()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    if torch.cuda.is_available():
        peak_allocated = torch.cuda.max_memory_allocated() / (1024**2)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024**2)
    else:
        peak_allocated = 0.0
        peak_reserved = 0.0

    vram = VramStats(
        weights_mb=float(weights_mb),
        allocated_after_load_mb=float(allocated_after_load_mb),
        reserved_after_load_mb=float(reserved_after_load_mb),
        baseline_before_timed_mb=float(baseline_before_timed_mb),
        peak_allocated_mb=float(peak_allocated),
        activation_est_mb=float(max(0.0, peak_allocated - baseline_before_timed_mb)),
        peak_reserved_mb=float(peak_reserved),
    )
    return np.asarray(times_ms, dtype=np.float64), vram


def load_model(name: str, precision: str, device: str) -> SentenceTransformer:
    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    model_kwargs = None
    if precision != "fp32":
        model_kwargs = {"torch_dtype": dtype_map[precision]}
    return SentenceTransformer(
        name,
        device=device,
        model_kwargs=model_kwargs,
        trust_remote_code=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fair ST encode latency/throughput benchmark (H100-friendly)."
    )
    p.add_argument("--models", nargs="+", required=True, help="Hub model ids or local paths")
    p.add_argument(
        "--precision",
        default="bf16",
        choices=["fp32", "fp16", "bf16"],
        help="Weight dtype (bf16 recommended on H100)",
    )
    p.add_argument(
        "--seq-lens",
        nargs="+",
        type=int,
        default=[16, 64, 128, 256, 512],
        help="Target token lengths (capped by each model's max_seq_length)",
    )
    p.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=[1, 8, 32, 128, 256],
        help="Batch sizes; use 1 for online latency, larger for throughput",
    )
    p.add_argument("--warmup", type=int, default=30, help="Warmup encode calls per cell")
    p.add_argument("--runs", type=int, default=200, help="Timed encode calls per cell")
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available)",
    )
    p.add_argument("--out", default="st_latency_results.json", help="JSON results path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    results: list[Result] = []

    for model_name in args.models:
        # Ensure previous model / cell allocator state cannot leak into this load.
        clear_cuda_memory()

        print(f"\n=== Loading {model_name} ({args.precision} on {args.device}) ===")
        model = load_model(model_name, args.precision, args.device)
        sync()

        weights_mb = measure_weights_mb(model)
        allocated_after_load_mb, reserved_after_load_mb = cuda_mem_mb()
        print(
            f"VRAM after load | weights={weights_mb:.0f}MB "
            f"allocated={allocated_after_load_mb:.0f}MB "
            f"reserved={reserved_after_load_mb:.0f}MB"
        )

        tok = model.tokenizer
        model_max = int(getattr(model, "max_seq_length", 0) or 0)

        for seq_len in args.seq_lens:
            max_len = min(seq_len, model_max) if model_max > 0 else seq_len

            for bs in args.batch_sizes:
                texts = make_texts(bs, max_len, tok)
                ms, vram = bench_one(
                    model,
                    texts,
                    bs,
                    args.warmup,
                    args.runs,
                    weights_mb=weights_mb,
                    allocated_after_load_mb=allocated_after_load_mb,
                    reserved_after_load_mb=reserved_after_load_mb,
                )
                mean_s = float(ms.mean()) / 1000.0
                result = Result(
                    model=model_name,
                    precision=args.precision,
                    seq_len=max_len,
                    batch_size=bs,
                    p50_ms=float(np.percentile(ms, 50)),
                    p95_ms=float(np.percentile(ms, 95)),
                    p99_ms=float(np.percentile(ms, 99)),
                    mean_ms=float(ms.mean()),
                    texts_per_sec=float(bs / mean_s) if mean_s > 0 else 0.0,
                    peak_vram_mb=vram.peak_allocated_mb,
                    weights_mb=vram.weights_mb,
                    allocated_after_load_mb=vram.allocated_after_load_mb,
                    reserved_after_load_mb=vram.reserved_after_load_mb,
                    baseline_before_timed_mb=vram.baseline_before_timed_mb,
                    activation_est_mb=vram.activation_est_mb,
                    peak_reserved_mb=vram.peak_reserved_mb,
                )
                results.append(result)
                print(
                    f"{result.model} | {result.precision} | "
                    f"L={result.seq_len} B={result.batch_size} | "
                    f"p50={result.p50_ms:.2f}ms p95={result.p95_ms:.2f}ms "
                    f"p99={result.p99_ms:.2f}ms | "
                    f"{result.texts_per_sec:.0f} txt/s | "
                    f"peak={result.peak_vram_mb:.0f}MB "
                    f"(weights={result.weights_mb:.0f} "
                    f"act≈{result.activation_est_mb:.0f} "
                    f"reserved={result.peak_reserved_mb:.0f})"
                )

        # Drop all references so GC can free CUDA tensors before the next model.
        del model
        del tok
        clear_cuda_memory()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nWrote {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
