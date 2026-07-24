# model-inference-latency

Fair Sentence Transformers encode latency / throughput benchmarking (H100-friendly).

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python bench_st_latency.py \
  --models sentence-transformers/all-MiniLM-L6-v2 \
           sentence-transformers/all-mpnet-base-v2 \
  --precision bf16 \
  --seq-lens 64 256 512 \
  --batch-sizes 1 32 128 256 \
  --out st_latency_results.json
```

### What it measures

| Metric | Meaning |
| --- | --- |
| `p50` / `p95` / `p99` (ms) | Encode latency percentiles (CUDA-synced) |
| `texts_per_sec` | Throughput for that batch size |
| `peak_vram_mb` | Peak CUDA **allocated** memory during timed encode |
| `weights_mb` | Sum of parameter + buffer bytes on GPU (model base weights) |
| `allocated_after_load_mb` | `memory_allocated` right after load, before encode |
| `activation_est_mb` | `peak_allocated − allocated_after_load` (activations / workspace estimate) |
| `reserved_after_load_mb` / `peak_reserved_mb` | PyTorch caching allocator reserved memory |

### Fairness notes

- Sequence length is enforced via **each model's tokenizer** (`padding=max_length`, truncation).
- Warmup + `torch.cuda.synchronize()` around timed calls.
- Models are unloaded between runs to limit VRAM bias.
- Prefer `--precision bf16` on H100; use `batch_size=1` for online latency and larger batches for indexing throughput.
- VRAM split is PyTorch allocator-based; `nvidia-smi` can still be higher due to CUDA context and fragmentation.
