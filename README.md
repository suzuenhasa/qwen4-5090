# qwen4-5090

Standalone zero-Python CUDA C++17 inference engine for **Qwen4-35B-A3B** (57B total parameters including the 20B n-gram Engram table and 2B DFlash2 drafter), designed for single-GPU pure-VRAM execution on the NVIDIA RTX 5090 (Blackwell `sm_120`, 32 GB GDDR7, 170 SMs, 1,792 GB/s).

Unlike [qwen4-cuda](https://github.com/suzuenhasa/qwen4-cuda), which was built around expert caching and CPU/GPU co-execution for 8 GB cards, `qwen4-5090` keeps all 10,240 MoE experts, the full 10.7 GiB Engram table, the dense trunk, and the 5-layer DFlash2 speculative drafter permanently resident in VRAM. There is no expert cache, no PCIe expert streaming, and no host work inside the token loop.

![Qwen4-35B-A3B RTX 5090 Benchmarks](qwen4_5090_benchmarks.png)

## Benchmark Summary (RTX 5090 32 GB, Native Linux)

Measured on the same NVIDIA RTX 5090 (32 GB GDDR7, `sm_120`, CUDA 12.9) and Intel Xeon Gold 6530 host against `qwen4-cuda v16`. Every `qwen4-5090` speculative result below matched the single-token (`M=1`) reference at **96/96 exact greedy parity** on the warm prompt and **384/384 exact greedy parity** across the 4-domain unseen suite.

### 2-Bit (`UD-IQ2_XS`, 23.70 GiB VRAM)

| Workload | qwen4-cuda v16 | qwen4-5090 | Speedup | Exact Greedy Parity |
| :--- | ---: | ---: | ---: | :---: |
| Prefill (51 tok) | — | **1,645.9 tok/s** | — | — |
| Decode `M=1` (no speculation) | 210.72 tok/s | **377.51 tok/s** | 1.79x | Reference |
| Warm `DFlash2` (`C=0.50`) | 528.89 tok/s | **800.70 tok/s** | 1.51x | 96 / 96 |
| Unseen 4-Domain Aggregate (`C=0.35`) | 342.41 tok/s | **589.27 tok/s** | 1.72x | 384 / 384 |
| Unseen 4-Domain Peak (`Unseen-GWAS`, `C=0.50`) | 459.60 tok/s | **689.07 tok/s** | 1.50x | 96 / 96 |

### 4-Bit (`UD-IQ4_XS`, 30.68 GiB VRAM)

| Workload | qwen4-cuda v16 | qwen4-5090 | Speedup | Exact Greedy Parity |
| :--- | ---: | ---: | ---: | :---: |
| Prefill (51 tok) | — | **1,626.1 tok/s** | — | — |
| Decode `M=1` (no speculation) | 197.07 tok/s | **361.74 tok/s** | 1.84x | Reference |
| Warm `DFlash2` (`C=0.50`) | 419.92 tok/s | **754.82 tok/s** | 1.80x | 96 / 96 |
| Unseen 4-Domain Aggregate (`C=0.25`) | 293.84 tok/s | **579.43 tok/s** | 1.97x | 384 / 384 |
| Unseen 4-Domain Peak (`Unseen-OCP`, `C=0.25`) | 355.60 tok/s | **675.63 tok/s** | 1.90x | 96 / 96 |

Full confidence-cutoff sweeps, per-domain unseen breakdowns, hardware bandwidth roofs, and sample outputs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What Changed for RTX 5090

1. **Zero-Offload Pure-VRAM Layout**: All 10,240 routed MoE experts, the 10.7 GiB `IQ4_NL` Engram table, and the 230 MiB DFlash2 drafter live in VRAM. Token embedding lookup, n-gram Engram hashing, and DFlash2 verification run entirely on the GPU inside captured CUDA Graphs.
2. **Zero-Extra-VRAM SOA Weight Repacking**: At load time, `Q8_0`, `Q6_K`, interleaved hyper-connection (`hc_*_up`), and routed MoE experts (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_XS`) are repacked in place on the host into Structure-of-Arrays layouts so every warp issues aligned coalesced loads without increasing VRAM footprint.
3. **170-SM Kernel Redesign & Blackwell `sm_120` PTX**:
   - Fused SOA `Q6_K` `LMHead + Argmax` (510 CTAs = 3.00 waves across 170 SMs, `X` pinned in shared memory, PTX `lop3.b32` bit-packing, zero logits writeback) reaches **1,654 GB/s** (`252 us` for 417 MB, 92.3% of the 1,792 GB/s GDDR7 peak).
   - Queue-buffered SOA `Q6_K` `LMHead + Top-16` for DFlash2 avoids per-iteration warp synchronization and keeps shared memory under 24 KB per CTA.
   - 257-CTA `LDG.256` (`ld.global.nc.v8.f32`) fused MoE router computes the 256-expert router GEMM, softmax, top-8 selection, deterministic warp-ballot group deduplication, and the shared-expert scalar gate in a single kernel.
   - Blackwell `LDG.256` (`ld.global.nc.L1::no_allocate.v8.u32`) zero-loop `hc_down`, 256-CTA Split-C `hc_up` for `M=1` (bit-exact with the L2-broadcast `M>=2` kernel), and Programmatic Dependent Launch (`griddepcontrol`) across trunk graph nodes.
   - Direct L1 `__ldg` reads for `IQ2_XS` / `IQ2_S` / `IQ3_XXS` codebooks in SOA MoE kernels, avoiding per-CTA shared-memory copies and 64-bit shared-memory bank conflicts.
4. **Zero-Copy Speculative State & Split-K DFlash2**:
   - Double-buffered ping-pong Gated DeltaNet recurrent states eliminate the 62.9 MB state snapshot copy on every speculative verification step.
   - Fused `[wq; wk; wv]` projection, 8-warp Split-KV attention, and Split-K `Q4_K` `mma.sync.aligned.m16n8k32` (`sk=4` for `w_down`, `sk=5` for `fc_w`) with fused Split-K reduction inside the following RMSNorm/Conv kernel.

## Build

Requires `g++` (C++17) and CUDA Toolkit (`nvcc`). Defaults to `-arch=sm_120` for RTX 5090; portable fallbacks are compiled automatically for older architectures (`sm_75` through `sm_90`).

```bash
# RTX 5090 (Blackwell sm_120, default)
make -j$(nproc) all

# Build and run the 60-test CUDA kernel verification suite
make -j$(nproc) test

# Other GPUs (for example RTX 4090 / RTX 2070)
make -j$(nproc) ARCH=-arch=sm_89 all
make -j$(nproc) ARCH=-arch=sm_75 test
```

## Usage

### Single Prompt

```bash
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --dflash-conf 0.35 \
  --prompt "Write a lock-free SPSC ring buffer in C++17." \
  --max-tokens 256
```

Shard 2 (`-00002-of-00002.gguf`, containing the Engram table) is auto-detected from the shard 1 path or can be passed explicitly with `--engram <path>`.

### Interactive Chat

```bash
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat
```

### OpenAI-Compatible HTTP Server

```bash
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --serve 8080
```

### Benchmarks & Parity Checks

```bash
# Warm M=1 vs DFlash2 confidence sweep (96/96 exact greedy check)
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --bench --max-ctx 8192 --max-tokens 96

# 4-domain unseen-prompt suite (384/384 exact greedy check)
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --bench-unseen --max-ctx 4096 --max-tokens 96
```

## Verification

- **Unit tests**: 60/60 passed, 0 failed, 0 compiler warnings on both RTX 5090 (`sm_120`) and RTX 2070 (`sm_75`).
- **End-to-end parity**: 96/96 exact greedy token match on the warm benchmark across all 6 DFlash2 policies and 384/384 exact greedy token match across all 5 unseen-prompt policies for both `UD-IQ2_XS` and `UD-IQ4_XS`.

## License

See [LICENSE](LICENSE).
