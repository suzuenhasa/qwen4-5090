# qwen4-5090

Standalone zero-Python CUDA C++17 inference engine for **Qwen4-35B-A3B** (57B total parameters including the 20B n-gram Engram table and 2B DFlash2 drafter), designed for single-GPU pure-VRAM execution on the NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GB GDDR7, 170 SMs, 1,792 GB/s).

Unlike [qwen4-cuda](https://github.com/suzuenhasa/qwen4-cuda), which was built around expert caching and CPU/GPU co-execution for 8 GB GPUs, `qwen4-5090` keeps all 10,240 MoE experts, the full 10.7 GiB Engram table, the dense trunk, and the 5-layer DFlash2 speculative drafter permanently resident in VRAM. There is no expert cache, no PCIe expert streaming, and no host compute inside the token loop.

It supports two execution modes on Blackwell:
- **Exact GGUF (default)**: Runs the GGUF weights directly using Structure-of-Arrays (SOA) CUDA kernels with no requantization.
- **Blackwell `--super` (`sm_120a` Tensor Cores)**: Converts weights at load time into native Blackwell `NVFP4` (`e2m1` with block-16 `ue4m3` scales) for routed MoE experts and `MX` (`W8A8` `e4m3` for routers and hyper-connections, `W4A8` `e2m1 x e4m3` for dense projections and LMHead) with 8-bit FP8 activations and `M=1..16` batch support.

![Qwen4-35B-A3B RTX 5090 Benchmarks](qwen4_5090_benchmarks.png)

## Benchmark Summary (RTX 5090 32 GB, Single-Stream `B=1`, Native Linux)

All rows below were measured on the same NVIDIA RTX 5090 (32 GB GDDR7, `sm_120a`, power/vBIOS-capped at 2,490 MHz core / 13,801 MHz memory; stock 2,850+ MHz cards run roughly 9–10% faster). All 10,240 MoE experts, the full 10.7 GiB Engram table, and DFlash2 were resident in VRAM. Every speculative run matched its own `M=1` greedy reference token-for-token.

### 4-Workload Coding & Agent Suite (`--bench-suite`, max 256 tok/task, warmed steady-state)

| Configuration | VRAM | C++17 RingBuf | Python LRU-TTL | Code Refactor | JSON Rewrite | 4-Task Aggregate | Greedy Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `UD-IQ4_XS` Exact GGUF (`M=1` Ref) | 30.71 GiB | 333.56 | 333.22 | 324.32 | 321.52 | 327.96 tok/s | Reference |
| `UD-IQ4_XS` Exact GGUF (`DFlash2`) | 30.71 GiB | 622.85 | 926.27 | 912.96 | 1,130.74 | 847.17 tok/s | 936 / 936 |
| `UD-IQ2_XS` Exact GGUF (`DFlash2`) | 23.73 GiB | 694.36 | 983.92 | 1,031.30 | 1,125.48 | 915.51 tok/s | 912 / 912 |
| `UD-IQ4_XS --super` (`DFlash2`) | 30.80 GiB | **911.43** | 985.95 | 1,085.23 | 1,248.40 | **1,038.17 tok/s** | 994 / 994 |
| `UD-IQ4_XS --super --dflash-w4a8` | 30.80 GiB | 845.10 | 963.42 | 1,119.98 | 1,252.40 | 1,016.70 tok/s | 994 / 994 |
| `UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8` | 25.52 GiB | 678.87 | **1,122.21** | **1,212.82** | **1,309.47** | 993.95 tok/s | 928 / 928 |

### General & Unseen 4-Domain Benchmarks (`M=1`, 4-Domain Unseen `C=0.35`, Warm C++17)

| Configuration | `M=1` Decode | Warm C++17 (`96 tok`) | Unseen 4-Domain Agg | Unseen Peak (GWAS) | Parity |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `UD-IQ4_XS` Exact GGUF | 340.17 tok/s | 716.60 tok/s | 541.82 tok/s | 550.42 tok/s | 384 / 384 |
| `UD-IQ2_XS` Exact GGUF | 353.25 tok/s | 731.56 tok/s | 548.73 tok/s | 640.14 tok/s | 384 / 384 |
| `UD-IQ4_XS --super` | 357.03 tok/s | 825.31 tok/s | 624.32 tok/s | **744.70 tok/s** | 384 / 384 |
| `UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8` | **359.84 tok/s** | **835.41 tok/s** | **667.88 tok/s** | 723.62 tok/s | 384 / 384 |

Prefill (`51 tok`, `M=16` chunking in `--super`): **2,296.7 tok/s** (`UD-IQ4_XS --super`) and **2,381.5 tok/s** (`UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8`).

Full confidence-cutoff sweeps, per-domain unseen breakdowns, stock-clock RTX 5090 comparison against `qwen4-cuda v16`, hardware bandwidth roofs, and sample outputs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Architecture & Optimizations

1. **Zero-Offload Pure-VRAM Execution**: All 10,240 routed MoE experts, the 10.7 GiB `IQ4_NL` Engram table, and the 230 MiB DFlash2 drafter live in VRAM. Token embedding lookup, n-gram Engram hashing, and speculative verification run inside captured multi-stream CUDA Graphs.
2. **Blackwell `sm_120a` Mixed-Precision Super-Hybrid (`--super`)**:
   - **Routed MoE (`NVFP4` `m16n8k64` `e2m1` + block-16 `ue4m3`)**: Decodes 4-bit weights inside Blackwell Tensor Cores with fused `Gate+Up+SiLU+NVFP4` quantization (zero intermediate FP32 round-trip) and block-16 float scales that preserve DFlash2 acceptance (`5.39 tok/step` average across the coding suite). With `--nvfp4-keep-gu`, `UD-IQ2_XS` keeps exact 2-bit `IQ2_XS` Gate+Up and uses `NVFP4` for MoE Down, trimming VRAM to 25.52 GiB.
   - **Hyper-Connections & MoE Router (`MX W8A8` `m16n8k32` `e4m3 x e4m3`)**: 2-stage zero-barrier Split-K=16 HC Down + interleaved HC Up with fused `RMSNorm -> MXFP8` and inline `NVFP4`/`Q8_1` outputs; 2-stage zero-barrier `W8A8` MoE Router with `128 + M` zero-spill CTAs, parallel 8-warp softmax/top-8, and warp-ballot LPT deduplication (with automatic `nt >= 9` group splitting for `M=9..16`).
   - **Dense Projections & LMHead (`MX W4A8` `m16n8k32` `e2m1 x e4m3`)**: 8-bit FP8 activations for DeltaNet, full attention, shared experts, and a 510-CTA fused `W4A8 LMHead + Argmax` reading 270 MB once for up to 16 tokens in **168 us** (**1,609 GB/s**, 99.3% of the 2,490 MHz card's measured GDDR7 wire roof).
   - **Optional `W4A8` DFlash2 Drafter (`--dflash-w4a8`)**: Packs the 5-layer drafter's projections into `W4A8` (`Split-K=6` `w_down` reduced inside dynamic conv) for lower propose latency with zero effect on trunk weights or greedy parity.
3. **Zero-Extra-VRAM Exact GGUF SOA Kernels**: In default exact mode, `Q8_0`, `Q6_K`, interleaved `hc_*_up`, and 3D routed MoE tensors (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_XS`) are repacked in place into Structure-of-Arrays layouts for coalesced loads, paired with fused 510-CTA SOA `Q6_K LMHead + Argmax` (**1,654 GB/s** on stock-clock 5090), Mega-GDN (fusing Conv1d + DeltaNet recurrence + gated RMSNorm across 30 layers), and Programmatic Dependent Launch (`griddepcontrol`).
4. **Zero-Copy Speculative State & Async DFlash2 Overlap**:
   - Double-buffered ping-pong Gated DeltaNet recurrent states eliminate the 62.9 MB state snapshot copy on every speculative verification step.
   - `DFlash2::emit_inject_ops` fires asynchronously on a dedicated stream right after the final tap (Layer 36), hiding context injection behind Layers 36–39 and the trunk LMHead.
   - `MAX_BATCH=16` (`NT=1/2` register-tiled MMA) boosts prefill to **2,297–2,382 tok/s** and enables optional 2-block chained DFlash2 (`--chain`) and two-tier n-gram Prompt Lookup Drafting (`--pld`).

## Build

Requires `g++` (C++17) and CUDA Toolkit (`nvcc` 12.8+ for `sm_120a` NVFP4/MX PTX). Defaults to `-gencode arch=compute_120a,code=sm_120a`; portable fallbacks compile cleanly for older architectures (`sm_75` through `sm_90`).

```bash
# RTX 5090 (Blackwell sm_120a, default)
make -j$(nproc) all

# Build and run all CUDA kernel test suites (66 core + 9 NVFP4 + 16 MX tests)
make -j$(nproc) unit_test test_nvfp4 test_mx
./build/unit_test && ./build/test_nvfp4 && ./build/test_mx

# Other GPUs (for example RTX 4090 / RTX 2070)
make -j$(nproc) ARCH=-arch=sm_89 all
make -j$(nproc) ARCH=-arch=sm_75 unit_test && ./build/unit_test
```

## Usage

### Single Prompt (Recommended Blackwell `--super` Modes)

```bash
# 4-bit UD-IQ4_XS --super (30.8 GiB VRAM, highest aggregate throughput & quality)
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --super \
  --prompt "Write a lock-free SPSC ring buffer in C++17." \
  --max-tokens 256

# 2-bit UD-IQ2_XS --super hybrid (25.5 GiB VRAM, leaves ~6 GiB free for long context)
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --super --nvfp4-keep-gu --dflash-w4a8 \
  --prompt "Write a clean Python LRUTTLCache class." \
  --max-tokens 256
```

Omit `--super` to run in 100% exact GGUF mode. Shard 2 (`-00002-of-00002.gguf`, containing the Engram table) is auto-detected from the shard 1 path or can be passed explicitly with `--engram <path>`.

### Interactive Chat & OpenAI-Compatible HTTP Server

```bash
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --super --chat
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --super --serve 8080
```

### Benchmarks & Parity Checks

```bash
# 4-workload coding & agent suite (C++17 / Python / Code Refactor / JSON Rewrite + exact parity)
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --super --bench-suite --max-tokens 256

# Warm M=1 vs DFlash2 confidence sweep (96/96 exact greedy check)
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --super --bench --max-ctx 8192 --max-tokens 96

# 4-domain unseen-prompt suite (384/384 exact greedy check)
./qwen4-5090 --model <shard1.gguf> --dflash <dflash2.gguf> --super --bench-unseen --max-ctx 4096 --max-tokens 96
```

## Verification

- **Unit tests**: 91/91 passed on RTX 5090 (`sm_120a`: 66 core + 9 NVFP4 + 16 MX including `M=13` `NT=2` bit-exact checks at `0.000000e+00`) and 64/64 portable tests passed on RTX 2070 (`sm_75`), with 0 compiler warnings on both architectures.
- **End-to-end parity**: 100% exact greedy token match against the single-token (`M=1`) reference across every speculative configuration (`994/994` and `928/928` on `--bench-suite`, `96/96` on `--bench`, and `384/384` on `--bench-unseen`).

## License

See [LICENSE](LICENSE).
