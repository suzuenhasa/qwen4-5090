# qwen4-5090

Standalone zero-Python CUDA C++17 inference engine for **Qwen4-35B-A3B** (57B total parameters including the 20B n-gram Engram table and 2B DFlash2 drafter), designed for single-GPU pure-VRAM execution on the NVIDIA RTX 5090 (Blackwell `sm_120a`, 32 GB GDDR7, 170 SMs, 1,792 GB/s).

Unlike [qwen4-cuda](https://github.com/suzuenhasa/qwen4-cuda), which was built around expert caching and CPU/GPU co-execution for 8 GB GPUs, `qwen4-5090` keeps all 10,240 MoE experts, the full 10.7 GiB Engram table, the dense trunk, and the 5-layer DFlash2 speculative drafter permanently resident in VRAM. There is no expert cache, no PCIe expert streaming, and no host compute inside the token loop.

It supports two execution modes on Blackwell:
- **Exact GGUF (default)**: Runs GGUF weights directly (including Unsloth Dynamic v3.5 `UD-IQ1_S`, `IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_XS`, `IQ3_S`, `UD-IQ4_XS`) using persistent work-stealing Structure-of-Arrays (SOA) CUDA kernels with no requantization.
- **Blackwell `--super` (`sm_120a` Tensor Cores)**: Converts weights at load time into native Blackwell `m16n8k64` Tensor-Core MoE formats (`4-bit NVFP4` `1.69 MiB/exp` default for 4-bit+ GGUFs, `3-bit Odd-e2m1 NV3` `1.31 MiB/exp` via `--nv3-moe` or auto-selected for sub-4-bit `IQ1_*`/`IQ2_*`/`IQ3_*` GGUFs, and `2-bit NV2` `0.94 MiB/exp` via `--nv2-moe`) paired with `MX` (`W8A8` `e4m3` for routers, hyper-connections, and Layer-1 Engram projections; `W4A8` `e2m1 x e4m3` for dense projections, Virtual-Group-0 shared experts, and LMHead), full zero-sync `propose_async -> device-masked verify` (`CASD-5090` `--casd` + Consensus/Unique-Prompt `Tail-PLD`), and `M=1..64` (`NT=1/2/4`) tiled prefill.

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

### Unlocked 600W RTX 5090 Highlights (`NV3` / `NV2` Tensor-Core MoE, Zero-Sync `CASD-5090`, Consensus `Tail-PLD`, `M=64` `NT=4` Prefill)

Measured on an unlocked 600W NVIDIA GeForce RTX 5090 (`sm_120a`, Driver 595.112.07 / CUDA 12.9, natural 96 MB hardware L2 LRU `L2-Pin: 0.0 MiB`, 100% `EXACT` greedy token parity against each configuration's own `M=1` reference):

| Configuration | VRAM | Load Time | `M=1` Decode | `--bench-suite` Peak | `--bench-suite` Agg | `--bench-unseen` Agg / Peak | Prefill (`51` / `740 tok`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ1_S --super --nv2-moe` (`2-bit NV2` MoE, `0.94 MiB/exp`) | **23.24 GiB** | 24.92 s | **400.42 tok/s** | **1,654.47 tok/s** (`1,560.37` no-PLD) | 1,098.43 tok/s | — | 3,194.8 tok/s |
| `UD-IQ4_XS --super --nv3-moe` (`3-bit NV3` MoE, `1.31 MiB/exp`) | 27.05 GiB | 24.79 s | 391.65 tok/s | **1,512.42 tok/s** (`CASD + Tail-PLD`) | **1,146.09 tok/s** (`CASD-5090`) | — | 3,150+ tok/s |
| `UD-IQ2_XS --super` (Auto `3-bit NV3` MoE, `1.31 MiB/exp`) | 26.99 GiB | 19.97 s | 400.39 tok/s | 1,485.60 tok/s (`CASD + Tail-PLD`) | 1,072.32 tok/s | 635.10 / **837.12 tok/s** | 3,186.7 tok/s |
| `UD-IQ1_S --super` (Auto `3-bit NV3` MoE, `1.31 MiB/exp`) | 26.99 GiB | **18.44 s** | 400.38 tok/s | 1,419.52 tok/s (`CASD + Tail-PLD`) | 1,011.05 tok/s | 628.98 / 706.39 tok/s | **3,194.8 tok/s** |
| `UD-IQ4_XS --super` (Full `4-bit NVFP4` MoE, `1.69 MiB/exp`) | 30.80 GiB | 22.09 s | 390.68 tok/s | 1,326.25 tok/s (`CASD + Tail-PLD`) | 1,051.26 tok/s | **661.40** / 748.60 tok/s | 2,988.3 / **2,935.0 tok/s** |
| `UD-IQ1_S` Exact SOA (`--dflash-mx --dflash-w4a8 --casd`) | **21.70 GiB** | — | 372.22 tok/s | 659.68 tok/s (`--bench`) | — | — | 1,449.0 tok/s |

Compared to the initial `v1` `--super` baseline (`b33fb36`), the upgraded Blackwell pipeline cuts startup load + quantization time by **2.03x** (`44.84s -> 22.09s`), breaks **400.4 tok/s** pure `M=1` single-token decode and **3,194.8 tok/s** short-prompt prefill (**2,935.0 tok/s** on 740-token prompts via `M=64` `NT=4` dynamic-SMEM `W4A8`), eliminates all 180 per-step fork/join stream syncs plus the mid-step host-GPU sync (`propose_async -> device-masked forward_trunk`), and pushes speculative throughput past **1,512 tok/s** on `UD-IQ4_XS --super --nv3-moe` and **1,654.47 tok/s** on Unsloth Dynamic v3.5 `UD-IQ1_S --super --nv2-moe`.

Full confidence-cutoff sweeps, per-domain unseen breakdowns, stock-clock RTX 5090 comparison against `qwen4-cuda v16`, hardware bandwidth roofs, and sample outputs are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Architecture & Optimizations

1. **Zero-Offload Pure-VRAM Execution**: All 10,240 routed MoE experts, the 10.7 GiB `IQ4_NL` Engram table, and the 230 MiB DFlash2 drafter live in VRAM. Token embedding lookup, n-gram Engram hashing, and speculative verification run inside captured multi-stream CUDA Graphs.
2. **Blackwell `sm_120a` Mixed-Precision Super-Hybrid (`--super`)**:
   - **Routed MoE (`NVFP4` / `NV3` / `NV2` `m16n8k64` `e2m1` + block-16 `ue4m3`)**: Feeds Blackwell `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` Tensor Cores directly in three pre-swizzled bitwidths:
     - **4-bit `NVFP4` (`1.69 MiB/exp`, `16.88 GiB` total)**: Default in `--super` for 4-bit+ GGUFs (`UD-IQ4_XS`).
     - **3-bit Odd-`e2m1` `NV3` (`--nv3-moe`, `1.31 MiB/exp`, `13.12 GiB` total, -22.2% MoE traffic & -3.75 GiB VRAM)**: Packs 3-bit discrete-scale-optimal symmetric Lloyd-Max codes over the 8 odd `e2m1` nibbles `±{0.5, 1.5, 3.0, 6.0}` (`(c3 << 1) | 0x11111111u`, 10 integer ops in registers). Auto-selected in `--super` for sub-4-bit GGUF expert tensors (`IQ1_*`/`IQ2_*`/`IQ3_*`) so 100% of MoE executes on Tensor Cores.
     - **2-bit `NV2` (`--nv2-moe`, `0.94 MiB/exp`, `9.38 GiB` total, -50% `W_q` MoE traffic)**: Packs 32 × 2-bit codes (`±{1.0, 3.0}`) per `uint2` and expands in 3 integer instructions per register (`nv2_expand8_e2m1`), reaching **400.42 tok/s** `M=1` and **1,654.47 tok/s** speculative decode in just **23.24 GiB** total VRAM.
   - **Hyper-Connections, Layer-1 Engram & MoE Router (`MX W8A8` `m16n8k32` `e4m3 x e4m3`)**: 2-stage zero-barrier Split-K=16 HC Down + interleaved HC Up with fused `RMSNorm -> MXFP8` and inline `NVFP4`/`Q8_1` outputs; lossless 8-bit `W8A8` Layer-1 Engram `ple_key`/`ple_val` projections with `d_M_actual` device masking; and 16-CTA fused `W8A8` MoE Router + LPT chunker.
   - **Dense Projections, Virtual-Group-0 Shared Experts & LMHead (`MX W4A8` `m16n8k32` `e2m1 x e4m3`)**: Single-stream trunk execution (0 per-step fork/join syncs) with Virtual-Group-0 shared experts fused into routed MoE, dynamic-SMEM `NT=4` `M=64` prefill (**2,935–3,195 tok/s**), and zero-barrier direct-slot `W4A8 LMHead + Argmax / Top-16`.
   - **L2-Resident `Q4_K` DFlash2 Drafter + Zero-Sync `CASD-5090` & Consensus `Tail-PLD`**: Keeps the 230.6 MiB `Q4_K` drafter compact inside Blackwell's natural 96 MB hardware L2 LRU while fusing zero-extra-VRAM `MXFP8` emission into `dflash_dynconv_side1_add_rmsnorm_q8_kernel` for the `W4A8` `LMHead Top-16` (optional `--dflash-w4a8` / `--dflash-w8a8` also supported). `propose_async` chains directly into device-masked `forward_trunk` with zero host-GPU syncs across fixed-cutoff and `--casd` (`CASD-5090`) steps, augmented by Consensus + Unique-Prompt-Span `Tail-PLD`.
3. **Zero-Extra-VRAM Exact GGUF SOA Kernels**: In default exact mode, `Q8_0`, `Q6_K`, interleaved `hc_*_up`, and 3D routed MoE tensors (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ4_XS`) are repacked in place into Structure-of-Arrays layouts for coalesced loads, paired with fused 510-CTA SOA `Q6_K LMHead + Argmax` (**1,654 GB/s** on stock-clock 5090), Mega-GDN (fusing Conv1d + DeltaNet recurrence + gated RMSNorm across 30 layers), and Programmatic Dependent Launch (`griddepcontrol`).
4. **Zero-Copy Speculative State & Async DFlash2 Overlap**:
   - Canonical FP16 double-buffered ping-pong Gated DeltaNet recurrent states (`31.5 MiB`, bit-exact replay vs `M=1`) eliminate the 63 MB state snapshot copy on every speculative verification step.
   - `DFlash2::emit_inject_ops` fires asynchronously on a dedicated stream right after the final tap (Layer 36), hiding context injection behind Layers 36–39 and the trunk LMHead.
   - `MAX_BATCH=64` (`NT=1/2/4` register-tiled MMA) boosts prefill up to **3,194.8 tok/s** (`51 tok`) and **2,935.0 tok/s** (`740 tok`) while enabling `M<=16` Consensus `Tail-PLD` and 2-block chained DFlash2 (`--chain`).

## Build

Requires `g++` (C++17) and CUDA Toolkit (`nvcc` 12.8+ for `sm_120a` NVFP4/MX PTX). Defaults to `-gencode arch=compute_120a,code=sm_120a`; portable fallbacks compile cleanly for older architectures (`sm_75` through `sm_90`).

```bash
# RTX 5090 (Blackwell sm_120a, default)
make -j$(nproc) all

# Build and run all CUDA kernel test suites (83 core + 13 NVFP4/NV3/NV2 + 18 MX = 114 tests)
make -j$(nproc) unit_test test_nvfp4 test_mx
./build/unit_test && ./build/test_nvfp4 && ./build/test_mx

# Other GPUs (for example RTX 4090 / RTX 2070)
make -j$(nproc) ARCH=-arch=sm_89 all
make -j$(nproc) ARCH=-arch=sm_75 unit_test && ./build/unit_test
```

## Usage

### Single Prompt (Recommended Blackwell `--super` Modes)

```bash
# 4-bit UD-IQ4_XS --super --nv3-moe (27.1 GiB VRAM, 1,146 tok/s 4-task aggregate, 1,512 tok/s peak)
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --super --nv3-moe --casd \
  --prompt "Write a lock-free SPSC ring buffer in C++17." \
  --max-tokens 256

# 4-bit UD-IQ4_XS --super (30.8 GiB VRAM, full 4-bit NVFP4 MoE, maximum unseen-domain accuracy)
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --super \
  --prompt "Write a lock-free SPSC ring buffer in C++17." \
  --max-tokens 256

# 2-bit UD-IQ2_XS --super (27.0 GiB VRAM, auto 3-bit NV3 Tensor-Core MoE, 837 tok/s unseen peak)
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --super --casd \
  --prompt "Write a clean Python LRUTTLCache class." \
  --max-tokens 256

# Unsloth Dynamic v3.5 UD-IQ1_S --super --nv2-moe (23.2 GiB VRAM, 400.4 tok/s M=1, up to 1,654.5 tok/s!)
./qwen4-5090 \
  --model Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --dflash Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --super --nv2-moe \
  --prompt "Rewrite these JSON records into normalized v2 schema." \
  --max-tokens 256
```

Omit `--super` to run in 100% exact GGUF mode (for example `UD-IQ1_S` Exact SOA uses just **21.70 GiB VRAM**, leaving nearly 10 GiB free for long KV context). Pass `--casd` to enable the online L2-aware Renewal-Reward `CASD-5090` speculative horizon controller and zero-sync `propose_async -> verify` loop.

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

- **Unit tests**: **114/114 passed** on RTX 5090 (`sm_120a`: 83 core including canonical FP16 GDN bit-exact replay/prefill, Unsloth v3.5 `IQ1_S`/`IQ1_M` persistent SOA MoE, `NT=4` dynamic-SMEM `W4A8` prefill, zero-barrier direct-slot `LMHead Top-16`, and `CASD-5090` + 13 NVFP4/`NV3`/`NV2` Tensor-Core MoE tests + 18 MX `W4A8`/`W8A8` tests) with 0 compiler warnings.
- **End-to-end parity**: 100% exact greedy token match against each configuration's single-token (`M=1`) reference across every speculative configuration (`969/969`, `958/958`, `942/942`, `893/893`, and `888/888` on `--bench-suite`; `128/128` on `--bench`; and `384/384` on `--bench-unseen`).

## License

See [LICENSE](LICENSE).
