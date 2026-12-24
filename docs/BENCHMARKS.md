# qwen4-5090 Detailed Benchmarks

All measurements below were collected on the same bare-metal Linux machine:
- **GPU**: NVIDIA GeForce RTX 5090 (32,607 MiB GDDR7, `sm_120`, 170 SMs, 1,792 GB/s peak bandwidth)
- **CPU**: Intel Xeon Gold 6530
- **Driver / CUDA**: NVIDIA 595.91.07 / CUDA 12.9 (`-O3 -std=c++17 -arch=sm_120 --use_fast_math`)

## Hardware Bandwidth Reference

Measured directly on the RTX 5090 via `nsys` node-level CUDA Graph profiling:
- Fused SOA `Q6_K` `LMHead + Argmax` (417 MB read, zero logits write): **252.2 us** (**1,654 GB/s**, 92.3% of pin peak).
- `UD-IQ2_XS` `M=1` minimum weight read (~2.43 GB/tok): theoretical bandwidth floor **1.50 ms/tok (667 tok/s)**; achieved **2.65 ms/tok (378 tok/s, 56.6% of hardware floor)**.

---

## 2-Bit `UD-IQ2_XS` (23.70 GiB VRAM, 10,240/10,240 Experts + Engram + DFlash2)

### Warm Prompt Sweep (`--bench --max-ctx 8192 --max-tokens 96`)

| Policy | Prefill | Decode Time (96 tok) | Decode Throughput | DFlash2 Acceptance | Mean tok/step | Greedy Parity vs M=1 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Reference (1-Graph) | 1,645.9 tok/s | 254.29 ms | **377.51 tok/s** | — | 1.00 | Reference |
| `DFlash2` Fixed `K=7` | 1,628.0 tok/s | 142.54 ms | **673.52 tok/s** | 72/175 (41.1%) | 3.88 | 96 / 96 EXACT |
| `DFlash2` `C=0.10` | 1,628.2 tok/s | 138.79 ms | **691.70 tok/s** | 72/132 (54.5%) | 3.88 | 96 / 96 EXACT |
| `DFlash2` `C=0.20` | 1,627.8 tok/s | 143.34 ms | **669.73 tok/s** | 71/117 (60.7%) | 3.73 | 96 / 96 EXACT |
| `DFlash2` `C=0.25` | 1,625.9 tok/s | 134.13 ms | **715.70 tok/s** | 70/116 (60.3%) | 3.59 | 96 / 96 EXACT |
| `DFlash2` `C=0.35` | 1,623.6 tok/s | 123.95 ms | **774.49 tok/s** | 70/101 (69.3%) | 3.59 | 96 / 96 EXACT |
| `DFlash2` `C=0.50` | 1,625.1 tok/s | 119.89 ms | **800.70 tok/s** | 68/89 (76.4%) | 3.52 | 96 / 96 EXACT |

### 4-Domain Unseen-Prompt Suite (`--bench-unseen --max-ctx 4096 --max-tokens 96`)

| Policy | Unseen-OCP | Unseen-Py | Unseen-GWAS | Unseen-Hist | Aggregate (384 tok) | Acceptance | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Ref | 378.05 | 379.37 | 377.77 | 377.69 | **378.22 tok/s** | — | 1.00 | 384 / 384 |
| Fixed `K=7` | 466.45 | 482.67 | 529.39 | 422.19 | **472.07 tok/s** | 24.8% | 2.73 | 384 / 384 |
| `C=0.15` | 411.69 | 567.34 | 592.44 | 502.48 | **508.28 tok/s** | 40.7% | 2.67 | 384 / 384 |
| `C=0.25` | 565.51 | 566.91 | 660.72 | 533.99 | **578.16 tok/s** | 49.4% | 2.57 | 384 / 384 |
| `C=0.35` | 596.87 | 574.55 | 676.61 | 527.93 | **589.27 tok/s** | 58.2% | 2.50 | 384 / 384 |
| `C=0.50` | 594.82 | 549.38 | **689.07** | 518.17 | **581.19 tok/s** | 67.5% | 2.37 | 384 / 384 |

---

## 4-Bit `UD-IQ4_XS` (30.68 GiB VRAM, 10,240/10,240 Experts + Engram + DFlash2)

### Warm Prompt Sweep (`--bench --max-ctx 8192 --max-tokens 96`)

| Policy | Prefill | Decode Time (96 tok) | Decode Throughput | DFlash2 Acceptance | Mean tok/step | Greedy Parity vs M=1 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Reference (1-Graph) | 1,626.1 tok/s | 265.38 ms | **361.74 tok/s** | — | 1.00 | Reference |
| `DFlash2` Fixed `K=7` | 1,608.5 tok/s | 149.48 ms | **642.21 tok/s** | 74/182 (40.7%) | 3.85 | 96 / 96 EXACT |
| `DFlash2` `C=0.10` | 1,606.9 tok/s | 165.50 ms | **580.05 tok/s** | 74/166 (44.6%) | 3.85 | 96 / 96 EXACT |
| `DFlash2` `C=0.20` | 1,606.3 tok/s | 152.24 ms | **630.57 tok/s** | 74/145 (51.0%) | 3.85 | 96 / 96 EXACT |
| `DFlash2` `C=0.25` | 1,605.8 tok/s | 149.20 ms | **643.42 tok/s** | 74/132 (56.1%) | 3.85 | 96 / 96 EXACT |
| `DFlash2` `C=0.35` | 1,608.0 tok/s | 134.27 ms | **715.00 tok/s** | 74/119 (62.2%) | 3.85 | 96 / 96 EXACT |
| `DFlash2` `C=0.50` | 1,606.7 tok/s | 127.18 ms | **754.82 tok/s** | 73/103 (70.9%) | 3.70 | 96 / 96 EXACT |

### 4-Domain Unseen-Prompt Suite (`--bench-unseen --max-ctx 4096 --max-tokens 96`)

| Policy | Unseen-OCP | Unseen-Py | Unseen-GWAS | Unseen-Hist | Aggregate (384 tok) | Acceptance | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Ref | 362.69 | 363.88 | 362.36 | 362.53 | **362.87 tok/s** | — | 1.00 | 384 / 384 |
| Fixed `K=7` | 559.77 | 487.94 | 463.39 | 441.82 | **484.42 tok/s** | 25.2% | 2.76 | 384 / 384 |
| `C=0.15` | 499.62 | 500.42 | 551.55 | 503.98 | **513.01 tok/s** | 40.2% | 2.70 | 384 / 384 |
| `C=0.25` | **675.63** | 571.28 | 570.71 | 520.68 | **579.43 tok/s** | 48.8% | 2.63 | 384 / 384 |
| `C=0.35` | 666.72 | 563.77 | 572.20 | 512.70 | **573.75 tok/s** | 54.8% | 2.49 | 384 / 384 |
| `C=0.50` | 655.00 | 550.60 | 581.79 | 514.68 | **571.05 tok/s** | 66.2% | 2.35 | 384 / 384 |

---

## Comparison Against `qwen4-cuda v16` (Same RTX 5090 Host)

| Quantization | Metric | qwen4-cuda v16 | qwen4-5090 | Ratio |
| :--- | :--- | ---: | ---: | ---: |
| `UD-IQ2_XS` | `M=1` Decode | 210.72 tok/s | 377.51 tok/s | 1.79x |
| `UD-IQ2_XS` | Warm `DFlash2` (`C=0.50`) | 528.89 tok/s | 800.70 tok/s | 1.51x |
| `UD-IQ2_XS` | Unseen 4-Domain Aggregate | 342.41 tok/s | 589.27 tok/s | 1.72x |
| `UD-IQ2_XS` | Unseen 4-Domain Peak | 459.60 tok/s | 689.07 tok/s | 1.50x |
| `UD-IQ4_XS` | `M=1` Decode | 197.07 tok/s | 361.74 tok/s | 1.84x |
| `UD-IQ4_XS` | Warm `DFlash2` (`C=0.50`) | 419.92 tok/s | 754.82 tok/s | 1.80x |
| `UD-IQ4_XS` | Unseen 4-Domain Aggregate | 293.84 tok/s | 579.43 tok/s | 1.97x |
| `UD-IQ4_XS` | Unseen 4-Domain Peak | 355.60 tok/s | 675.63 tok/s | 1.90x |

---

## Sample Coherence Output (`UD-IQ4_XS`, `C=0.50`)

Prompt: *"Explain why constant memory slows down divergent GPU table lookups in three concise bullet points."*

> - **Serialized Access:** Constant memory is optimized for broadcast scenarios where all threads in a warp access the same address; divergent lookups force the hardware to serialize these requests one-by-one rather than serving them in parallel.
> - **Cache Thrashing:** The dedicated constant cache is small and line-based; divergent accesses cause frequent cache misses and eviction of valid data, forcing expensive trips to slower global memory.
> - **Warp Stall:** The warp must wait for the slow...
