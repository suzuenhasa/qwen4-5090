# qwen4-5090 Detailed Benchmarks

All measurements below are single-stream (`B=1`) on bare-metal Linux with all 10,240 MoE experts, the full 10.7 GiB Engram table, and the 5-layer DFlash2 drafter resident in VRAM.

## Test Hardware Notes

Results come from two bare-metal RTX 5090 hosts (clearly separated below so clock differences are never mixed):
1. **Primary Blackwell `sm_120a` Host (Sections 1–4)**: NVIDIA GeForce RTX 5090 (31.45 GiB usable / 32 GB GDDR7, `sm_120a`, 170 SMs, CUDA 12.9). This rental card was vBIOS/power-capped at **2,490 MHz core / 13,801 MHz memory** (~9.5% below a stock 2,850+ MHz RTX 5090). Measured GDDR7 wire roof via `nsys`: **1,609 GB/s** on fused 510-CTA `W4A8 LMHead + Argmax` (**167.85 us** for 270 MB, 99.3% of the card's wire ceiling).
2. **Stock-Clock RTX 5090 Comparison Host (Section 5)**: NVIDIA GeForce RTX 5090 (32,607 MiB GDDR7, `sm_120`, 170 SMs, Driver 595.91.07 / CUDA 12.9) + Intel Xeon Gold 6530, used for the apples-to-apples Exact GGUF `qwen4-5090` vs `qwen4-cuda v16` comparison. Measured fused SOA `Q6_K LMHead + Argmax` (417 MB): **252.2 us** (**1,654 GB/s**, 92.3% of 1,792 GB/s pin peak).

---

## 1. 4-Workload Coding & Agent Suite (`--bench-suite`, max 256 tok/task, warmed steady-state)

Measured on the Primary RTX 5090 host (2,490 MHz capped). Tasks: C++17 lock-free ring buffer, Python `LRUTTLCache`, C++ `ServiceConfig` refactor, and 5-object JSON schema rewrite. Every speculative run matched its own `M=1` reference at 100% exact greedy token parity.

### Summary Across Configurations (`DFlash2 K<=7, C=0.25`)

| Configuration | VRAM Used | C++17 RingBuf | Python LRU-TTL | Code Refactor | JSON Rewrite | 4-Task Aggregate | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `UD-IQ4_XS` Exact GGUF (`M=1` Ref) | 30.71 GiB | 333.56 | 333.22 | 324.32 | 321.52 | 327.96 tok/s | 1.00 | 936 / 936 |
| `UD-IQ4_XS` Exact GGUF (`DFlash2`) | 30.71 GiB | 622.85 | 926.27 | 912.96 | 1,130.74 | 847.17 tok/s | 4.73 | 936 / 936 |
| `UD-IQ2_XS` Exact GGUF (`M=1` Ref) | 23.73 GiB | 345.71 | 344.94 | 335.33 | 332.80 | 339.73 tok/s | 1.00 | 912 / 912 |
| `UD-IQ2_XS` Exact GGUF (`DFlash2`) | 23.73 GiB | 694.36 | 983.92 | 1,031.30 | 1,125.48 | 915.51 tok/s | 5.34 | 912 / 912 |
| `UD-IQ4_XS --super` (`M=1` Ref) | 30.80 GiB | 350.36 | 349.44 | 339.34 | 337.17 | 344.19 tok/s | 1.00 | 994 / 994 |
| `UD-IQ4_XS --super` (`DFlash2`) | 30.80 GiB | **911.43** | 985.95 | 1,085.23 | 1,248.40 | **1,038.17 tok/s** | **5.39** | 994 / 994 |
| `UD-IQ4_XS --super --dflash-w4a8` | 30.80 GiB | 845.10 | 963.42 | 1,119.98 | 1,252.40 | 1,016.70 tok/s | 5.28 | 994 / 994 |
| `UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8` (`M=1`) | 25.52 GiB | 353.42 | 351.71 | 343.17 | 340.25 | 347.42 tok/s | 1.00 | 928 / 928 |
| `UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8` (`DFlash2`) | 25.52 GiB | 678.87 | **1,122.21** | **1,212.82** | **1,309.47** | 993.95 tok/s | 4.81 | 928 / 928 |

### Speculative Policy Ablation on `UD-IQ4_XS --super` (`--bench-suite`)

| Policy | C++17 RingBuf | Python LRU-TTL | Code Refactor | JSON Rewrite | Aggregate | Mean tok/step | Acceptance | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Reference | 350.36 | 349.44 | 339.34 | 337.17 | 344.19 tok/s | 1.00 | — | 994 / 994 |
| `DFlash2` (`K<=7, C=0.25`) | **911.43** | **985.95** | **1,085.23** | **1,248.40** | **1,038.17 tok/s** | 5.39 | 75.2% | 994 / 994 |
| `DFlash2 + PLD` (6-gram/4-gram) | 913.30 | 962.20 | 928.04 | 987.86 | 945.78 tok/s | 5.14 | 56.4% | 994 / 994 |
| `DFlash2 + Chain` (`M<=15`) | 864.73 | 863.90 | 1,015.79 | 952.60 | 918.97 tok/s | **5.72** | 57.9% | 994 / 994 |
| `DFlash2 + Chain + PLD` | 868.13 | 862.43 | 906.05 | 935.98 | 890.90 tok/s | 5.36 | 51.3% | 994 / 994 |

*Why `DFlash2 (K<=7)` outperforms `--chain` and `--pld` on this MoE architecture*: Expanding the verification batch from `M=8` to `M=15..16` raises mean tokens/step (`5.39 -> 5.72` on `UD-IQ4_XS` and `7.00 -> 8.62` on `UD-IQ2_XS` JSON Rewrite), but in a 256-expert top-8 MoE each additional speculative token activates additional unique experts (~80–100 unique experts at `M=15` vs ~45–55 at `M=8`), increasing routed MoE GDDR7 traffic faster than acceptance grows. Keeping `MAX_BATCH=16` (`NT=2`) still boosts prefill by **+33% to +45%** (`1,646 -> 2,382 tok/s`) while keeping decode `K<=7` as the fastest default.

---

## 2. 4-Domain Unseen-Prompt Suite (`--bench-unseen`, 96 tok/domain = 384 tok)

Measured on the Primary RTX 5090 host (2,490 MHz capped). Four unrelated, previously unseen prompts across plasma physics (`Unseen-OCP`), Python asyncio (`Unseen-Py`), statistical genomics (`Unseen-GWAS`), and Bronze Age history (`Unseen-Hist`). Every policy achieved **384/384 exact greedy parity** against its own `M=1` reference.

### `UD-IQ4_XS --super` (30.80 GiB VRAM)

| Policy | Unseen-OCP | Unseen-Py | Unseen-GWAS | Unseen-Hist | Aggregate (384 tok) | Acceptance | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Ref | 357.04 | 356.71 | 356.86 | 356.92 | 356.88 tok/s | — | 1.00 | 384 / 384 |
| Fixed `K=7` | 560.28 | 454.28 | 675.48 | 450.97 | 520.56 tok/s | 24.4% | 2.71 | 384 / 384 |
| `C=0.25` | 485.79 | 494.21 | 699.18 | 566.81 | 549.72 tok/s | 54.7% | 2.63 | 384 / 384 |
| `C=0.35` | **652.40** | **569.77** | **744.70** | 562.98 | **624.32 tok/s** | 61.2% | 2.56 | 384 / 384 |
| `C=0.50` | 612.26 | 557.73 | 700.01 | 542.40 | 597.15 tok/s | 70.1% | 2.36 | 384 / 384 |
| `C=0.25 + Chain + PLD` | 526.59 | 554.13 | 694.47 | 526.75 | 568.02 tok/s | 51.7% | 2.67 | 384 / 384 |

### `UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8` (25.52 GiB VRAM)

| Policy | Unseen-OCP | Unseen-Py | Unseen-GWAS | Unseen-Hist | Aggregate (384 tok) | Acceptance | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Ref | 360.08 | 361.41 | 359.89 | 359.79 | 360.29 tok/s | — | 1.00 | 384 / 384 |
| Fixed `K=7` | 546.07 | 523.04 | 591.76 | 598.08 | 562.98 tok/s | 26.9% | 2.88 | 384 / 384 |
| `C=0.25` | 405.56 | 660.54 | 702.04 | 684.82 | 582.73 tok/s | 58.5% | 2.82 | 384 / 384 |
| `C=0.35` | **669.59** | 614.08 | 716.13 | **679.88** | **667.88 tok/s** | 67.0% | 2.73 | 384 / 384 |
| `C=0.50` | 628.46 | 625.78 | **723.62** | 662.18 | 657.75 tok/s | 78.1% | 2.59 | 384 / 384 |
| `C=0.25 + Chain + PLD` | 590.62 | 585.29 | 624.33 | 626.59 | 606.12 tok/s | 55.1% | 2.82 | 384 / 384 |

### Exact GGUF Baselines on Same 2,490 MHz Host (`--bench-unseen`, 384/384 Exact Parity)

| Configuration | `M=1` Ref | Unseen-OCP | Unseen-Py | Unseen-GWAS | Unseen-Hist | Aggregate (`C=0.35`) | Acceptance |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ4_XS` Exact GGUF | 340.17 | 635.57 | 535.56 | 542.95 | 476.16 | **541.82 tok/s** | 54.8% |
| `UD-IQ2_XS` Exact GGUF | 353.25 | 556.15 | 536.35 | 626.76 | 492.23 | **548.73 tok/s** | 58.2% |

---

## 3. Warm C++17 Prompt Confidence Sweep (`--bench`, 51 prompt tok, 96 output tok)

Measured on the Primary RTX 5090 host (2,490 MHz capped).

### `UD-IQ4_XS --super` (30.80 GiB VRAM)

| Policy | Prefill | Decode Time (96 tok) | Decode Throughput | DFlash2 Acceptance | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Reference | **2,296.7 tok/s** | 268.88 ms | 357.03 tok/s | — | 1.00 | Reference |
| `DFlash2` Fixed `K=7` | 2,266.2 tok/s | 119.76 ms | 801.58 tok/s | 76/161 (47.2%) | 4.30 | 96 / 96 EXACT |
| `DFlash2` `C=0.10` | 2,266.8 tok/s | 129.20 ms | 743.04 tok/s | 76/147 (51.7%) | 4.30 | 96 / 96 EXACT |
| `DFlash2` `C=0.25` | 2,265.8 tok/s | 116.32 ms | **825.31 tok/s** | 76/115 (66.1%) | 4.30 | 96 / 96 EXACT |
| `DFlash2` `C=0.35` | 2,267.4 tok/s | 124.38 ms | 771.82 tok/s | 73/107 (68.2%) | 3.81 | 96 / 96 EXACT |
| `DFlash2` `C=0.50` | 2,267.6 tok/s | 116.96 ms | 820.76 tok/s | 74/91 (81.3%) | 3.74 | 96 / 96 EXACT |

### `UD-IQ2_XS --super --nvfp4-keep-gu --dflash-w4a8` (25.52 GiB VRAM)

| Policy | Prefill | Decode Time (96 tok) | Decode Throughput | DFlash2 Acceptance | Mean tok/step | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `M=1` Reference | **2,381.5 tok/s** | 266.79 ms | 359.84 tok/s | — | 1.00 | Reference |
| `DFlash2` Fixed `K=7` | 2,346.2 tok/s | 130.69 ms | 734.56 tok/s | 72/182 (39.6%) | 3.77 | 96 / 96 EXACT |
| `DFlash2` `C=0.20` | 2,345.5 tok/s | 121.08 ms | 792.90 tok/s | 70/123 (56.9%) | 3.59 | 96 / 96 EXACT |
| `DFlash2` `C=0.25` | 2,346.5 tok/s | 118.59 ms | 809.49 tok/s | 69/112 (61.6%) | 3.56 | 96 / 96 EXACT |
| `DFlash2` `C=0.35` | 2,346.4 tok/s | 114.91 ms | **835.41 tok/s** | 68/97 (70.1%) | 3.52 | 96 / 96 EXACT |
| `DFlash2` `C=0.50` | 2,344.7 tok/s | 116.26 ms | 825.75 tok/s | 67/87 (77.0%) | 3.39 | 96 / 96 EXACT |

---

## 4. Sample Coherence Output (`UD-IQ4_XS --super`, Greedy)

Prompt: *"Write a clean Python class LRUTTLCache(capacity, ttl_seconds) using collections.OrderedDict with get(key), put(key, value), and lazy expiration. Output concise code only."*

```python
from collections import OrderedDict
from time import monotonic


class LRUTTLCache:
    """LRU cache with per-entry TTL and lazy expiration."""

    def __init__(self, capacity, ttl_seconds):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.ttl = ttl_seconds
        self._data = OrderedDict()  # key -> (value, expires_at)

    def _expired(self, entry):
        return monotonic() >= entry[1]

    def get(self, key, default=None):
        entry = self._data.get(key)
        if entry is None:
            return default
        if self._expired(entry):
            del self._data[key]
            return default
        self._data.move_to_end(key)
        return entry[0]

    def put(self, key, value):
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (value, monotonic() + self.ttl)
        while len(self._data) > self.capacity:
            self._data.popitem(last...
```
*(Truncated at `--max-tokens 256`.)*

---

## 5. Exact GGUF Comparison Against `qwen4-cuda v16` (Stock-Clock RTX 5090 + Xeon Gold 6530)

Measured earlier on an uncapped stock-clock RTX 5090 (Exact GGUF mode, pre-`--super`) comparing `qwen4-5090` directly against the 8 GB offloading engine `qwen4-cuda v16` on the same machine:

| Quantization | Metric | qwen4-cuda v16 | qwen4-5090 (Exact GGUF) | Ratio |
| :--- | :--- | ---: | ---: | ---: |
| `UD-IQ2_XS` | `M=1` Decode | 210.72 tok/s | 377.51 tok/s | 1.79x |
| `UD-IQ2_XS` | Warm `DFlash2` (`C=0.50`) | 528.89 tok/s | 800.70 tok/s | 1.51x |
| `UD-IQ2_XS` | Unseen 4-Domain Aggregate (`C=0.35`) | 342.41 tok/s | 589.27 tok/s | 1.72x |
| `UD-IQ2_XS` | Unseen 4-Domain Peak (`Unseen-GWAS`) | 459.60 tok/s | 689.07 tok/s | 1.50x |
| `UD-IQ4_XS` | `M=1` Decode | 197.07 tok/s | 361.74 tok/s | 1.84x |
| `UD-IQ4_XS` | Warm `DFlash2` (`C=0.50`) | 419.92 tok/s | 754.82 tok/s | 1.80x |
| `UD-IQ4_XS` | Unseen 4-Domain Aggregate (`C=0.25`) | 293.84 tok/s | 579.43 tok/s | 1.97x |
| `UD-IQ4_XS` | Unseen 4-Domain Peak (`Unseen-OCP`) | 355.60 tok/s | 675.63 tok/s | 1.90x |
