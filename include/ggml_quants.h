#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include "iq_tables.h"

// Exact GGML quantization types & block layouts used by Qwen4-35B-A3B GGUF
// Matching llama.cpp ggml-common.h bit-for-bit.

enum GGMLType : uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
};

#define QK_K 256
#define K_SCALE_SIZE 12
#define QK8_0 32
#define QK4_NL 32

// Note: All GGML block structs have ZERO natural padding (verified by static_assert),
// so we deliberately avoid #pragma pack(1) which degrades NVCC load/store codegen!

struct block_q8_0 {
    uint16_t d;          // fp16 scale
    int8_t   qs[QK8_0];  // 32 int8 quants
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size");

// Internal GPU activation block (FP32 scale & sum -> zero FP16 precision loss + 4-byte aligned!)
struct alignas(4) block_q8_1 {
    float  d;            // fp32 delta
    float  s;            // fp32 d * sum(qs)
    int8_t qs[QK8_0];    // 32 int8 quants
};
static_assert(sizeof(block_q8_1) == 40, "block_q8_1 size");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size");

struct block_q6_K {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");

struct block_q8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(sizeof(block_q8_K) == 292, "block_q8_K size");

struct block_iq4_nl {
    uint16_t d;
    uint8_t  qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size");

struct block_iq4_xs {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[QK_K / 64];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs size");

struct block_iq2_xxs {
    uint16_t d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs size");

struct block_iq2_xs {
    uint16_t d;
    uint16_t qs[QK_K / 8];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs size");

struct block_iq2_s {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s size");

struct block_iq3_xxs {
    uint16_t d;
    uint8_t  qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs size");

struct block_iq3_s {
    uint16_t d;
    uint8_t  qs[QK_K / 4];
    uint8_t  qh[QK_K / 32];
    uint8_t  signs[QK_K / 8];
    uint8_t  scales[QK_K / 64];
};
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s size");

#define IQ1S_DELTA 0.125f

struct block_iq1_s {
    uint16_t d;
    uint8_t  qs[QK_K / 8];
    uint16_t qh[QK_K / 32];
};
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s size");

struct block_iq1_m {
    uint8_t  qs[QK_K / 8];
    uint8_t  qh[QK_K / 16];
    uint8_t  scales[QK_K / 32];
};
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m size");

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline size_t ggml_type_block_size(GGMLType t) {
    switch (t) {
        case GGML_TYPE_F32:     return 1;
        case GGML_TYPE_F16:     return 1;
        case GGML_TYPE_BF16:    return 1;
        case GGML_TYPE_Q8_0:    return 32;
        case GGML_TYPE_Q8_1:    return 32;
        case GGML_TYPE_IQ4_NL:  return 32;
        case GGML_TYPE_Q4_K:    return 256;
        case GGML_TYPE_Q5_K:    return 256;
        case GGML_TYPE_Q6_K:    return 256;
        case GGML_TYPE_Q8_K:    return 256;
        case GGML_TYPE_IQ4_XS:  return 256;
        case GGML_TYPE_IQ2_XXS: return 256;
        case GGML_TYPE_IQ2_XS:  return 256;
        case GGML_TYPE_IQ2_S:   return 256;
        case GGML_TYPE_IQ3_XXS: return 256;
        case GGML_TYPE_IQ3_S:   return 256;
        case GGML_TYPE_IQ1_S:   return 256;
        case GGML_TYPE_IQ1_M:   return 256;
        default:                return 1;
    }
}

inline size_t ggml_type_byte_size(GGMLType t) {
    switch (t) {
        case GGML_TYPE_F32:     return 4;
        case GGML_TYPE_F16:     return 2;
        case GGML_TYPE_BF16:    return 2;
        case GGML_TYPE_Q8_0:    return sizeof(block_q8_0);
        case GGML_TYPE_Q8_1:    return sizeof(block_q8_1);
        case GGML_TYPE_IQ4_NL:  return sizeof(block_iq4_nl);
        case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);
        case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);
        case GGML_TYPE_Q8_K:    return sizeof(block_q8_K);
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);
        default:                return 0;
    }
}

inline const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGML_TYPE_F32:     return "F32";
        case GGML_TYPE_F16:     return "F16";
        case GGML_TYPE_BF16:    return "BF16";
        case GGML_TYPE_Q8_0:    return "Q8_0";
        case GGML_TYPE_Q8_1:    return "Q8_1";
        case GGML_TYPE_IQ4_NL:  return "IQ4_NL";
        case GGML_TYPE_Q4_K:    return "Q4_K";
        case GGML_TYPE_Q5_K:    return "Q5_K";
        case GGML_TYPE_Q6_K:    return "Q6_K";
        case GGML_TYPE_Q8_K:    return "Q8_K";
        case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_XS:  return "IQ2_XS";
        case GGML_TYPE_IQ2_S:   return "IQ2_S";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ3_S:   return "IQ3_S";
        case GGML_TYPE_IQ1_S:   return "IQ1_S";
        case GGML_TYPE_IQ1_M:   return "IQ1_M";
        default:                return "UNKNOWN";
    }
}

inline size_t ggml_row_nbytes(GGMLType t, int64_t ne0) {
    size_t bs = ggml_type_block_size(t);
    return (size_t(ne0) / bs) * ggml_type_byte_size(t);
}

// Host FP16 -> FP32 conversion (IEEE 754)
inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float res;
    std::memcpy(&res, &f, sizeof(res));
    return res;
}

inline float bf16_to_fp32_host(uint16_t b) {
    uint32_t f = uint32_t(b) << 16;
    float res;
    std::memcpy(&res, &f, sizeof(res));
    return res;
}

// Host row dequantization helpers (for token_embd & Engram IQ4_NL O(1) lookup!)
inline void dequant_row_iq4_nl_host(const block_iq4_nl* x, float* y, int64_t k) {
    int64_t nb = k / QK4_NL;
    for (int64_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_host(x[i].d);
        const uint8_t* qs = x[i].qs;
        for (int j = 0; j < 16; ++j) {
            y[i * 32 + j     ] = d * KVALUES_IQ4NL[qs[j] & 0xF];
            y[i * 32 + j + 16] = d * KVALUES_IQ4NL[qs[j] >> 4];
        }
    }
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

inline void dequant_row_host(GGMLType type, const void* src, float* dst, int64_t k) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, k * sizeof(float));
    } else if (type == GGML_TYPE_F16) {
        const uint16_t* p = (const uint16_t*)src;
        for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32_host(p[i]);
    } else if (type == GGML_TYPE_BF16) {
        const uint16_t* p = (const uint16_t*)src;
        for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32_host(p[i]);
    } else if (type == GGML_TYPE_Q8_0) {
        const block_q8_0* x = (const block_q8_0*)src;
        int64_t nb = k / 32;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            for (int j = 0; j < 32; ++j) dst[i * 32 + j] = d * x[i].qs[j];
        }
    } else if (type == GGML_TYPE_IQ4_NL) {
        dequant_row_iq4_nl_host((const block_iq4_nl*)src, dst, k);
    } else if (type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs* x = (const block_iq4_xs*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            const uint8_t* qs = x[i].qs;
            float* y = dst + i * QK_K;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                         (((x[i].scales_h >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j     ] = dl * KVALUES_IQ4NL[qs[j] & 0xF];
                    y[j + 16] = dl * KVALUES_IQ4NL[qs[j] >> 4];
                }
                y += 32;
                qs += 16;
            }
        }
    } else if (type == GGML_TYPE_Q4_K) {
        const block_q4_K* x = (const block_q4_K*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            float dmin = fp16_to_fp32_host(x[i].dmin);
            const uint8_t* q = x[i].qs;
            float* y = dst + i * QK_K;
            int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4_host(is + 0, x[i].scales, &sc, &m);
                float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4_host(is + 1, x[i].scales, &sc, &m);
                float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
                q += 32;
                is += 2;
            }
        }
    } else if (type == GGML_TYPE_Q5_K) {
        const block_q5_K* x = (const block_q5_K*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            float dmin = fp16_to_fp32_host(x[i].dmin);
            const uint8_t* ql = x[i].qs;
            const uint8_t* qh = x[i].qh;
            float* y = dst + i * QK_K;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4_host(is + 0, x[i].scales, &sc, &m);
                float d1 = d * sc, m1 = dmin * m;
                get_scale_min_k4_host(is + 1, x[i].scales, &sc, &m);
                float d2 = d * sc, m2 = dmin * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
    } else if (type == GGML_TYPE_Q6_K) {
        const block_q6_K* x = (const block_q6_K*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            const uint8_t* ql = x[i].ql;
            const uint8_t* qh = x[i].qh;
            const int8_t* sc = x[i].scales;
            float* y = dst + i * QK_K;
            for (int n = 0; n < QK_K; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int8_t q1 = int8_t((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = int8_t((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = int8_t((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    } else if (type == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs* x = (const block_iq2_xxs*)src;
        int64_t nb = k / QK_K;
        uint32_t aux32[2];
        const uint8_t* aux8 = (const uint8_t*)aux32;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                std::memcpy(aux32, x[i].qs + 4 * ib32, 2 * sizeof(uint32_t));
                float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = (const uint8_t*)(H_IQ2XXS_GRID + aux8[l]);
                    uint8_t signs = H_KSIGNS_IQ2XS[(aux32[1] >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = db * (float)grid[j] * ((signs & H_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
    } else if (type == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs* x = (const block_iq2_xs*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                float db[2] = {
                    d * (0.5f + (float)(x[i].scales[ib32] & 0xF)) * 0.25f,
                    d * (0.5f + (float)(x[i].scales[ib32] >>  4)) * 0.25f,
                };
                for (int l = 0; l < 4; ++l) {
                    uint16_t q = x[i].qs[4 * ib32 + l];
                    const uint8_t* grid = (const uint8_t*)(H_IQ2XS_GRID + (q & 511));
                    uint8_t signs = H_KSIGNS_IQ2XS[q >> 9];
                    float dl = db[l >> 1];
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * (float)grid[j] * ((signs & H_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
            }
        }
    } else if (type == GGML_TYPE_IQ2_S) {
        const block_iq2_s* x = (const block_iq2_s*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint8_t* signs = qs + QK_K / 8;
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                float db[2] = {
                    d * (0.5f + (float)(x[i].scales[ib32] & 0xF)) * 0.25f,
                    d * (0.5f + (float)(x[i].scales[ib32] >>  4)) * 0.25f,
                };
                for (int l = 0; l < 4; ++l) {
                    float dl = db[l >> 1];
                    uint32_t gidx = (uint32_t)qs[l] | (((uint32_t)qh[ib32] << (8 - 2 * l)) & 0x300u);
                    const uint8_t* grid = (const uint8_t*)(H_IQ2S_GRID + gidx);
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * (float)grid[j] * ((signs[l] & H_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 4;
                signs += 4;
            }
        }
    } else if (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs* x = (const block_iq3_xxs*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* scales_and_signs = qs + QK_K / 4;
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint32_t aux32;
                std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    uint8_t signs = H_KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127];
                    const uint8_t* grid1 = (const uint8_t*)(H_IQ3XXS_GRID + qs[2 * l + 0]);
                    const uint8_t* grid2 = (const uint8_t*)(H_IQ3XXS_GRID + qs[2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * (float)grid1[j] * ((signs & H_KMASK_IQ2XS[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * (float)grid2[j] * ((signs & H_KMASK_IQ2XS[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
    } else if (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s* x = (const block_iq3_s*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint8_t* signs = x[i].signs;
            float* y = dst + i * QK_K;
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                uint8_t sc4 = (ib32 & 1) ? (x[i].scales[ib32 >> 1] >> 4) : (x[i].scales[ib32 >> 1] & 0xF);
                float db = d * (float)(1 + 2 * sc4);
                for (int l = 0; l < 4; ++l) {
                    uint32_t g1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qh[ib32] << (8 - 2 * l)) & 256u);
                    uint32_t g2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qh[ib32] << (7 - 2 * l)) & 256u);
                    const uint8_t* grid1 = (const uint8_t*)(H_IQ3S_GRID + g1);
                    const uint8_t* grid2 = (const uint8_t*)(H_IQ3S_GRID + g2);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * (float)grid1[j] * ((signs[l] & H_KMASK_IQ2XS[j + 0]) ? -1.0f : 1.0f);
                        y[j + 4] = db * (float)grid2[j] * ((signs[l] & H_KMASK_IQ2XS[j + 4]) ? -1.0f : 1.0f);
                    }
                    y += 8;
                }
                qs += 8;
                signs += 4;
            }
        }
    } else if (type == GGML_TYPE_IQ1_S) {
        const block_iq1_s* x = (const block_iq1_s*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint16_t* qh = x[i].qh;
            float* y = dst + i * QK_K;
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                float dl = d * (float)(2 * ((qh[ib] >> 12) & 7) + 1);
                float delta = (qh[ib] & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
                for (int l = 0; l < 4; ++l) {
                    const int8_t* grid = (const int8_t*)(H_IQ1S_GRID + (qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8)));
                    for (int j = 0; j < 8; ++j) {
                        y[j] = dl * ((float)grid[j] + delta);
                    }
                    y += 8;
                }
                qs += 4;
            }
        }
    } else if (type == GGML_TYPE_IQ1_M) {
        const block_iq1_m* x = (const block_iq1_m*)src;
        int64_t nb = k / QK_K;
        for (int64_t i = 0; i < nb; ++i) {
            uint16_t sc[4];
            std::memcpy(sc, x[i].scales, sizeof(sc));
            uint16_t d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
            float d = fp16_to_fp32_host(d16);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            float* y = dst + i * QK_K;
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
                float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
                uint16_t idx[4] = {
                    (uint16_t)(qs[0] | ((uint16_t(qh[0]) << 8) & 0x700u)),
                    (uint16_t)(qs[1] | ((uint16_t(qh[0]) << 4) & 0x700u)),
                    (uint16_t)(qs[2] | ((uint16_t(qh[1]) << 8) & 0x700u)),
                    (uint16_t)(qs[3] | ((uint16_t(qh[1]) << 4) & 0x700u)),
                };
                float delta[4] = {
                    (qh[0] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[0] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
                    (qh[1] & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
                };
                for (int l = 0; l < 2; ++l) {
                    const int8_t* grid = (const int8_t*)(H_IQ1S_GRID + idx[l]);
                    for (int j = 0; j < 8; ++j) y[j] = dl1 * ((float)grid[j] + delta[l]);
                    y += 8;
                }
                for (int l = 2; l < 4; ++l) {
                    const int8_t* grid = (const int8_t*)(H_IQ1S_GRID + idx[l]);
                    for (int j = 0; j < 8; ++j) y[j] = dl2 * ((float)grid[j] + delta[l]);
                    y += 8;
                }
                qs += 4;
                qh += 2;
            }
        }
    }
}
