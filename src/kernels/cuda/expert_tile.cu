// src/kernels/cuda/expert_tile.cu - the verify-window's routed experts on tensor cores (NVFP4 weights).
//
// Adapted from basalt's expert_tile.cuh (xt), NVFP4 only: a work item is 128 weight rows x one tile of up to 8
// entries of one expert over the whole K; each weight decodes once a tile, straight from the staged codes into the
// MMA's A fragments in registers; K streams in chunks of 128 values through NS shared-memory stages (cp.async,
// weights read once: evict-first).  The activations stay in natural row order (basalt stages them as pairs); the
// B fragment reads them at the k16 block's offsets directly.
//
// Numerics.  A weight decodes exactly into the MMA's A type: NVFP4 as E2M1 times its UE4M3 sub-block scale in f16.
// An output is the sum of four fp32 MMA chains over K, chain m taking the m-th k16 product of every 64 values in K
// order, added as (c0 + c1) + (c2 + c3), then times the expert's FP32 scale.  Nothing depends on the tile's shape,
// its other entries or the call's size.

#include "strata/kernels/expert_tile.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>

namespace strata::kernels {
namespace {

constexpr int kTileTokens = 8;    // TT
constexpr int kRows = 128;        // ROWS
constexpr int kChunk = 128;
constexpr int kNS = 3;
constexpr int kNT = 2 * kRows;    // 256
constexpr int kROWB = 36;         // bytes of a 64-value NVFP4 block
constexpr int kCB = 72;           // bytes of a row's chunk (two blocks)
constexpr int kWSZ = 72;          // bytes staged a row a chunk
constexpr int kWP = kWSZ / 8;
constexpr int kAST = 2 * kChunk + 16;
constexpr int kWSLOT = kRows * kWSZ;
constexpr int kASLOT = kTileTokens * kAST;
constexpr int kSLOT = kWSLOT + kASLOT;
constexpr int kSMEM = kNS * kSLOT;

__device__ size_t g_wlim = 0;

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 E2M1 nibbles (4 bytes) as 4 f16 pairs, exactly: the table is the conversion's own mapping.  (The cvt.rn.f16x2
// .e2m1x2 instruction is an arch-specific feature; the table costs nothing measurable here.)
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    static constexpr uint16_t kE2M1[16] = {0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600,
                                           0x8000, 0xb800, 0xbc00, 0xbe00, 0xc000, 0xc200, 0xc400, 0xc600};
    for (int j = 0; j < 4; ++j) {
        const uint32_t b = (w >> (8 * j)) & 0xFFu;
        d[j] = (uint32_t) kE2M1[b & 0xF] | ((uint32_t) kE2M1[b >> 4] << 16);
    }
}
// NVFP4's UE4M3 sub-block scale, whole, in both halves of an f16 pair
__device__ __forceinline__ uint32_t ue4m3_f16x2(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }"
        : "=r"(d)
        : "r"(x));
    return d;
}
__device__ __forceinline__ uint32_t hmul2_u(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// A thread's 8 pairs of one staged weight row for 64-value step h of the chunk: pair j as a register.
__device__ __forceinline__ void decode_row(const uint8_t* row, int h, int c, uint32_t (&p)[8]) {
    const uint8_t* blk = row + h * kROWB;
    const uint32_t s2 = ue4m3_f16x2(blk[c]);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + 8 + 8 * c);
    uint32_t d0[4], d1[4];
    e2m1x8_f16x2(u0, d0);
    e2m1x8_f16x2(u1, d1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p[j] = hmul2_u(d0[j], s2);
        p[4 + j] = hmul2_u(d1[j], s2);
    }
}

__device__ __forceinline__ float swiglu(float limit, float g, float u) {
    if (limit > 0.0f) {
        const float gl = fminf(g, limit);
        const float ul = fmaxf(fminf(u, limit), -limit);
        return __fmul_rn(gl / (1.0f + expf(-gl)), ul);
    }
    return __fmul_rn(g / (1.0f + expf(-g)), u);
}

struct Plan {
    const unsigned long long* ptr;
    const int32_t* start;
    const int32_t* tok;
    const int32_t* dst;
    int n_groups;
};

template <int TT>
__device__ __forceinline__ void find_tile(const Plan& P, int tile, int* s_t) {
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_t[0] = -1;
    __syncwarp();
    const int ng = P.n_groups;
    int before = 0;
    for (int g0 = 0; g0 < ng; g0 += 32) {
        const int gi = g0 + lane;
        const int e0 = gi < ng ? P.start[gi] : 0;
        const int cnt = gi < ng ? P.start[gi + 1] - e0 : 0;
        const int nt = (cnt + TT - 1) / TT;
        int inc = nt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        const int ex = before + inc - nt;
        if (tile >= ex && tile < ex + nt) {
            const int u = tile - ex;
            s_t[0] = gi;
            s_t[1] = e0 + u * TT;
            s_t[2] = min(TT, cnt - u * TT);
        }
        before += __shfl_sync(0xffffffffu, inc, 31);
    }
}

// The work of one item: the staged chunks' products, kept in acc.  GU: smem rows [0, ROWS/2) are gate rows, the
// rest the same up rows; the thread's A rows g and g + 8 are gate and up row i0 + 8 w + g.  Down: smem row r is
// output channel n0 + r; A rows g and g + 8 are channels n0 + 16 w + 2 g and the next.
template <bool GU, int NB>
__device__ __forceinline__ void item_loop(uint8_t* smem, const uint8_t* const* rowp, int n, const int* s_arow,
                                          const uint16_t* __restrict__ X, int xld, float (&acc)[NB][4][4],
                                          uint64_t pol, int KC) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? 8 * w + g : 16 * w + 2 * g;
    const int rb = GU ? kRows / 2 + 8 * w + g : 16 * w + 2 * g + 1;
    constexpr int WS = (kRows * kWP + kNT - 1) / kNT, AS = (kTileTokens * 16 + kNT - 1) / kNT;
    const uint8_t* const wbase =
        reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(rowp[0]) & ~(uintptr_t) 7);
    uint32_t woff[WS], wdst[WS];
#pragma unroll
    for (int k = 0; k < WS; ++k) {
        const int id = tid + kNT * k, r = id / kWP, p = id - r * kWP;
        woff[k] = id < kRows * kWP ? (uint32_t) (rowp[r] - wbase) : 0u;
        wdst[k] = (uint32_t) (r * kWSZ + 8 * p) | (uint32_t) (8 * p) << 16;
    }
    uint32_t aoff[AS];
#pragma unroll
    for (int k = 0; k < AS; ++k) {
        const int id = tid + kNT * k, t = id >> 4, p = id & 15;
        aoff[k] = id < kTileTokens * 16 && t < n ? (uint32_t) (s_arow[t] * xld + 8 * p) : ~0u;
    }
    const auto load_w = [&](int q, int s) {
        uint8_t* ws = smem + s * kSLOT;
#pragma unroll
        for (int k = 0; k < WS; ++k) {
            if (kRows * kWP % kNT == 0 || tid + kNT * k < kRows * kWP) {
                uint32_t off = ((woff[k] + (uint32_t) (q * kCB)) & ~7u) + (wdst[k] >> 16);
#if defined(TILE_WGUARD)
                if (!wbase || off + 8 > (uint32_t) g_wlim) continue;   // stale/evicted blob or overrun: skip the load
#endif
#if defined(TILE_BOUNDS)
                if (blockIdx.x == 0 && q == 0 && k == 0)
                    printf("w0 wbase=%p off=%u wlim=%u\n", (void*) wbase, off, (unsigned) g_wlim);
#endif
#if defined(TILE_CLAMP)
                if (off + 8 > (uint32_t) g_wlim) off = (uint32_t) g_wlim - 8;
#endif
#if defined(TILE_PLAIN)
                {
                    uint2 v = *reinterpret_cast<const uint2*>(wbase + off);
                    *reinterpret_cast<uint2*>(ws + (wdst[k] & 0xffffu)) = v;
                }
#else
                cp_async8(ws + (wdst[k] & 0xffffu), wbase + off);
#endif
            }
        }
    };
    const auto load_a = [&](int q, int s) {
        uint8_t* as = smem + s * kSLOT + kWSLOT;
#pragma unroll
        for (int k = 0; k < AS; ++k) {
            const int id = tid + kNT * k;
            if (aoff[k] != ~0u) cp_async16(as + (id >> 4) * kAST + 16 * (id & 15), X + aoff[k] + q * kChunk);
        }
    };
#pragma unroll
    for (int q = 0; q < kNS - 1; ++q) {
        load_w(q, q);
        load_a(q, q);
        cp_commit();
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < KC; ++q) {
        cp_wait<kNS - 2>();
        __syncthreads();
        if (q + kNS - 1 < KC) {
            load_w(q + kNS - 1, (q + kNS - 1) % kNS);
            load_a(q + kNS - 1, (q + kNS - 1) % kNS);
        }
        cp_commit();
        const uint8_t* W = smem + (q % kNS) * kSLOT;
        const uint8_t* A = W + kWSLOT;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t pa[8], pb[8];
            decode_row(W + ra * kWSZ, h, c, pa);
            decode_row(W + rb * kWSZ, h, c, pb);
            uint32_t b[NB][4];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const uint16_t* ar = reinterpret_cast<const uint16_t*>(A + (nb * 8 + g) * kAST);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    // k16 block m of the 64-value step h: values 64 h + 16 m ..; b0 at +2c, b1 at +2c+8 (f16 units)
                    const int o0 = 64 * h + 16 * m;
                    b[nb][2 * m] = *reinterpret_cast<const uint32_t*>(ar + o0 + 2 * c);
                    b[nb][2 * m + 1] = *reinterpret_cast<const uint32_t*>(ar + o0 + 8 + 2 * c);
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) mma16816(acc[nb][m], a, b[nb][2 * m], b[nb][2 * m + 1]);
            }
        }
    }
    cp_wait<0>();
}

__device__ __forceinline__ float chains(const float (&a)[4][4], int i) {
    return __fadd_rn(__fadd_rn(a[0][i], a[1][i]), __fadd_rn(a[2][i], a[3][i]));
}

template <bool GU>
__device__ __forceinline__ void tile_item(const Plan& P, const ExpertTileLayout& L, const uint16_t* __restrict__ X,
                                          uint16_t* __restrict__ H, float* __restrict__ out, float limit, int xld,
                                          uint8_t* smem, int tile, int rblk, int KC, int rr) {
    __shared__ int s_t[3];
    __shared__ int s_arow[kTileTokens];
    __shared__ const uint8_t* s_rowp[kRows];
    if (threadIdx.x < 32) find_tile<kTileTokens>(P, tile, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2], i0 = rblk * kRows / (GU ? 2 : 1);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    for (int r = threadIdx.x; r < kRows; r += kNT) {
        if constexpr (GU) {
            const bool up = r >= kRows / 2;
            s_rowp[r] = blob + (up ? L.up_off : 0) + (size_t) (i0 + (up ? r - kRows / 2 : r)) * (L.n_embd / 64) * kROWB;
        } else {
            s_rowp[r] = blob + L.down_off + (size_t) (rblk * kRows + r) * (L.n_ff / 64) * kROWB;
        }
    }
    if (threadIdx.x < kTileTokens) {
#if defined(TILE_BOUNDS)
        if (e0 >= rr + 512 && threadIdx.x == 0)
            printf("tokOOB gi=%d e0=%d start_gi=%d rr=%d n_groups=%d\n", gi, e0, P.start[gi], rr, P.n_groups);
#endif
        // Bound the tok read: a stale e0 (start[] not yet written this launch) must not fault.
        const bool tok_ok = (int) threadIdx.x < n && e0 + threadIdx.x < rr + 512;
        s_arow[threadIdx.x] = tok_ok ? (GU ? P.tok[e0 + threadIdx.x] : e0 + threadIdx.x) : 0;
    }
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const float* tail = reinterpret_cast<const float*>(blob + L.bytes - 16);
    float acc[1][4][4];
    item_loop<GU, 1>(smem, s_rowp, n, s_arow, X, xld, acc, pol, KC);
    const int t = 2 * c;
    if (t < n) {
        if constexpr (GU) {
            const int i = i0 + 8 * w + g;
#if defined(TILE_BOUNDS)
            if (e0 + t >= rr + 512) printf("gu H OOB e0=%d t=%d n=%d rr=%d\n", e0, t, n, rr);
#endif
            const float hv =
                swiglu(limit, __fmul_rn(chains(acc[0], 0), tail[0]), __fmul_rn(chains(acc[0], 2), tail[1]));
            H[(size_t) (e0 + t) * L.n_ff + i] = __half_as_ushort(__float2half_rn(hv));
        } else {
            const int ch = rblk * kRows + 16 * w + 2 * g;
#if defined(TILE_BOUNDS)
            if (e0 + t >= rr + 512 || P.dst[e0 + t] >= rr + 512)
                printf("down OOB e0=%d t=%d n=%d dst=%d rr=%d\n", e0, t, n, P.dst[e0 + t], rr);
#endif
            const float2 v = make_float2(__fmul_rn(chains(acc[0], 0), tail[2]), __fmul_rn(chains(acc[0], 2), tail[2]));
            *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + ch) = v;
        }
    }
    const int t1 = 2 * c + 1;
    if (t1 < n) {
        if constexpr (GU) {
            const int i = i0 + 8 * w + g;
            const float hv =
                swiglu(limit, __fmul_rn(chains(acc[0], 1), tail[0]), __fmul_rn(chains(acc[0], 3), tail[1]));
            H[(size_t) (e0 + t1) * L.n_ff + i] = __half_as_ushort(__float2half_rn(hv));
        } else {
            const int ch = rblk * kRows + 16 * w + 2 * g;
            const float2 v = make_float2(__fmul_rn(chains(acc[0], 1), tail[2]), __fmul_rn(chains(acc[0], 3), tail[2]));
            *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t1] * L.n_embd + ch) = v;
        }
    }
}

__global__ void __launch_bounds__(kNT, 2) gu_kernel(Plan P, ExpertTileLayout L, const uint16_t* __restrict__ X,
                                                    uint16_t* __restrict__ H, float limit, int KC, int rr) {
    extern __shared__ __align__(128) uint8_t smem[];
    g_wlim = (size_t) L.bytes;
    const int nblk = (int) (2 * L.n_ff) / kRows;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    tile_item<true>(P, L, X, H, nullptr, limit, (int) L.n_embd, smem, tile, rblk, KC, rr);
}

__global__ void __launch_bounds__(kNT, 2) down_kernel(Plan P, ExpertTileLayout L, const uint16_t* __restrict__ H,
                                                      float* __restrict__ out, int KC, int rr) {
    extern __shared__ __align__(128) uint8_t smem[];
    g_wlim = (size_t) L.bytes;
    const int nblk = (int) L.n_embd / kRows;
    const int tile = (int) blockIdx.x / nblk, rblk = (int) blockIdx.x - tile * nblk;
    tile_item<false>(P, L, H, nullptr, out, 0.0f, (int) L.n_ff, smem, tile, rblk, KC, rr);
}

}  // namespace

// The call's plan: start[g] the first row of expert g (a histogram of the rows' ids, then a scan), tok[e] the
// entry's token row, dst[e] its output row, ptr[g] the expert's blob.  One block.
__global__ void tile_plan_kernel(const int32_t* ids, int rr, int n_expert, int n_used, const void* const* table,
                                 const void* zero_slot, const void* abase, const void* aend, int32_t* start,
                                 int32_t* tok, int32_t* dst, unsigned long long* ptr,
                                 unsigned long long* dbg, const float* rl) {
#if defined(TILE_PLANEMPTY)
    (void) ids; (void) rr; (void) n_expert; (void) n_used; (void) table; (void) zero_slot; (void) abase; (void) aend;
    (void) start; (void) tok; (void) dst; (void) ptr; (void) dbg; (void) rl;
    return;
#endif
    for (int g = threadIdx.x; g <= n_expert; g += blockDim.x) start[g] = 0;
    __syncthreads();
    // Zero-input guard: a placeholder/verify window whose router logits are all zero routes to garbage ids; emit no
    // rows for it so gu/down stay a no-op instead of faulting on the bogus ptr.
    const bool zero_win = rl && rl[0] == 0.0f && rl[1] == 0.0f && rl[2] == 0.0f && rl[3] == 0.0f;
    for (int e = threadIdx.x; e < rr; e += blockDim.x)
        if (!zero_win && ids[e] >= 0 && ids[e] < n_expert && table[ids[e]] != zero_slot && table[ids[e]] &&
            table[ids[e]] >= abase && table[ids[e]] < aend)   // skip non-resident AND out-of-arena (unmapped) blobs
            atomicAdd(&start[ids[e] + 1], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < rr + 512; e += blockDim.x) {   // pad the tile tail so gu/down never read uninitialized tok/dst
        tok[e] = e / n_used;
        dst[e] = e;
        if (dbg && e < rr) dbg[e] = (unsigned long long) table[ids[e] >= 0 && ids[e] < n_expert ? ids[e] : 0];
        if (dbg && rl && e < 4) dbg[64 + e] = (unsigned long long) __float_as_uint(rl[e]);   // replay-time rl_ view
    }
    for (int g = threadIdx.x; g < n_expert; g += blockDim.x)
#if defined(TILE_NOTABLE)
        ptr[g] = 0;
#else
        ptr[g] = (unsigned long long) table[g];
#endif
    __syncthreads();
    int run = 0;
    for (int g = 0; g <= n_expert; ++g) {
        const int v = start[g];
        start[g] = run;
        run += v;
    }
}

__global__ void to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half_as_ushort(__float2half_rn(in[i]));
}

void native_expert_tile_plan(const int32_t* ids, int rr, int n_expert, int n_used, const void* const* table,
                             const void* zero_slot, const void* abase, const void* aend, int32_t* start, int32_t* tok,
                             int32_t* dst, unsigned long long* ptr, unsigned long long* dbg, const float* rl,
                             void* stream) {
    tile_plan_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, rr, n_expert, n_used, table, zero_slot, abase, aend,
                                                            start, tok, dst, ptr, dbg, rl);
}

void native_f32_to_f16(const float* in, uint16_t* out, int n, void* stream) {
    to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(in, out, n);
}

void native_expert_tile_gu(const unsigned long long* ptr, const int32_t* start, int n_groups, const int32_t* tok,
                           const uint16_t* x, uint16_t* h, const ExpertTileLayout& L, float limit, int tiles, int rr,
                           void* stream) {
    Plan P{ptr, start, tok, nullptr, n_groups};
    const int KC = (int) (L.n_embd / kChunk);
    gu_kernel<<<(unsigned) (tiles * (2 * (int) L.n_ff / kRows)), kNT, kSMEM, (cudaStream_t) stream>>>(P, L, x, h,
                                                                                                      limit, KC, rr);
}

void native_expert_tile_down(const unsigned long long* ptr, const int32_t* start, int n_groups, const int32_t* dst,
                             const uint16_t* h, float* out, const ExpertTileLayout& L, int tiles, int rr,
                             void* stream) {
    Plan P{ptr, start, nullptr, dst, n_groups};
    const int KC = (int) (L.n_ff / kChunk);
    down_kernel<<<(unsigned) (tiles * ((int) L.n_embd / kRows)), kNT, kSMEM, (cudaStream_t) stream>>>(P, L, h, out,
                                                                                                      KC, rr);
}

}  // namespace strata::kernels
