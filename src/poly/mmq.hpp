// src/poly/mmq.hpp - llama.cpp's quantized matrix products (ggml-cuda mmq.cuh, MIT) for the prompt path: the rows
// of many tokens against matrices that stay in their GGUF type.  Built for the types the model's GGUFs keep
// their matrices in: the K-quants, the I-quants and the older Q4, Q5 and Q8.
//
// Every call enqueues on the given CUDA stream.  Pointers are device pointers.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

class Mmq {
public:
    Mmq();
    ~Mmq();
    Mmq(const Mmq&) = delete;
    Mmq& operator=(const Mmq&) = delete;

    /// This build multiplies ggml_type, and the card has a tile for a matrix of [w_rows, w_cols] of it.
    static bool fits(int ggml_type, int64_t w_rows, int64_t w_cols);
    /// Bytes of `rows` rows of `cols` values as quantize() writes them.
    static size_t q8_bytes(int64_t rows, int64_t cols);
    /// Bytes of `rows` rows of `cols` values as quantize() writes them in FP4 (w4a4()): the FP4 blocks carry a
    /// UE4M3 scale per 16 values, so they are wider than Q8_1's per value.
    static size_t fp4_bytes(int64_t rows, int64_t cols);
    /// The card runs the FP4 x FP4 tensor-core product (sm_12x in a 12x build): quantize() then writes FP4
    /// activations and mul() multiplies them on the FP4 MMA.  False elsewhere, and on HIP.
    static bool w4a4();
    /// w4a4() for a product of `rows` rows: the FP4 MMA pays off on a batch of rows; a single decode row is
    /// faster on the Q8_1 path, so below a few rows the Q8_1 path is used (as basalt decodes NVFP4).
    static bool w4a4(int64_t rows);

    /// The rows of a product with a matrix of ggml_type: row i of xq is row ids[i] of x, or row i when ids is null.
    /// x has ld floats a row, 16-byte aligned.  The rows are interleaved in xq, so a product takes the xq of one
    /// call whole.  With w4a4() and ggml_type NVFP4, yscale (rows floats, device) takes each row's activation
    /// scale, which mul() applies to its dst rows.
    static void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld,
                         int64_t rows, void* stream, float* yscale = nullptr);

    /// One launch over n matrices of [w_rows, w_cols], `stride` bytes apart from w: matrix e times the rows
    /// [bounds[e], bounds[e + 1]) of xq, which quantize() wrote with total_rows rows.  Row i's product goes to row
    /// ids[i] of dst, ld_dst floats a row.  bounds (n + 1 values) and ids are on the device.  max_rows is the most
    /// rows one of the matrices has.  With one matrix, bounds and ids may both be null: it takes every row, and
    /// row i goes to row i.  Throws std::runtime_error.  With w4a4() and ggml_type NVFP4, y_scale (total_rows
    /// floats, device, or null) scales each dst row, the activation scales quantize() wrote.
    void mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
             const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
             int64_t ld_dst, void* stream, const float* y_scale = nullptr);

    /// Up to this many matrices in one mul_tab() launch.
    static constexpr int kTab = 16;
    /// This build has the pointer-table kernels (STRATA_POLY_MMQ_TAB) for ggml_type.
    static bool tab(int ggml_type);
    /// mul() over n matrices that lie where w[0..n) say instead of `stride` apart (n <= kTab).  false, and nothing
    /// launched, when this build has no pointer-table kernel for the type or w_rows is not a multiple of 128.
    bool mul_tab(const void* const* w, int ggml_type, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                 const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                 int64_t ld_dst, void* stream);

private:
    void* ctx_ = nullptr;   ///< llama.cpp's launch context: a small scratch pool
};

}  // namespace strata::poly
