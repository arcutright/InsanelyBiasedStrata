// include/strata/kernels/expert_tile.hpp - the verify-window's routed experts on tensor cores (NVFP4 weights).
//
// A work item is ROWS weight rows x one tile of up to TT entries of one expert over the whole K; each weight is
// decoded once a tile, straight from the staged codes into the MMA's A fragments in registers, and the activations
// stream in chunks of 128 values through shared-memory stages.  Adapted from basalt's expert_tile.cuh (xt), NVFP4
// only, with the activations in natural row order instead of basalt's pair layout.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// The expert blob's layout (native_expert_layout): up_off, down_off, bytes, n_ff, n_embd.
struct ExpertTileLayout {
    int64_t n_embd = 0, n_ff = 0;
    size_t up_off = 0, down_off = 0, bytes = 0;
};

/// gate/up with the SwiGLU: one tile of up to 8 entries of one expert per work item, 128 weight rows (64 gate +
/// 64 up).  ptr[g] the blob, start[g]..start[g + 1] its entries in row order, tok[e] the entry's row of X
/// ([rows][n_embd] f16); H ([entries][n_ff] f16) gets silu(g s_gate) (u s_up), the limit > 0 clamping both.
/// tiles is the grid's x count (max_tiles); smem is C::SMEM per block.
void native_expert_tile_gu(const unsigned long long* ptr, const int32_t* start, int n_groups, const int32_t* tok,
                           const uint16_t* x, uint16_t* h, const ExpertTileLayout& L, float limit, int tiles, int rr,
                           void* stream);

/// down: one tile of up to 8 entries, 128 output rows.  H ([entries][n_ff] f16) is gate/up's; out ([rows][n_embd]
/// fp32) row dst[e] gets the product times s_down.
void native_expert_tile_down(const unsigned long long* ptr, const int32_t* start, int n_groups, const int32_t* dst,
                             const uint16_t* h, float* out, const ExpertTileLayout& L, int tiles, int rr,
                             void* stream);

/// Tiles a call of `pairs` entries over at most `groups` groups can have.
constexpr int expert_tile_max_tiles(int pairs, int groups) { return (pairs + 7) / 8 + (pairs < groups ? pairs : groups); }

/// The call's plan (one block): start[g] the first row of expert g, tok[e]/dst[e] per entry, ptr[g] the blob.
void native_expert_tile_plan(const int32_t* ids, int rr, int n_expert, int n_used, const void* const* table,
                             const void* zero_slot, const void* abase, const void* aend, int32_t* start, int32_t* tok,
                             int32_t* dst, unsigned long long* ptr, unsigned long long* dbg, const float* rl,
                             void* stream);
/// n floats to n f16.
void native_f32_to_f16(const float* in, uint16_t* out, int n, void* stream);

}  // namespace strata::kernels