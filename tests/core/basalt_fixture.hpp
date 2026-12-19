// tests/core/basalt_fixture.hpp - synthetic .basalt packs for the reader's tests (no model, no GPU).
//
// A pack is a 64 KiB header (magic, version, the section table, and for version 3 in parts a table of
// the other parts), then its sections, each at a multiple of 2 MiB.  This writes the small packs the
// reader's tests need: meta (gguf_kv and a tensor table), gguf (tensors at 4 KiB-aligned offsets), and
// optionally experts and experts.layout v5 - in one file, or with the experts in a later part of a
// version 3 pack.  `mutate` may corrupt a part's bytes before they are written.
#pragma once

#include "strata/artifact/basalt_reader.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt_fixture {

namespace fs = std::filesystem;

struct Tensor {
    std::string name;
    std::vector<uint64_t> shape;   ///< GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint8_t seed = 1;              ///< payload byte i is (seed * 131 + i * 7 + i / 4093) & 0xff
};

inline uint8_t pattern(uint8_t seed, uint64_t i) { return (uint8_t) ((seed * 131u + i * 7u + i / 4093u) & 0xffu); }

/// The fixture's expert geometry: 256x256 matrices, so a K-quant row is a whole number of blocks.
inline uint64_t matrix_bytes(uint32_t type) {
    int be = 0, bb = 0;
    if (!strata::block_geometry(type, be, bb)) throw std::runtime_error("fixture: expert type has no geometry");
    return (256ull * 256ull / (uint64_t) be) * (uint64_t) bb;
}

struct Spec {
    uint32_t version = 2;
    std::string gguf_kv = R"({"general.architecture":"qwen4exp","general.name":"Fixture",)"
                          R"("qwen4exp.block_count":2,"qwen4exp.attention.layer_norm_rms_epsilon":1e-06,)"
                          R"("qwen4exp.attention.recurrent_layers":[true,true,false],)"
                          R"("qwen4exp.ple.layers":[1],"tokenizer.ggml.pre":"qwen4","split.count":2})";
    std::vector<Tensor> tensors;
    std::string meta_extra;        ///< extra top-level meta members, e.g. a version 1's records
    bool with_experts = false;
    int experts_part = 0;          ///< >= 1: a version 3 pack in experts_part + 1 parts
    uint32_t gu_type = 12;         ///< Q4_K gate and up
    uint32_t d_type = 13;          ///< Q5_K down
    uint32_t up_type = 0;          ///< v7: the up rows' type when it differs from the gate's
    uint32_t n_expert = 2;
    int n_expert_layers = 2;
    int layout_version = 5;
    int corrupt_tensor_offset = -1;   ///< a tensor's listed offset is pushed past the gguf section
    uint64_t cut = 0;                 ///< bytes dropped from the end of `cut_part` (a truncated file)
    uint32_t cut_part = 0;
};

struct Written {
    std::vector<std::string> paths;   ///< part 1 first
    std::vector<uint64_t> sizes;
};

inline std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

/// Writes `dir/stem.basalt`, or `dir/stem-01.basalt`, `dir/stem-02.basalt`, ... when the spec splits.
template <class F>
Written write(const fs::path& dir, const std::string& stem, const Spec& spec, F mutate) {
    // The sections: meta, gguf, and optionally the experts and their layout (and a version 1's profile).
    std::vector<uint8_t> gguf;
    std::string tensor_json;
    uint64_t at = 0;
    for (size_t i = 0; i < spec.tensors.size(); ++i) {
        const Tensor& t = spec.tensors[i];
        strata::TensorInfo info;
        info.shape = t.shape;
        info.type = t.type;
        const uint64_t n = strata::tensor_payload_bytes(info);
        if (n == 0) throw std::runtime_error("fixture: " + t.name + " has no whole-block byte count");
        at = (at + 4095) / 4096 * 4096;
        gguf.resize((size_t) (at + n), 0);
        for (uint64_t j = 0; j < n; ++j) gguf[(size_t) (at + j)] = pattern(t.seed, j);
        uint64_t listed = at;   // the offset the meta will name; the corrupt spec pushes it past the section
        if (i == (size_t) spec.corrupt_tensor_offset) listed += 100ull << 20;
        tensor_json += (tensor_json.empty() ? "" : ",") + quote(t.name) + ":{\"type_id\":" +
                       std::to_string(t.type) + ",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d)
            tensor_json += (d ? "," : "") + std::to_string(t.shape[d]);
        tensor_json += "],\"bytes\":" + std::to_string(n) + ",\"offset\":" + std::to_string(listed) + "}";
        at += n;   // the next tensor starts here, aligned at the top of the loop
    }
    std::vector<uint8_t> meta;
    {
        const std::string text =
            R"({"version":)" + std::to_string(spec.version) + R"(,"name":"fixture","gguf_kv":)" + spec.gguf_kv +
            R"(,"tensors":{)" + tensor_json + "}" + spec.meta_extra + "}";
        meta.assign(text.begin(), text.end());
    }

    // The experts and their layout: n_expert_layers layers of n_expert [gate | up | down] blobs.
    std::vector<uint8_t> experts;
    std::string layout;
    if (spec.with_experts) {
        const uint64_t gu = matrix_bytes(spec.gu_type), d = matrix_bytes(spec.d_type);
        const uint64_t blob = 2 * gu + d;
        const uint64_t total = blob * spec.n_expert * (uint64_t) spec.n_expert_layers;
        const uint32_t up = spec.up_type ? spec.up_type : spec.gu_type;
        layout = "# experts v" + std::to_string(spec.layout_version) + ": layer gu_type d_type offset blob_bytes" +
                 (spec.layout_version >= 7 ? " up_type" : "") +
                 " (n_expert " + std::to_string(spec.n_expert) + ", total " + std::to_string(total) + ")\n";
        experts.resize((size_t) total, 0);
        uint64_t off = 0;
        for (int il = 0; il < spec.n_expert_layers; ++il) {
            layout += std::to_string(il) + " " + std::to_string(spec.gu_type) + " " + std::to_string(spec.d_type) +
                      " " + std::to_string(off) + " " + std::to_string(blob);
            if (spec.layout_version >= 7) layout += " " + std::to_string(up);
            layout += "\n";
            if (spec.layout_version == 8)
                for (uint32_t e = 0; e < spec.n_expert; ++e)
                    layout += "e " + std::to_string(il) + " " + std::to_string(e) + " " +
                              std::to_string(spec.gu_type) + " " + std::to_string(spec.d_type) + " " +
                              std::to_string(up) + " " + std::to_string(blob) + "\n";
            for (uint32_t e = 0; e < spec.n_expert; ++e) {
                const uint64_t base = off + (uint64_t) e * blob;
                for (uint64_t j = 0; j < blob; ++j) experts[(size_t) (base + j)] = pattern((uint8_t) (il * 10 + e), j);
            }
            off += blob * spec.n_expert;
        }
    }

    struct Sec {
        std::string name;
        std::vector<uint8_t> data;
        uint32_t part = 0;
    };
    std::vector<Sec> secs;
    secs.push_back({"meta", std::move(meta), 0});
    secs.push_back({"gguf", std::move(gguf), 0});
    if (spec.version == 1) secs.push_back({"profile", {'p', 'r', 'o', 'f', 'i', 'l', 'e', '\n'}, 0});
    if (spec.with_experts) {
        secs.push_back({"experts", std::move(experts), (uint32_t) spec.experts_part});
        secs.push_back({"experts.layout", std::vector<uint8_t>(layout.begin(), layout.end()), 0});
    }

    // Each part: its sections at 2 MiB-aligned offsets; part 1 also carries the whole table and, for a
    // pack in parts, the table of the other parts.
    const uint32_t n_parts = spec.with_experts && spec.experts_part >= 1 ? (uint32_t) spec.experts_part + 1 : 1;
    const bool split = n_parts > 1;
    if (split && spec.version != 3) throw std::runtime_error("fixture: a pack in parts is version 3");
    std::vector<std::vector<uint8_t>> files(n_parts);
    std::vector<uint64_t> sizes(n_parts, 0);
    std::vector<std::vector<std::pair<const Sec*, uint64_t>>> placed(n_parts);   // section, offset
    for (uint32_t p = 0; p < n_parts; ++p) {
        uint64_t cursor = strata::kBasaltSectionAlign;
        for (const Sec& s : secs) {
            if (s.part != p) continue;
            cursor = (cursor + strata::kBasaltSectionAlign - 1) / strata::kBasaltSectionAlign * strata::kBasaltSectionAlign;
            placed[p].push_back({&s, cursor});
            cursor += s.data.size();
        }
        sizes[p] = cursor;
    }
    const uint8_t pack_id_zero[32] = {0};
    uint8_t pack_id[32];
    if (split) std::memset(pack_id, 0xA5, 32);
    else std::memcpy(pack_id, pack_id_zero, 32);

    auto put = [](std::vector<uint8_t>& b, uint64_t off, const void* p, size_t n) {
        b.resize(std::max(b.size(), (size_t) (off + n)), 0);
        std::memcpy(b.data() + off, p, n);
    };
    auto put32 = [&](std::vector<uint8_t>& b, uint64_t off, uint32_t v) { put(b, off, &v, 4); };
    auto put64 = [&](std::vector<uint8_t>& b, uint64_t off, uint64_t v) { put(b, off, &v, 8); };

    // Where each section sits inside the part that holds it
    std::map<const Sec*, uint64_t> off_in_part;
    for (uint32_t p = 0; p < n_parts; ++p)
        for (const auto& pr : placed[p]) off_in_part[pr.first] = pr.second;

    for (uint32_t p = 0; p < n_parts; ++p) {
        std::vector<uint8_t>& f = files[p];
        f.resize(strata::kBasaltHeaderBytes, 0);
        put(f, 0, strata::kBasaltMagic, 8);
        put32(f, 8, spec.version);
        // Part 1's table carries every section, each naming the part that holds it; a later part's
        // table carries only its own sections.
        const uint32_t n_here = p == 0 ? (uint32_t) secs.size() : (uint32_t) placed[p].size();
        put32(f, 12, n_here);
        put64(f, 16, sizes[p]);
        f[24] = (uint8_t) p;
        f[25] = split && p == 0 ? (uint8_t) (n_parts - 1) : 0;
        put(f, 32, pack_id, 32);
        for (uint32_t i = 0; i < n_here; ++i) {
            const Sec& s = p == 0 ? secs[i] : *placed[p][i].first;
            const uint64_t e = 64 + (uint64_t) i * strata::kBasaltEntryBytes;
            put(f, e, s.name.data(), s.name.size());
            put64(f, e + 64, off_in_part.at(&s));
            put64(f, e + 72, s.data.size());
            f[e + 112] = (uint8_t) s.part;
        }
        if (split && p == 0) {
            for (uint32_t k = 1; k < n_parts; ++k) {
                const uint64_t e = 64 + (uint64_t) secs.size() * strata::kBasaltEntryBytes +
                                   (uint64_t) (k - 1) * strata::kBasaltPartEntryBytes;
                put64(f, e, sizes[k]);
                put(f, e + 8, pack_id, 32);
            }
        }
        for (const auto& [s, off] : placed[p]) {
            f.resize((size_t) (off + s->data.size()), 0);
            std::memcpy(f.data() + off, s->data.data(), s->data.size());
        }
    }

    Written w;
    for (uint32_t p = 0; p < n_parts; ++p) {
        std::vector<uint8_t> f = files[p];
        if (spec.cut && spec.cut_part == p) f.resize(f.size() - (size_t) spec.cut);
        mutate(p, f);
        std::string name = stem + (split ? "-" : "");
        if (split) {
            char tail[16];
            std::snprintf(tail, sizeof tail, "%02d.basalt", p + 1);
            name += tail;
        } else {
            name += ".basalt";
        }
        const fs::path path = dir / name;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write((const char*) f.data(), (std::streamsize) f.size());
        if (!out) throw std::runtime_error("fixture: cannot write " + path.string());
        w.paths.push_back(path.string());
        w.sizes.push_back(f.size());
    }
    return w;
}

inline Written write(const fs::path& dir, const std::string& stem, const Spec& spec) {
    return write(dir, stem, spec, [](uint32_t, std::vector<uint8_t>&) {});
}

}  // namespace basalt_fixture