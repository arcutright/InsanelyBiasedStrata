// tests/core/basalt_reader_test.cpp - the .basalt pack reader (strata::BasaltFile) on synthetic packs:
// no model, no GPU.
//
//   1. a version 2 pack, one file: sections, tensors (types, shapes, offsets, bytes), the metadata's
//      value types as the engine reads them, and the routed experts' blobs;
//   2. a version 1 pack: the extra sections and meta records it carries are ignored;
//   3. a version 3 pack in one file, and the same in parts: the experts in part 2, found by turning
//      the trailing -01 into -02, read across the parts;
//   4. the ways a pack goes wrong: another version, a bad magic, a truncated file, a part given that
//      is not part 1, a missing part, a part of another pack, a part whose table disagrees with part
//      1's, a tensor past its section, an experts layout this reader does not handle.
#include "basalt_fixture.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-basalt-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string error_of(const std::string& path) {
    try {
        strata::BasaltFile f(path);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

const uint32_t F32 = 0, Q8_0 = 8, Q6_K = 14, Q4_K = 12, Q5_K = 13;

std::vector<basalt_fixture::Tensor> tensors() {
    return {{"token_embd.weight", {32, 64}, F32, 1},
            {"blk.0.attn_q.weight", {32, 32}, Q8_0, 2},
            {"output.weight", {256, 64}, Q6_K, 3}};
}

basalt_fixture::Spec base_spec() {
    basalt_fixture::Spec s;
    s.tensors = tensors();
    s.with_experts = true;
    return s;
}
}  // namespace

// `basalt_reader_test --real PACK`: the same view of a real pack (headers and the meta only).
int real_model(const std::string& path) {
    try {
        const strata::BasaltFile f(path);
        std::printf("  version %u, %llu bytes over %zu part(s), %zu sections, %zu tensors\n", f.version(),
                    (unsigned long long) f.file_size(), f.paths().size(), f.sections().size(), f.tensors().size());
        int bad = 0;
        for (const strata::TensorInfo& t : f.tensors())
            if (!f.in_bounds(t)) {
                std::printf("  %s OUT OF BOUNDS\n", t.name.c_str());
                ++bad;
            }
        const strata::MetaValue* arch = f.get("general.architecture");
        std::printf("  architecture: %s\n", arch ? arch->s.c_str() : "(none)");
        int layers = 0;
        for (int il = 0; il < 512; ++il)
            if (f.expert_layer(il)) ++layers;
        std::printf("  %d expert layers; %zu of %zu tensors in bounds\n", layers, f.tensors().size() - bad,
                    f.tensors().size());
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}

// Every block below; a throw (a fixture bug, a reader that should not throw) is caught in main and
// reported, so the test fails with a line rather than a crash.
int run_tests() {
    std::printf("basalt_reader_test\n");

    // 1. a version 2 pack, one file
    {
        TempDir d;
        const auto w = basalt_fixture::write(d.path, "Model-Q2", base_spec());
        try {
            const strata::BasaltFile f(w.paths[0]);
            check(f.version() == 2 && f.paths().size() == 1 && f.file_size() == w.sizes[0],
                  "v2 one file: version, paths, size");
            check(f.section("meta") && f.section("gguf") && f.section("experts") && f.section("experts.layout") &&
                      !f.section("profile"),
                  "v2 one file: the sections it has");
            const strata::TensorInfo* te = f.find("token_embd.weight");
            const strata::TensorInfo* q = f.find("blk.0.attn_q.weight");
            const strata::TensorInfo* out = f.find("output.weight");
            check(te && q && out && f.find("no.such.tensor") == nullptr, "the tensors are found by name");
            bool shapes = te->type == F32 && te->shape == std::vector<uint64_t>({32, 64}) && q->type == Q8_0 &&
                          out->type == Q6_K;
            check(shapes, "types and shapes come through");
            bool bytes = true;
            for (const auto* t : {te, q, out}) {
                const uint8_t* p = f.tensor_data(*t);
                const uint64_t n = strata::tensor_payload_bytes(*t);
                for (uint64_t j = 0; j < n; j += 997)
                    if (p[j] != basalt_fixture::pattern(t->name == "token_embd.weight" ? 1 : t->name == "blk.0.attn_q.weight" ? 2 : 3, j))
                        bytes = false;
            }
            check(bytes && f.in_bounds(*te) && f.in_bounds(*q) && f.in_bounds(*out),
                  "tensor bytes are the pack's, and in bounds");

            const strata::MetaValue* arch = f.get("general.architecture");
            const strata::MetaValue* bc = f.get("qwen4exp.block_count");
            const strata::MetaValue* eps = f.get("qwen4exp.attention.layer_norm_rms_epsilon");
            const strata::MetaValue* recr = f.get("qwen4exp.attention.recurrent_layers");
            const strata::MetaValue* split = f.get("split.count");
            check(arch && arch->type == strata::MetaType::STRING && arch->s == "qwen4exp", "a string metadata value");
            check(bc && bc->type == strata::MetaType::U64 && bc->u == 2 && bc->f == 2.0,
                  "an integer metadata value carries both its integer and its float");
            check(eps && eps->type == strata::MetaType::F64 && std::fabs(eps->f - 1e-06) < 1e-12,
                  "a float metadata value");
            check(recr && recr->type == strata::MetaType::ARRAY && recr->count == 3 && recr->items.size() == 3 &&
                          recr->items[0].type == strata::MetaType::BOOL && recr->items[0].u == 1 &&
                          recr->items[2].u == 0,
                  "a boolean array keeps its count and its values");
            check(split && split->u == 2, "the source GGUF's split keys are metadata, not a call for more files");

            const strata::BasaltSection* exp = f.section("experts");
            const strata::BasaltExpertLayer* l0 = f.expert_layer(0);
            const strata::BasaltExpertLayer* l1 = f.expert_layer(1);
            const uint64_t blob = 2 * basalt_fixture::matrix_bytes(Q4_K) + basalt_fixture::matrix_bytes(Q5_K);
            check(l0 && l1 && !f.expert_layer(2) && l0->gu_type == Q4_K && l0->d_type == Q5_K &&
                      l0->n_expert == 2 && l0->blob_bytes == blob && l0->offset == exp->offset &&
                      l1->offset == exp->offset + 2 * blob,
                  "the expert layers: types, counts, blob size, offsets");
            const uint8_t* b0 = f.tensor_at(l0->part, l0->offset, blob, "layer 0");
            const uint8_t* b1 = f.tensor_at(l1->part, l1->offset, blob, "layer 1");
            check(b0[0] == basalt_fixture::pattern(0, 0) && b1[0] == basalt_fixture::pattern(10, 0) &&
                      b0[blob - 1] == basalt_fixture::pattern(0, blob - 1),
                  "the expert blobs are the pack's");
            std::string experts;
            check(f.read_section("experts", experts) && experts.size() == 2 * 2 * blob,
                  "the experts section reads whole");
        } catch (const std::exception& e) {
            check(false, std::string("v2 one file opens: ") + e.what());
        }
    }

    // 2. a version 1 pack: its extra section and meta records are the converter's, and are ignored
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 1;
        s.meta_extra = R"(,"sampling":{"temperature":0.7},"profile":{"layers":2},"hc8":{"rows":4},"converter":{"git":"abc123"})";
        const auto w = basalt_fixture::write(d.path, "Old", s);
        try {
            const strata::BasaltFile f(w.paths[0]);
            check(f.version() == 1 && f.section("profile") && f.find("output.weight"),
                  "v1 opens; its profile section and meta records are ignored");
        } catch (const std::exception& e) {
            check(false, std::string("v1 opens: ") + e.what());
        }
    }

    // 3. a version 3 pack in one file, and the same in two parts
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        const auto w = basalt_fixture::write(d.path, "One", s);
        try {
            const strata::BasaltFile f(w.paths[0]);
            check(f.version() == 3 && f.paths().size() == 1 && f.find("output.weight"),
                  "v3 one file opens");
        } catch (const std::exception& e) {
            check(false, std::string("v3 one file opens: ") + e.what());
        }
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        s.experts_part = 1;   // the experts live in part 2
        const auto w = basalt_fixture::write(d.path, "Split", s);
        check(w.paths.size() == 2 && fs::path(w.paths[1]).filename().string() == "Split-02.basalt",
              "a pack in parts is named -01, -02");
        try {
            const strata::BasaltFile f(w.paths[0]);
            check(f.version() == 3 && f.paths() == w.paths && f.file_size() == w.sizes[0] + w.sizes[1],
                  "the parts are found by the trailing -01, and their bytes together are the pack's");
            check(f.find("output.weight") && f.in_bounds(*f.find("output.weight")),
                  "a tensor in part 1 reads across");
            const strata::BasaltExpertLayer* l0 = f.expert_layer(0);
            const strata::BasaltSection* exp = f.section("experts");
            const uint64_t blob = 2 * basalt_fixture::matrix_bytes(Q4_K) + basalt_fixture::matrix_bytes(Q5_K);
            check(l0 && l0->part == 1 && exp->part == 1, "the experts section names part 2");
            const uint8_t* b0 = f.tensor_at(l0->part, l0->offset, blob, "layer 0");
            check(b0[0] == basalt_fixture::pattern(0, 0), "the expert blob reads from part 2");
            std::string experts;
            check(f.read_section("experts", experts) && experts.size() == 2 * 2 * blob,
                  "the experts section reads from its part");
        } catch (const std::exception& e) {
            check(false, std::string("a pack in parts opens: ") + e.what());
        }
    }

    // 4. the ways a pack goes wrong
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 4;
        const auto w = basalt_fixture::write(d.path, "V4", s);
        check(error_of(w.paths[0]).find("versions 1, 2 and 3") != std::string::npos,
              "version 4 is refused, naming what is handled");
    }
    {
        TempDir d;
        const auto w = basalt_fixture::write(d.path, "Bad", base_spec(),
                                             [](uint32_t p, std::vector<uint8_t>& f) {
                                                 if (p == 0) f[0] = 'X';
                                             });
        check(error_of(w.paths[0]).find("not a .basalt model file") != std::string::npos,
              "a bad magic is refused");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.cut = 100;
        const auto w = basalt_fixture::write(d.path, "Cut", s);
        check(error_of(w.paths[0]).find("truncated") != std::string::npos, "a truncated file is refused");
    }
    {
        TempDir d;
        const auto w = basalt_fixture::write(d.path, "PartByte", base_spec(),
                                             [](uint32_t p, std::vector<uint8_t>& f) {
                                                 if (p == 0) f[64 + 112] = 1;   // a v2 entry's part byte
                                             });
        check(error_of(w.paths[0]).find("one file") != std::string::npos,
              "a version 2 entry naming a part is refused");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        s.experts_part = 1;
        const auto w = basalt_fixture::write(d.path, "Split", s);
        check(error_of(w.paths[1]).find("part 2") != std::string::npos &&
                  error_of(w.paths[1]).find("takes part 1") != std::string::npos,
              "a part that is not part 1 is refused");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        s.experts_part = 1;
        const auto w = basalt_fixture::write(d.path, "Split", s);
        fs::remove(w.paths[1]);
        check(error_of(w.paths[0]).find("missing") != std::string::npos, "a missing part is refused, naming it");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        s.experts_part = 1;
        const auto w = basalt_fixture::write(d.path, "Split", s);
        // part 2's pack id, corrupted: another pack's part
        std::vector<uint8_t> f;
        {
            std::FILE* g = std::fopen(w.paths[1].c_str(), "rb");
            f.resize((size_t) fs::file_size(w.paths[1]));
            std::fread(f.data(), 1, f.size(), g);
            std::fclose(g);
        }
        f[32] ^= 0xFF;
        {
            std::FILE* g = std::fopen(w.paths[1].c_str(), "wb");
            std::fwrite(f.data(), 1, f.size(), g);
            std::fclose(g);
        }
        check(error_of(w.paths[0]).find("not this pack") != std::string::npos,
              "a part of another pack is refused");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        s.experts_part = 1;
        s.cut = 100;
        s.cut_part = 1;
        const auto w = basalt_fixture::write(d.path, "Split", s);
        check(error_of(w.paths[0]).find("truncated") != std::string::npos, "a truncated part is refused");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.version = 3;
        s.experts_part = 1;
        const auto w = basalt_fixture::write(d.path, "Split", s,
                                             [](uint32_t p, std::vector<uint8_t>& f) {
                                                 if (p == 1) {
                                                     const uint64_t e = 64 + 64;   // its section's offset
                                                     uint64_t v;
                                                     std::memcpy(&v, f.data() + e, 8);
                                                     v += strata::kBasaltSectionAlign;
                                                     std::memcpy(f.data() + e, &v, 8);
                                                 }
                                             });
        check(error_of(w.paths[0]).find("differently from part 1's table") != std::string::npos,
              "a part whose table disagrees with part 1's is refused");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.corrupt_tensor_offset = 0;
        const auto w = basalt_fixture::write(d.path, "Past", s);
        check(error_of(w.paths[0]).find("does not fit the gguf section") != std::string::npos,
              "a tensor past its section is refused");
    }
    {
        // v6 is v5's columns (NVFP4 blobs merely end in a tail the engine knows about)
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.layout_version = 6;
        const auto w = basalt_fixture::write(d.path, "V6", s);
        const strata::BasaltFile f(w.paths[0]);
        const strata::BasaltExpertLayer* l0 = f.expert_layer(0);
        check(l0 && l0->gu_type == Q4_K && l0->d_type == Q5_K && !l0->per_expert,
              "a v6 layout reads as v5's columns");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.layout_version = 7;
        s.up_type = Q6_K;
        const auto w = basalt_fixture::write(d.path, "V7", s);
        const strata::BasaltFile f(w.paths[0]);
        const strata::BasaltExpertLayer* l0 = f.expert_layer(0);
        check(l0 && l0->up_type == Q6_K && l0->gu_type == Q4_K, "a v7 layout keeps the up rows' own type");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.layout_version = 8;
        const auto w = basalt_fixture::write(d.path, "V8", s);
        const strata::BasaltFile f(w.paths[0]);
        const strata::BasaltSection* exp = f.section("experts");
        const strata::BasaltExpertLayer* l0 = f.expert_layer(0);
        const strata::BasaltExpertLayer* l1 = f.expert_layer(1);
        const uint64_t blob = 2 * basalt_fixture::matrix_bytes(Q4_K) + basalt_fixture::matrix_bytes(Q5_K);
        check(l0 && l0->per_expert && l0->ex_gu.size() == 2 && l0->ex_blob[0] == blob &&
                  l0->ex_off[0] == 0 && l0->ex_off[1] == blob && l1->ex_off[0] == 2 * blob &&
                  l0->offset == exp->offset && l1->offset == exp->offset + 2 * blob,
              "a v8 layout keeps each expert's own record, packed in order");
    }
    {
        TempDir d;
        basalt_fixture::Spec s = base_spec();
        s.layout_version = 9;
        const auto w = basalt_fixture::write(d.path, "V9", s);
        check(error_of(w.paths[0]).find("handles v5 to v8") != std::string::npos,
              "an experts layout this reader does not handle is refused");
    }
    std::printf(g_fail ? "basalt_reader_test: %d FAILED\n" : "basalt_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    try {
        return run_tests();
    } catch (const std::exception& e) {
        std::printf("  %-78s FAIL (the test threw: %s)\n", "every block ran to its end", e.what());
        return 1;
    }
}