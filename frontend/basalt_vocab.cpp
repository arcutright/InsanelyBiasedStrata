// frontend/basalt_vocab.cpp - the vocabulary and chat template of a .basalt model file.
//
// A pack is not a GGUF, so llama.cpp cannot read it; but its meta section carries the source GGUF's
// metadata (gguf_kv), tokenizer and all.  This rebuilds a gguf_context from that JSON and loads it
// vocab-only, as hy4_vocab.cpp does for the Hy4 container.  The two attempts strata_context.cpp makes
// for a GGUF an architecture this llama.cpp does not know: the pack's own keys first, then
// general.architecture overridden to "llama" and - when the architecture is qwen4exp and its pre-tokenizer
// the "qwen4" the converter wrote - tokenizer.ggml.pre to the name it is known under ("qwen35").
#include "basalt_vocab.hpp"

#include "strata/artifact/basalt_reader.hpp"

#include "gguf.h"
#include "log.h"
#include "nlohmann/json.hpp"

#include <memory>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;

bool is_basalt_pack(const std::string & path) { return strata::basalt_is_pack(path); }

namespace {

// The keys llama.cpp reads as uint32_t (llama-vocab.cpp's special-token table, the token-type count);
// every other integer is stored the way a GGUF stores integers: u32 while it fits, then u64, and i64
// for the negative.
bool is_u32_key(const std::string & key) {
    return (key.size() >= 10 && key.compare(key.size() - 10, 10, "_token_id") == 0) ||
           key == "tokenizer.ggml.token_type_count" || key == "general.file_type" ||
           key == "general.quantization_version";
}

void set_value(gguf_context * gg, const std::string & key, const json & v) {
    if (v.is_string()) {
        gguf_set_val_str(gg, key.c_str(), v.get_ref<const std::string &>().c_str());
        return;
    }
    if (v.is_boolean()) {
        gguf_set_val_bool(gg, key.c_str(), v.get<bool>());
        return;
    }
    if (v.is_number_integer()) {
        const int64_t i = v.get<int64_t>();
        if (i < 0) gguf_set_val_i64(gg, key.c_str(), i);
        else if (is_u32_key(key) || (uint64_t) i <= 0xFFFFFFFFull) gguf_set_val_u32(gg, key.c_str(), (uint32_t) i);
        else gguf_set_val_u64(gg, key.c_str(), (uint64_t) i);
        return;
    }
    if (v.is_number_float()) {
        gguf_set_val_f32(gg, key.c_str(), v.get<float>());
        return;
    }
    if (!v.is_array())
        throw std::runtime_error("the key " + key + " is " + v.type_name() + ", which a GGUF has no room for");

    // An array: every element of one kind, as a GGUF array is.
    bool all_str = true, all_bool = true, all_int = true, all_float = true;
    for (const auto & e : v) {
        all_str = all_str && e.is_string();
        all_bool = all_bool && e.is_boolean();
        all_int = all_int && e.is_number_integer();
        all_float = all_float && e.is_number_float();
    }
    if (all_str) {
        std::vector<const char *> items;
        items.reserve(v.size());
        for (const auto & e : v) items.push_back(e.get_ref<const std::string &>().c_str());
        gguf_set_arr_str(gg, key.c_str(), items.data(), items.size());
    } else if (all_bool) {
        std::vector<uint8_t> items(v.size());
        for (size_t i = 0; i < v.size(); ++i) items[i] = v[i].get<bool>() ? 1 : 0;
        gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_BOOL, items.data(), items.size());
    } else if (all_int) {
        // token_type is read as int32 (llama-vocab.cpp checks the array's type); the rest as their width.
        if (key == "tokenizer.ggml.token_type") {
            std::vector<int32_t> items;
            items.reserve(v.size());
            for (const auto & e : v) items.push_back(e.get<int32_t>());
            gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_INT32, items.data(), items.size());
        } else {
            bool fits32 = true, fitsu32 = true;
            for (const auto & e : v) {
                const int64_t i = e.get<int64_t>();
                if (i < 0 || (uint64_t) i > 0x7FFFFFFFull) fits32 = false;
                if ((uint64_t) i > 0xFFFFFFFFull || i < 0) fitsu32 = false;
            }
            if (fits32) {
                std::vector<int32_t> items;
                items.reserve(v.size());
                for (const auto & e : v) items.push_back(e.get<int32_t>());
                gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_INT32, items.data(), items.size());
            } else if (fitsu32) {
                std::vector<uint32_t> items;
                items.reserve(v.size());
                for (const auto & e : v) items.push_back(e.get<uint32_t>());
                gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_UINT32, items.data(), items.size());
            } else {
                bool any_neg = false;
                for (const auto & e : v)
                    if (e.get<int64_t>() < 0) any_neg = true;
                if (any_neg) {
                    std::vector<int64_t> items;
                    items.reserve(v.size());
                    for (const auto & e : v) items.push_back(e.get<int64_t>());
                    gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_INT64, items.data(), items.size());
                } else {
                    std::vector<uint64_t> items;
                    items.reserve(v.size());
                    for (const auto & e : v) items.push_back(e.get<uint64_t>());
                    gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_UINT64, items.data(), items.size());
                }
            }
        }
    } else if (all_float) {
        std::vector<float> items;
        items.reserve(v.size());
        for (const auto & e : v) items.push_back(e.get<float>());
        gguf_set_arr_data(gg, key.c_str(), GGUF_TYPE_FLOAT32, items.data(), items.size());
    } else {
        throw std::runtime_error("the key " + key + " holds elements of more than one kind");
    }
}

std::unique_ptr<gguf_context, decltype(&gguf_free)> build_context(const json & kv) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    for (const auto & [key, value] : kv.items()) {
        if (value.is_null()) continue;   // a key the source GGUF did not carry
        set_value(metadata.get(), key, value);
    }
    return metadata;
}

}  // namespace

llama_model * load_basalt_vocab(const std::string & path, llama_model_params params, std::string & err) {
    try {
        strata::BasaltFile file(path);   // throws when the pack cannot be read
        std::string text;
        if (!file.read_section("meta", text)) throw std::runtime_error("the pack has no meta section");
        const json meta = json::parse(text, nullptr, false);
        if (meta.is_discarded() || !meta.is_object()) throw std::runtime_error("the meta section is not JSON");
        const json * kv = meta.contains("gguf_kv") && meta["gguf_kv"].is_object() ? &meta["gguf_kv"] : nullptr;
        if (!kv) throw std::runtime_error("the meta has no gguf_kv object");

        params.vocab_only = true;
        auto metadata = build_context(*kv);

        std::string arch;
        if (kv->contains("general.architecture") && (*kv)["general.architecture"].is_string())
            arch = (*kv)["general.architecture"].get<std::string>();
        // A qwen4exp pack's own keys cannot load: this llama.cpp knows the architecture but not the
        // "qwen4" pre-tokenizer the converter wrote, so the plain first attempt is a foregone failure
        // (and a logged error) - go straight to the overrides.  Every other family tries its own keys
        // first, as the GGUF path does.
        const bool qwen4_pre = (arch == "qwen4exp" || arch == "qwen4exp_loop") &&
                               kv->contains("tokenizer.ggml.pre") && (*kv)["tokenizer.ggml.pre"].is_string() &&
                               (*kv)["tokenizer.ggml.pre"].get<std::string>() == "qwen4";
        if (!qwen4_pre) {
            // the pack's own keys first
            if (llama_model * model = llama_model_init_from_user(metadata.get(), nullptr, nullptr, params)) return model;
            // then the overrides strata_context.cpp makes for a GGUF of an architecture this llama.cpp does not
            // know: the name it runs the tensors under is not the name the vocabulary was written with.
            LOG_WRN("vocabulary load failed; retrying with general.architecture overridden to \"llama\" (vocabulary only)\n");
        }

        llama_model_kv_override ov[3] = {};
        snprintf(ov[0].key, sizeof(ov[0].key), "%s", "general.architecture");
        ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        snprintf(ov[0].val_str, sizeof(ov[0].val_str), "%s", "llama");
        if (qwen4_pre) {
            snprintf(ov[1].key, sizeof(ov[1].key), "%s", "tokenizer.ggml.pre");
            ov[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            snprintf(ov[1].val_str, sizeof(ov[1].val_str), "%s", "qwen35");
        }
        params.kv_overrides = ov;
        return llama_model_init_from_user(metadata.get(), nullptr, nullptr, params);
    } catch (const std::exception & e) {
        err = path + ": " + e.what();
        return nullptr;
    }
}