#pragma once

#include "llama.h"
#include <string>

// The vocabulary and chat template of a .basalt model file: its meta section's gguf_kv, rebuilt as a
// gguf_context and loaded vocab-only.  Returns null and sets `err` when the pack cannot be read.
llama_model * load_basalt_vocab(const std::string & path, llama_model_params params, std::string & err);

// Whether `path` is a .basalt model file (its first eight bytes are the BASALTMF magic).
bool is_basalt_pack(const std::string & path);