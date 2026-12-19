// include/strata/artifact/basalt_reader.hpp - the .basalt model file's reader, mmap, no ggml dependency.
//
// A .basalt pack holds everything a model runs from.  The container is a 64 KiB header (magic BASALTMF,
// a version, and a table of up to 511 named sections with their part, offset, size and SHA-256), then
// the sections, each starting at a multiple of 2 MiB.  The authoritative layout is basalt's
// include/basalt/core/model_format.hpp; tools/model_file.py is its Python counterpart.  This reader
// takes version 1, 2 and 3:
//   * versions 1 and 2 are one file; version 1 differs only in what it carries (a `profile` section,
//     no `hc8`, meta records for sampling and the converter) - the container and the meta's shape are
//     the version 2 ones, and the extra sections and records are ignored;
//   * version 3 is a pack that comes in parts: a pack too large for one file is NAME-01.basalt,
//     NAME-02.basalt, ...  Part 1 holds the whole section table - each entry names the part holding the
//     section and the offset inside that part - and after it a table of the other parts (size, pack
//     id).  A section is never split across files; a part is found by turning the trailing -01 of the
//     given file into -02, -03, ...; only part 1 is given to the engine.  A pack that fits one file
//     stays version 2, and a one-file version 3 pack reads the same.
//
// BasaltFile reads a pack the way GgufFile reads a GGUF, and nothing is written to disk or copied out:
//   * meta.tensors names every non-expert tensor with its type, shape, size and its offset in the
//     `gguf` section, and meta.gguf_kv carries the source GGUF's metadata (general.*, <arch>.*,
//     tokenizer.*); tensors() and get() present those, tensor_data() points into the mapping;
//   * the routed experts are in the `experts` section, one blob per expert - its [gate | up | down]
//     rows back to back - described by experts.layout ("# experts v5": layer gu_type d_type offset
//     blob_bytes; v6 the same columns for NVFP4 blobs, which end in a 16-byte FP32 tail; v7 a sixth
//     column, the up rows' type, for layers whose gate and up differ; v8 per-expert records, an
//     "e layer expert gu_type d_type up_type blob_bytes" line per expert).  expert_layer() gives a
//     layer's blob; the engine addresses the three roles inside it with one stride, or, for v8, with
//     the per-expert offsets the layout gives.
//
// The meta section is JSON and the engine has no JSON library, so this carries a small reader for
// the machine-written subset (objects, arrays, strings with \u escapes, numbers, true/false/null).
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // windows.h's min/max macros would break std::min/std::max in every file that includes this one
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata {

// ---- the container (basalt's model_format.hpp) ----
inline constexpr char kBasaltMagic[8] = {'B', 'A', 'S', 'A', 'L', 'T', 'M', 'F'};
inline constexpr uint64_t kBasaltHeaderBytes = 64ull << 10;
inline constexpr uint64_t kBasaltSectionAlign = 2ull << 20;
inline constexpr uint64_t kBasaltTensorAlign = 4096;   // inside the `gguf` section
inline constexpr uint32_t kBasaltEntryBytes = 128;
inline constexpr uint32_t kBasaltMaxSections = (uint32_t) ((kBasaltHeaderBytes - 64) / kBasaltEntryBytes);
inline constexpr uint32_t kBasaltPartEntryBytes = 40;   // version 3: a later part's size and pack id
inline constexpr uint32_t kBasaltMaxParts = 99;         // two digits in the file names

/// Is `path` a .basalt file?  Reads its first 8 bytes; false when the file cannot be read.
inline bool basalt_is_pack(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    const size_t n = std::fread(magic, 1, sizeof(magic), f);
    std::fclose(f);
    return n == sizeof(magic) && std::memcmp(magic, kBasaltMagic, sizeof(magic)) == 0;
}

/// One section of the table: its name, the part (file) that holds it, and where inside that part.
struct BasaltSection {
    std::string name;
    uint32_t part = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
};

// ---- a small JSON reader for the meta section ----
//
// The pack's meta is machine-written and this reads that subset and nothing more: anything else is
// refused rather than guessed at.  Numbers split into Int (fits int64_t) and Float; objects keep
// their members in a map.
class BasaltJson {
public:
    enum class Type { Null, Bool, Int, Float, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0;
    std::string s;
    std::vector<BasaltJson> items;                 // Array
    std::map<std::string, BasaltJson> members;     // Object

    bool is_num() const { return type == Type::Int || type == Type::Float; }
    /// The member `key`, or nullptr (also nullptr when this is not an object).
    const BasaltJson* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        const auto it = members.find(key);
        return it == members.end() ? nullptr : &it->second;
    }
    /// The member `key`, refused with `what` when it is not there or is not an object.
    const BasaltJson& at(const std::string& key, const std::string& what) const {
        const BasaltJson* v = find(key);
        if (!v) throw std::runtime_error("the .basalt meta has no " + what + "." + key);
        return *v;
    }
    int64_t as_int(const std::string& what) const {
        if (type != Type::Int) throw std::runtime_error("the .basalt meta's " + what + " is not an integer");
        return i;
    }
    const std::vector<BasaltJson>& as_array(const std::string& what) const {
        if (type != Type::Array) throw std::runtime_error("the .basalt meta's " + what + " is not an array");
        return items;
    }
    const std::string& as_string(const std::string& what) const {
        if (type != Type::String) throw std::runtime_error("the .basalt meta's " + what + " is not a string");
        return s;
    }
};

// Parse `text` as one JSON value.  Throws std::runtime_error, naming `what`, on anything else.
inline BasaltJson basalt_json_parse(const std::string& text, const std::string& what) {
    struct P {
        const std::string& t;
        const std::string what;
        size_t pos = 0;
        explicit P(const std::string& text, const std::string& w) : t(text), what(w) {}
        [[noreturn]] void fail(const std::string& why) const {
            throw std::runtime_error("the .basalt meta (" + what + "): " + why + " at byte " + std::to_string(pos));
        }
        void ws() {
            while (pos < t.size() && (t[pos] == ' ' || t[pos] == '\t' || t[pos] == '\n' || t[pos] == '\r')) ++pos;
        }
        char take() {
            ws();
            if (pos >= t.size()) fail("unexpected end");
            return t[pos++];
        }
        void lit(const char* word) {
            const size_t n = std::strlen(word);
            if (t.compare(pos, n, word) != 0) fail(std::string("expected ") + word);
            pos += n;
        }
        static void utf8(std::string& out, uint32_t cp) {
            if (cp < 0x80) {
                out.push_back((char) cp);
            } else if (cp < 0x800) {
                out.push_back((char) (0xC0 | (cp >> 6)));
                out.push_back((char) (0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back((char) (0xE0 | (cp >> 12)));
                out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char) (0x80 | (cp & 0x3F)));
            } else {
                out.push_back((char) (0xF0 | (cp >> 18)));
                out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
                out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
                out.push_back((char) (0x80 | (cp & 0x3F)));
            }
        }
        uint32_t hex4() {
            uint32_t v = 0;
            for (int k = 0; k < 4; ++k) {
                if (pos >= t.size()) fail("bad \\u escape");
                const char c = t[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
                else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
                else fail("bad \\u escape");
            }
            return v;
        }
        std::string str() {
            if (take() != '"') fail("expected a string");
            std::string out;
            for (;;) {
                if (pos >= t.size()) fail("unterminated string");
                const char c = t[pos++];
                if (c == '"') return out;
                if (c != '\\') {
                    out.push_back(c);
                    continue;
                }
                if (pos >= t.size()) fail("unterminated escape");
                const char e = t[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos + 1 >= t.size() || t[pos] != '\\' || t[pos + 1] != 'u') fail("lone surrogate");
                            pos += 2;
                            const uint32_t lo = hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF) fail("bad surrogate pair");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
                            fail("lone surrogate");
                        }
                        utf8(out, cp);
                        break;
                    }
                    default: fail("bad escape");
                }
            }
        }
        BasaltJson num() {
            const size_t start = pos;
            if (pos < t.size() && (t[pos] == '-' || t[pos] == '+')) ++pos;
            bool floaty = false;
            while (pos < t.size()) {
                const char c = t[pos];
                if (c >= '0' && c <= '9') {
                    ++pos;
                } else if (c == '.' || c == 'e' || c == 'E') {
                    floaty = true;
                    ++pos;
                    if (pos < t.size() && (t[pos] == '-' || t[pos] == '+')) ++pos;
                } else {
                    break;
                }
            }
            if (pos == start) fail("expected a number");
            const std::string token = t.substr(start, pos - start);
            BasaltJson v;
            if (!floaty) {
                errno = 0;
                const long long i = std::strtoll(token.c_str(), nullptr, 10);
                if (errno == ERANGE) fail("integer out of range: " + token);
                v.type = BasaltJson::Type::Int;
                v.i = i;
            } else {
                v.type = BasaltJson::Type::Float;
                v.d = std::strtod(token.c_str(), nullptr);
            }
            return v;
        }
        BasaltJson value() {
            const char c = take();
            BasaltJson v;
            switch (c) {
                case '{': {
                    v.type = BasaltJson::Type::Object;
                    if (take() == '}') return v;
                    pos--;
                    for (;;) {
                        const std::string key = str();
                        if (take() != ':') fail("expected ':'");
                        v.members.emplace(std::move(key), value());
                        const char n = take();
                        if (n == '}') return v;
                        if (n != ',') fail("expected ',' or '}'");
                    }
                }
                case '[': {
                    v.type = BasaltJson::Type::Array;
                    if (take() == ']') return v;
                    pos--;
                    for (;;) {
                        v.items.push_back(value());
                        const char n = take();
                        if (n == ']') return v;
                        if (n != ',') fail("expected ',' or ']'");
                    }
                }
                case '"': {
                    v.type = BasaltJson::Type::String;
                    pos--;
                    v.s = str();
                    return v;
                }
                case 't': lit("rue"); v.type = BasaltJson::Type::Bool; v.b = true; return v;
                case 'f': lit("alse"); v.type = BasaltJson::Type::Bool; return v;
                case 'n': lit("ull"); return v;
                default:
                    pos--;
                    v = num();
                    return v;
            }
        }
    } p(text, what);
    BasaltJson v = p.value();
    p.ws();
    if (p.pos != text.size()) p.fail("trailing characters");
    return v;
}

// ---- the file ----

/// One layer's routed experts in the `experts` section: n_expert blobs back to back, each the
/// expert's [gate | up | down] rows, `blob_bytes` long.  The part is the one holding `experts`; the
/// offset is from the start of that part's file.
struct BasaltExpertLayer {
    int layer = 0;
    uint32_t gu_type = 0;      // the gate's (and, under v5 and v6, the up's) type
    uint32_t d_type = 0;       // the down's
    uint32_t up_type = 0;      // v7: the up rows' type when it differs from the gate's
    uint32_t part = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
    uint32_t n_expert = 0;
    // v8: one record per expert, in order; `off` from the start of the experts section, `blob` its
    // whole size.  Empty under v5 to v7, where every expert of a layer is blob_bytes at a stride.
    bool per_expert = false;
    std::vector<uint32_t> ex_gu, ex_d, ex_up;
    std::vector<uint64_t> ex_off, ex_blob;
};

class BasaltFile {
public:
    explicit BasaltFile(const std::string& path) : path_(path) {
        try {
            open();
        } catch (...) {
            close();
            throw;
        }
    }
    ~BasaltFile() { close(); }
    BasaltFile(const BasaltFile&) = delete;
    BasaltFile& operator=(const BasaltFile&) = delete;

    // The GgufFile interface Shards reads.
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return 0; }   // tensor offsets are from the start of their part
    /// Every part's bytes together (a pack in parts is one model).
    uint64_t file_size() const { return total_size_; }
    uint64_t alignment() const { return kBasaltTensorAlign; }
    const std::string& path() const { return path_; }
    /// Every part of the pack, part 1 (the file given) first.
    const std::vector<std::string>& paths() const { return part_paths_; }
    const TensorInfo* find(const std::string& name) const {
        for (const TensorInfo& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const TensorInfo& t : tensors_)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const uint8_t* tensor_data(const TensorInfo& t) const { return part_base_[t.part] + t.offset; }
    /// Whether a tensor's payload lies inside its part (open() proved every one does; Shards checks again).
    bool in_bounds(const TensorInfo& t) const {
        const uint64_t bytes = tensor_payload_bytes(t);
        const uint64_t room = part_size_[t.part];
        return bytes != 0 && t.offset <= room && bytes <= room - t.offset;
    }

    // The container.
    const std::vector<BasaltSection>& sections() const { return sections_; }
    const BasaltSection* section(const std::string& name) const {
        for (const BasaltSection& s : sections_)
            if (s.name == name) return &s;
        return nullptr;
    }
    /// A top-level meta member (dflash2, mtp, vision, ...) as parsed JSON, or nullptr.
    const BasaltJson* meta_member(const std::string& key) const { return meta_json_.find(key); }
    bool has_section(const std::string& name) const { return section(name) != nullptr; }
    /// A section's bytes, copied out (the meta is a few MB; the rest is never read whole).
    bool read_section(const std::string& name, std::string& out) const {
        const BasaltSection* s = section(name);
        if (!s) return false;
        out.assign((const char*) part_base_[s->part] + s->offset,
                   (const char*) part_base_[s->part] + s->offset + s->size);
        return true;
    }
    /// The layer's routed experts, or nullptr when the pack gives layer `il` none.
    const BasaltExpertLayer* expert_layer(int il) const {
        for (const BasaltExpertLayer& e : experts_)
            if (e.layer == il) return &e;
        return nullptr;
    }
    /// `bytes` at `offset` in part `part`, bounds-checked, for the names outside the tensor table.
    const uint8_t* tensor_at(uint32_t part, uint64_t offset, uint64_t bytes, const char* what) const {
        if (part >= part_size_.size()) throw std::runtime_error(std::string(what) + " names a part the pack has");
        if (offset > part_size_[part] || bytes > part_size_[part] - offset)
            throw std::runtime_error(std::string(what) + " does not fit its part");
        return part_base_[part] + offset;
    }

private:
    void open() {
        open_part(path_);
        parse_header();
        if (version_ == 3 && extra_parts_ > 0) {
            parse_part_table();
            open_parts();
        }
        verify_sections();
        parse_meta();
    }
    void close() {
        for (size_t i = 0; i < part_base_.size(); ++i) close_part(i);
        part_base_.clear();
        part_paths_.clear();
#ifdef _WIN32
        part_file_.clear();
        part_map_.clear();
#else
        part_fd_.clear();
#endif
    }

    // One part: mapped, its bytes recorded.  `path` is part 1's, then part 2's, and so on.
    void open_part(const std::string& path) {
        uint64_t size = 0;
        const uint8_t* base = nullptr;
#ifdef _WIN32
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
        LARGE_INTEGER li{};
        GetFileSizeEx(h, &li);
        size = (uint64_t) li.QuadPart;
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) {
            CloseHandle(h);
            throw std::runtime_error("CreateFileMapping failed for " + path);
        }
        base = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!base) {
            CloseHandle(m);
            CloseHandle(h);
            throw std::runtime_error("MapViewOfFile failed for " + path);
        }
        part_file_.push_back(h);
        part_map_.push_back(m);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed for " + path);
        size = (uint64_t) st.st_size;
        if (size) {
            void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("mmap failed for " + path);
            }
            base = (const uint8_t*) p;
        }
        part_fd_.push_back(fd);
#endif
        part_paths_.push_back(path);
        part_base_.push_back(base);
        part_size_.push_back(size);
        total_size_ += size;
    }
    void close_part(size_t i) {
        if (i >= part_base_.size() || !part_base_[i]) return;
#ifdef _WIN32
        UnmapViewOfFile((void*) part_base_[i]);
        if (i < part_map_.size() && part_map_[i]) CloseHandle((HANDLE) part_map_[i]);
        if (i < part_file_.size() && part_file_[i]) CloseHandle((HANDLE) part_file_[i]);
#else
        if (i < part_fd_.size() && part_fd_[i] >= 0) ::close(part_fd_[i]);
        munmap((void*) part_base_[i], part_size_[i]);
#endif
        total_size_ -= part_size_[i];
        part_size_[i] = 0;
        part_base_[i] = nullptr;
    }

    template <class T> T at(uint32_t part, uint64_t off) const {
        if (off + sizeof(T) > part_size_[part])
            throw std::runtime_error(part_paths_[part] + " ends before its header does");
        T v;
        std::memcpy(&v, part_base_[part] + off, sizeof(T));
        return v;
    }

    // Part 1's header and section table.  A version 3 pack in parts says so here (part 0, extra_parts,
    // pack_id); versions 1 and 2 are one file and carry none of that.
    void parse_header() {
        const uint8_t* base = part_base_[0];
        if (std::memcmp(base, kBasaltMagic, 8) != 0)
            throw std::runtime_error(path_ + " is not a .basalt model file");
        version_ = at<uint32_t>(0, 8);
        if (version_ != 1 && version_ != 2 && version_ != 3)
            throw std::runtime_error(path_ + ": .basalt version " + std::to_string(version_) +
                                     ", this reader handles versions 1, 2 and 3");
        const uint32_t n = at<uint32_t>(0, 12);
        const uint64_t file_bytes = at<uint64_t>(0, 16);
        const uint32_t part = at<uint8_t>(0, 24);
        const uint32_t extra = at<uint8_t>(0, 25);
        if (part != 0)
            throw std::runtime_error(path_ + " is part " + std::to_string(part + 1) +
                                     " of a pack; the engine takes part 1 (the -01 file)");
        if (version_ < 3 && extra != 0)
            throw std::runtime_error(path_ + ": a version " + std::to_string(version_) +
                                     " pack is one file, but its header says " + std::to_string(extra) + " more parts");
        extra_parts_ = version_ == 3 ? extra : 0;
        // The pack id (and the bytes around it) identify the parts of one pack; a one-file pack's is zero.
        for (uint32_t i = 26; i < 64; ++i) {
            if (base[i] == 0) continue;
            if (version_ == 3 && extra_parts_ > 0 && i >= 32) break;   // the pack id of a pack in parts
            throw std::runtime_error(path_ + ": a one-file pack's header is zero past its size, but byte " +
                                     std::to_string(i) + " is not");
        }
        if (version_ == 3 && extra_parts_ > 0) {
            std::memcpy(pack_id_, base + 32, 32);
            if (extra_parts_ + 1 > kBasaltMaxParts)
                throw std::runtime_error(path_ + ": " + std::to_string(extra_parts_ + 1) + " parts, more than 99");
        }
        if (n > kBasaltMaxSections)
            throw std::runtime_error(path_ + ": " + std::to_string(n) + " sections, more than the table holds");
        if (part_size_[0] < file_bytes)
            throw std::runtime_error(path_ + " is truncated (" + std::to_string(part_size_[0]) + " of " +
                                     std::to_string(file_bytes) + " bytes)");
        if (extra_parts_ > 0) {
            const uint64_t table = 64 + (uint64_t) n * kBasaltEntryBytes +
                                  (uint64_t) extra_parts_ * kBasaltPartEntryBytes;
            if (table > kBasaltHeaderBytes)
                throw std::runtime_error(path_ + ": its section table and part table do not fit the header");
            if (file_bytes < table)
                throw std::runtime_error(path_ + " is truncated: its header ends before the part table");
        }
        std::set<std::string> names;
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t e = 64 + (uint64_t) i * kBasaltEntryBytes;
            BasaltSection s;
            const char* raw = (const char*) base + e;
            size_t len = 0;
            while (len < 64 && raw[len]) ++len;
            s.name.assign(raw, len);
            s.offset = at<uint64_t>(0, e + 64);
            s.size = at<uint64_t>(0, e + 72);
            const uint32_t spart = at<uint8_t>(0, e + 112);
            if (version_ < 3 || extra_parts_ == 0) {
                if (spart != 0)
                    throw std::runtime_error("the section '" + s.name + "' names part " + std::to_string(spart + 1) +
                                             ", but this pack is one file");
            } else if (spart >= extra_parts_ + 1) {
                throw std::runtime_error("the section '" + s.name + "' names part " + std::to_string(spart + 1) +
                                         ", but the pack has " + std::to_string(extra_parts_ + 1) + " parts");
            }
            if (!names.insert(s.name).second)
                throw std::runtime_error(path_ + ": the section '" + s.name + "' is listed twice");
            if (s.offset % kBasaltSectionAlign != 0)
                throw std::runtime_error("the section '" + s.name + "' does not start on a 2 MiB boundary");
            s.part = spart;
            sections_.push_back(std::move(s));
        }
    }

    // Part 1's table of the other parts: each one's size and the pack id its header must carry.
    void parse_part_table() {
        part_info_.resize(extra_parts_);
        for (uint32_t k = 0; k < extra_parts_; ++k) {
            const uint64_t e = 64 + (uint64_t) sections_.size() * kBasaltEntryBytes +
                               (uint64_t) k * kBasaltPartEntryBytes;
            part_info_[k].bytes = at<uint64_t>(0, e);
            std::memcpy(part_info_[k].pack_id, part_base_[0] + e + 8, 32);
        }
    }

    // Parts 2, 3, ...: named by turning the trailing -01 of the given file into -02, -03, ...; each
    // must be this pack's (the same pack id), must not be truncated, and must list the sections part
    // 1's table gives it, at the same offsets and sizes.
    void open_parts() {
        std::string stem = path_;
        const std::string suffix = ".basalt";
        if (stem.size() >= suffix.size() && stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0)
            stem.resize(stem.size() - suffix.size());
        const std::string one = "-01";
        if (stem.size() >= one.size() && stem.compare(stem.size() - one.size(), one.size(), one) == 0)
            stem.resize(stem.size() - one.size());
        for (uint32_t k = 0; k < extra_parts_; ++k) {
            char tail[16];
            std::snprintf(tail, sizeof tail, "-%02d.basalt", k + 2);
            const std::string sib = stem + tail;
            std::FILE* probe = std::fopen(sib.c_str(), "rb");
            if (!probe)
                throw std::runtime_error("part " + std::to_string(k + 2) + " of the pack is missing: " + sib);
            std::fclose(probe);
            open_part(sib);
            const uint32_t idx = (uint32_t) (part_base_.size() - 1);
            if (std::memcmp(part_base_[idx], kBasaltMagic, 8) != 0)
                throw std::runtime_error(sib + " is not a .basalt model file");
            if (at<uint32_t>(idx, 8) != 3)
                throw std::runtime_error(sib + ": .basalt version " + std::to_string(at<uint32_t>(idx, 8)) +
                                         ", a pack in parts is version 3");
            if (at<uint8_t>(idx, 24) != k + 1)
                throw std::runtime_error(sib + " is not part " + std::to_string(k + 2) + " of this pack");
            if (std::memcmp(part_base_[idx] + 32, pack_id_, 32) != 0 ||
                std::memcmp(part_base_[idx] + 32, part_info_[k].pack_id, 32) != 0)
                throw std::runtime_error(sib + " is not this pack (its pack id differs)");
            const uint64_t file_bytes = at<uint64_t>(idx, 16);
            if (part_size_[idx] < file_bytes || part_size_[idx] < part_info_[k].bytes)
                throw std::runtime_error(sib + " is truncated (" + std::to_string(part_size_[idx]) + " of " +
                                         std::to_string(std::max(file_bytes, part_info_[k].bytes)) + " bytes)");
            check_part_table(idx, k + 1);   // the sibling is part index k + 1; section part bytes are 0-based
        }
    }

    // A part's own section table against part 1's view of it.
    void check_part_table(uint32_t idx, uint32_t number) {
        const uint32_t n = at<uint32_t>(idx, 12);
        if (64 + (uint64_t) n * kBasaltEntryBytes > part_size_[idx])
            throw std::runtime_error(part_paths_[idx] + " ends before its section table does");
        std::set<std::string> seen;
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t e = 64 + (uint64_t) i * kBasaltEntryBytes;
            const char* raw = (const char*) part_base_[idx] + e;
            size_t len = 0;
            while (len < 64 && raw[len]) ++len;
            const std::string name(raw, len);
            const BasaltSection* s = section(name);
            if (!s || s->part != number || s->offset != at<uint64_t>(idx, e + 64) ||
                s->size != at<uint64_t>(idx, e + 72))
                throw std::runtime_error(part_paths_[idx] + " lists the section '" + name +
                                         "' differently from part 1's table");
            if (!seen.insert(name).second)
                throw std::runtime_error(part_paths_[idx] + ": the section '" + name + "' is listed twice");
        }
        uint32_t expected = 0;
        for (const BasaltSection& s : sections_)
            if (s.part == number) ++expected;
        if (seen.size() != expected)
            throw std::runtime_error(part_paths_[idx] + " lists " + std::to_string(seen.size()) +
                                     " sections, part 1's table gives it " + std::to_string(expected));
    }

    void verify_sections() {
        for (const BasaltSection& s : sections_) {
            if (s.part >= part_size_.size())
                throw std::runtime_error("the section '" + s.name + "' names a part the pack has");
            if (s.offset > part_size_[s.part] || s.size > part_size_[s.part] - s.offset)
                throw std::runtime_error("the section '" + s.name + "' does not fit part " +
                                         std::to_string(s.part + 1) + " of " + path_);
        }
    }

    void parse_meta() {
        std::string text;
        if (!read_section("meta", text))
            throw std::runtime_error(path_ + " has no meta section");
        const BasaltJson meta = basalt_json_parse(text, "meta");
        if (meta.type != BasaltJson::Type::Object)
            throw std::runtime_error(path_ + ": the meta section is not an object");
        meta_json_ = meta;

        // The metadata the engine reads, as the GGUF reader would have it: arrays keep their count and
        // a sample of their first 64 values, as GgufFile does.  A version 1 pack's meta also carries
        // sampling, profile and hc8 records; they are the converter's, not the engine's, and are ignored.
        const BasaltJson& kv = meta.at("gguf_kv", "meta");
        if (kv.type != BasaltJson::Type::Object)
            throw std::runtime_error(path_ + ": the meta's gguf_kv is not an object");
        for (const auto& [key, value] : kv.members) {
            if (value.type == BasaltJson::Type::Null) continue;   // a key the source GGUF did not carry
            meta_.emplace(key, to_meta(value));
        }

        // The tensors: every non-expert tensor of the source GGUF, in the `gguf` section, each at a
        // multiple of 4 KiB within it.  The offsets here are from the start of the part holding the
        // section, so tensor_data() is that part's mapping plus the offset.
        const BasaltJson& tensors = meta.at("tensors", "meta");
        if (tensors.type != BasaltJson::Type::Object)
            throw std::runtime_error(path_ + ": the meta's tensors is not an object");
        const BasaltSection* gguf = section("gguf");
        if (!gguf) throw std::runtime_error(path_ + " has a tensor table but no gguf section");
        gguf_part_ = gguf->part;
        std::set<std::string> names;
        for (const auto& [name, v] : tensors.members) {
            if (!names.insert(name).second)
                throw std::runtime_error(path_ + ": the tensor '" + name + "' is listed twice");
            TensorInfo t;
            t.name = name;
            t.type = (uint32_t) v.at("type_id", name).as_int(name + ".type_id");
            for (const BasaltJson& dim : v.at("shape", name).as_array(name + ".shape"))
                t.shape.push_back((uint64_t) dim.as_int(name + ".shape"));
            const int64_t offset = v.at("offset", name).as_int(name + ".offset");
            const int64_t bytes = v.at("bytes", name).as_int(name + ".bytes");
            if (offset < 0 || bytes < 0)
                throw std::runtime_error(path_ + ": the tensor " + name + " has a negative offset or size");
            if ((uint64_t) offset % kBasaltTensorAlign != 0)
                throw std::runtime_error("the tensor " + name + " does not start on a 4 KiB boundary in the gguf section");
            if ((uint64_t) offset > gguf->size || (uint64_t) bytes > gguf->size - (uint64_t) offset)
                throw std::runtime_error("the tensor " + name + " does not fit the gguf section");
            t.offset = gguf->offset + (uint64_t) offset;
            t.part = gguf->part;
            if (tensor_payload_bytes(t) != (uint64_t) bytes) {
                std::string shp;
                for (size_t k = 0; k < t.shape.size(); ++k)
                    shp += (k ? ", " : "[") + std::to_string(t.shape[k]) + (k + 1 == t.shape.size() ? "]" : "");
                throw std::runtime_error("the tensor " + name + " " + shp + " is listed as " +
                                         std::to_string(bytes) + " bytes, its shape and type say " +
                                         std::to_string(tensor_payload_bytes(t)));
            }
            tensors_.push_back(std::move(t));
        }

        // A pack whose meta.tensors is thin keeps its dense tensors in `dense.index` instead (the NVFP4
        // packs do): one "name 0 kind offset stored 0 dst rows cols 8 0 32 ..." line per tensor, offsets
        // from the start of the `dense` section.  kind maps to the GGUF type the engine reads.
        if (has_section("dense.index") && tensors.members.size() < 64) parse_dense_index();
        // a pack's draft layer lives in mtp/dense with its own index; surface those tensors too so a
        // drafter loader can find them by name
        if (has_section("mtp/dense.index")) parse_mtp_index();
        // The NVFP4 packs keep their hyper-connection matrices, i8 projections and the output head in
        // hc_fp8 / dense_i8 / head_i8, each a meta record of offset and shape beside the section's bytes.
        if (meta.find("hc_fp8")) parse_i8_section("hc_fp8", 44);
        if (meta.find("dense_i8")) parse_i8_section("dense_i8", 24);
        if (meta.find("head_i8")) parse_head_i8();

        // The routed experts: the `experts` section and its layout, when the model has any.
        if (has_section("experts") != has_section("experts.layout"))
            throw std::runtime_error(path_ + ": the experts and experts.layout sections go together");
        if (has_section("experts.layout")) parse_experts();
    }

    // The `dense.index` of a pack whose meta.tensors is thin: "name 0 kind offset stored 0 dst rows cols
    // 8 0 32 ..." per tensor, offsets from the start of the `dense` section.  kind is the stored form.
    void parse_dense_index() {
        std::string text;
        read_section("dense.index", text);
        const BasaltSection* dense = section("dense");
        size_t pos = 0;
        auto line = [&]() {
            const size_t e = text.find('\n', pos);
            std::string s = text.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            pos = e == std::string::npos ? text.size() : e + 1;
            if (!s.empty() && s.back() == '\r') s.pop_back();
            return s;
        };
        while (pos < text.size()) {
            const std::string s = line();
            if (s.empty() || s[0] == '#') continue;
            std::vector<std::string> tok;
            size_t b = 0;
            while (b < s.size()) {
                const size_t e = s.find(' ', b);
                tok.push_back(s.substr(b, e == std::string::npos ? std::string::npos : e - b));
                if (e == std::string::npos) break;
                b = e + 1;
            }
            if (tok.size() < 12) continue;
            const std::string kind = tok[2];
            if (kind == "0") continue;   // served from the source, already in meta.tensors
            // the index's kind is the stored form: 2 F32, 4 BF16, 5 F16
            uint32_t type;
            if (kind == "2") type = 0;
            else if (kind == "4") type = 30;
            else if (kind == "5") type = 1;   // F16
            else throw std::runtime_error(path_ + ": dense.index kind '" + kind + "' is not one this engine can read");
            const uint64_t at = std::strtoull(tok[3].c_str(), nullptr, 10);
            const uint64_t ne0 = std::strtoull(tok[7].c_str(), nullptr, 10);
            const uint64_t ne1 = std::strtoull(tok[8].c_str(), nullptr, 10);
            TensorInfo t;
            t.name = tok[0];
            if (find(t.name)) continue;   // dense_i8 and hc_fp8 copy some of these; the first wins
            t.type = type;
            t.shape = {ne0, ne1 ? ne1 : 1};   // a norm is a column of one
            t.offset = dense->offset + at;
            t.part = dense->part;
            tensors_.push_back(std::move(t));
        }
    }

    // The draft layer's index (mtp/dense.index): "name kind rows cols offset bytes" per tensor, offsets
    // from the start of the mtp/dense section.  kind is the stored form (q8_0, bf16, f32).
    void parse_mtp_index() {
        std::string text;
        read_section("mtp/dense.index", text);
        const BasaltSection* sec = section("mtp/dense");
        if (!sec) return;
        size_t pos = 0;
        auto line = [&]() {
            const size_t e = text.find('\n', pos);
            std::string s = text.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            pos = e == std::string::npos ? text.size() : e + 1;
            if (!s.empty() && s.back() == '\r') s.pop_back();
            return s;
        };
        while (pos < text.size()) {
            const std::string s = line();
            if (s.empty() || s[0] == '#') continue;
            std::vector<std::string> tok;
            size_t b = 0;
            while (b < s.size()) {
                const size_t e = s.find(' ', b);
                tok.push_back(s.substr(b, e == std::string::npos ? std::string::npos : e - b));
                if (e == std::string::npos) break;
                b = e + 1;
            }
            if (tok.size() < 6) continue;
            uint32_t type;
            if (tok[1] == "q8_0") type = 8;
            else if (tok[1] == "bf16") type = 30;
            else if (tok[1] == "f32") type = 0;
            else continue;
            const uint64_t ne0 = std::strtoull(tok[2].c_str(), nullptr, 10);
            const uint64_t ne1 = std::strtoull(tok[3].c_str(), nullptr, 10);
            const uint64_t at = std::strtoull(tok[4].c_str(), nullptr, 10);
            TensorInfo t;
            t.name = tok[0];
            if (find(t.name)) continue;
            t.type = type;
            t.shape = {ne0, ne1 ? ne1 : 1};
            t.offset = sec->offset + at;
            t.part = sec->part;
            tensors_.push_back(std::move(t));
        }
    }

    // A meta record of offset-and-shape tensors beside a section (hc_fp8, dense_i8): each member is
    // {offset, in, out} or {offset, rows, cols}; the bytes live in the section of the same name.
    void parse_i8_section(const std::string& key, uint32_t type) {
        std::string text;
        if (!read_section("meta", text)) return;
        const BasaltJson meta = basalt_json_parse(text, "meta");
        const BasaltJson* rec = meta.find(key);
        if (!rec) return;
        const BasaltJson* ts = rec->find("tensors");
        if (!ts || ts->type != BasaltJson::Type::Object) return;
        const BasaltSection* sec = section(key);
        if (!sec) return;
        for (const auto& [name, v] : ts->members) {
            if (find(name)) continue;   // a name already in dense.index or meta.tensors wins
            TensorInfo t;
            t.name = name;
            t.type = type;
            // hc_fp8 records name the codes' offset "codes"; dense_i8's is "offset"
            const int64_t off = v.find("offset") ? v.at("offset", name).as_int(name + ".offset")
                                                 : v.at("codes", name).as_int(name + ".codes");
            if (v.find("rows")) {
                // hc_fp8 stores [rows, cols] but the engine reads the matrix as [cols, rows]
                t.shape = {(uint64_t) v.at("cols", name).as_int(name), (uint64_t) v.at("rows", name).as_int(name)};
            } else {
                // dense_i8 stores [out, in] but the engine reads the matrix as [in, out]
                t.shape = {(uint64_t) v.at("in", name).as_int(name), (uint64_t) v.at("out", name).as_int(name)};
            }
            t.offset = sec->offset + (uint64_t) off;
            t.part = sec->part;
            // one scale per output row beside the codes: hc_fp8's live at "scales", dense_i8's at
            // "scales_offset" (with an optional zero point)
            if (v.find("scales"))
                t.scales = sec->offset + (uint64_t) v.at("scales", name).as_int(name + ".scales");
            else if (v.find("scales_offset")) {
                t.scales = sec->offset + (uint64_t) v.at("scales_offset", name).as_int(name + ".scales_offset");
                if (v.find("scales_zero"))
                    t.scales_zero = (uint64_t) v.at("scales_zero", name).as_int(name + ".scales_zero");
            }
            tensors_.push_back(std::move(t));
        }
    }

    // head_i8: the output head as one int8 matrix for the whole section ("output.weight", [in, out] codes
    // with one FP32 scale per output row at scales_offset).  A pack with it has an untied lm_head.
    void parse_head_i8() {
        std::string text;
        if (!read_section("meta", text)) return;
        const BasaltJson meta = basalt_json_parse(text, "meta");
        const BasaltJson* rec = meta.find("head_i8");
        if (!rec) return;
        const BasaltSection* sec = section("head_i8");
        if (!sec || find("output.weight")) return;
        TensorInfo t;
        t.name = "output.weight";
        t.type = 24;
        t.shape = {(uint64_t) rec->at("in", "head_i8").as_int("head_i8.in"),
                   (uint64_t) rec->at("out", "head_i8").as_int("head_i8.out")};
        t.offset = sec->offset;
        t.part = sec->part;
        t.scales = sec->offset + (uint64_t) rec->at("scales_offset", "head_i8").as_int("head_i8.scales_offset");
        tensors_.push_back(std::move(t));
    }

    static MetaType elem_type(const BasaltJson& v) {
        switch (v.type) {
            case BasaltJson::Type::Bool: return MetaType::BOOL;
            case BasaltJson::Type::Int: return v.i < 0 ? MetaType::I64 : MetaType::U64;
            case BasaltJson::Type::Float: return MetaType::F64;
            case BasaltJson::Type::String: return MetaType::STRING;
            case BasaltJson::Type::Array: return MetaType::ARRAY;
            default: return MetaType::U32;
        }
    }

    MetaValue to_meta(const BasaltJson& v) const {
        MetaValue m;
        switch (v.type) {
            case BasaltJson::Type::String: m.type = MetaType::STRING; m.s = v.s; break;
            case BasaltJson::Type::Bool: m.type = MetaType::BOOL; m.u = v.b ? 1 : 0; break;
            case BasaltJson::Type::Int:
                m.type = v.i < 0 ? MetaType::I64 : MetaType::U64;
                m.u = (uint64_t) v.i;
                m.f = (double) v.i;   // the engine reads some keys as floats without asking their type
                break;
            case BasaltJson::Type::Float:
                m.type = MetaType::F64;
                m.f = v.d;
                // a float that is whole also answers as the integer a GGUF would have stored
                if (v.d >= -9.0e18 && v.d <= 9.0e18 && v.d == std::floor(v.d)) m.u = (uint64_t) (int64_t) v.d;
                break;
            case BasaltJson::Type::Array: {
                m.type = MetaType::ARRAY;
                m.count = v.items.size();
                if (!v.items.empty()) {
                    m.elem = elem_type(v.items[0]);
                    for (size_t k = 0; k < v.items.size() && k < 64; ++k) m.items.push_back(to_meta(v.items[k]));
                }
                break;
            }
            default: break;
        }
        return m;
    }

    // "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 256, total 21390950400)", then
    // one "layer gu_type d_type offset blob_bytes" line per layer.  v5 keeps an expert's gate and up
    // in one type; the offsets are from the start of the `experts` section.
    void parse_experts() {
        std::string text;
        read_section("experts.layout", text);
        const BasaltSection* experts = section("experts");
        size_t pos = 0;
        auto line = [&]() {
            const size_t e = text.find('\n', pos);
            std::string s = text.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            pos = e == std::string::npos ? text.size() : e + 1;
            if (!s.empty() && s.back() == '\r') s.pop_back();
            return s;
        };
        const std::string head = line();
        // the version, then the counts in the header line
        int version = 0;
        uint32_t n_expert = 0;
        uint64_t total = 0;
        {
            const size_t v = head.find(" v");
            if (v == std::string::npos) throw std::runtime_error(path_ + ": experts.layout has no version");
            version = std::atoi(head.c_str() + v + 2);
            if (version < 5 || version > 8)
                throw std::runtime_error(path_ + ": experts.layout v" + std::to_string(version) +
                                         ", this reader handles v5 to v8 packs");
            const size_t n = head.find("n_expert ");
            const size_t t = head.find("total ");
            if (n == std::string::npos || t == std::string::npos)
                throw std::runtime_error(path_ + ": experts.layout's header has no n_expert or total");
            n_expert = (uint32_t) std::strtoull(head.c_str() + n + 9, nullptr, 10);
            total = std::strtoull(head.c_str() + t + 6, nullptr, 10);   // 64-bit: a big pack's total passes 2^32
            if (n_expert == 0)
                throw std::runtime_error(path_ + ": experts.layout names no experts");
        }
        auto types_ok = [&](int layer, int gu, int d, int up) {
            int be = 0, bb = 0, de = 0, db = 0, ue = 0, ub = 0;
            if (!block_geometry((uint32_t) gu, be, bb) || !block_geometry((uint32_t) d, de, db) ||
                (up && !block_geometry((uint32_t) up, ue, ub)))
                throw std::runtime_error(path_ + ": layer " + std::to_string(layer) + "'s expert types " +
                                         std::to_string(gu) + "/" + std::to_string(d) +
                                         (up ? "/" + std::to_string(up) : std::string()) +
                                         " are not ones this engine can read");
        };
        uint64_t seen = 0, prev_end = 0, cur_off = 0;
        int prev_layer = -1;
        for (;;) {
            if (pos >= text.size()) break;
            const std::string s = line();
            if (s.empty()) continue;
            if (s[0] == '#') continue;
            if (version == 8 && s[0] == 'e') {
                // an expert's record: it belongs to the layer line just read, in order
                int layer = 0, expert = 0, gu = 0, d = 0, up = 0;
                unsigned long long blob = 0;
                if (std::sscanf(s.c_str(), "e %d %d %d %d %d %llu", &layer, &expert, &gu, &d, &up, &blob) != 6)
                    throw std::runtime_error(path_ + ": experts.layout line '" + s + "' is not an expert record");
                BasaltExpertLayer& e = experts_.back();
                if (layer != e.layer || expert != (int) e.ex_gu.size())
                    throw std::runtime_error(path_ + ": experts.layout's expert line '" + s +
                                             "' does not follow its layer in order");
                types_ok(layer, gu, d, up);
                e.ex_gu.push_back((uint32_t) gu);
                e.ex_d.push_back((uint32_t) d);
                e.ex_up.push_back((uint32_t) up);
                e.ex_blob.push_back(blob);
                e.ex_off.push_back(cur_off);
                cur_off += blob;
                prev_end = cur_off;
                seen += blob;
                continue;
            }
            int layer = 0, gu = 0, d = 0, up = 0;
            unsigned long long off = 0, blob = 0;
            const int cols = version >= 7 ? 6 : 5;
            if (std::sscanf(s.c_str(), "%d %d %d %llu %llu %d", &layer, &gu, &d, &off, &blob, &up) != cols)
                throw std::runtime_error(path_ + ": experts.layout line '" + s + "' is not " +
                                         std::to_string(cols) + " numbers");
            if (layer <= prev_layer)
                throw std::runtime_error(path_ + ": experts.layout's layers are not in order");
            prev_layer = layer;
            types_ok(layer, gu, d, version >= 7 ? up : 0);
            if (off < prev_end)
                throw std::runtime_error(path_ + ": layer " + std::to_string(layer) +
                                         "'s experts overlap the layer before");
            if (off > experts->size)
                throw std::runtime_error(path_ + ": layer " + std::to_string(layer) +
                                         "'s experts do not fit the experts section");
            BasaltExpertLayer e;
            e.layer = layer;
            e.gu_type = (uint32_t) gu;
            e.d_type = (uint32_t) d;
            e.up_type = version >= 7 ? (uint32_t) up : 0;
            e.part = experts->part;
            e.offset = experts->offset + off;
            e.blob_bytes = blob;   // v8: the widest expert's, the header's claim
            e.n_expert = n_expert;
            if (version == 8) {
                // the "e" lines that follow give each expert's own types and size, packed tight
                e.per_expert = true;
                experts_.push_back(e);
                cur_off = off;
                prev_end = off;
                continue;
            }
            const uint64_t layer_bytes = blob * n_expert;
            if (layer_bytes > experts->size - off)
                throw std::runtime_error(path_ + ": layer " + std::to_string(layer) +
                                         "'s experts do not fit the experts section");
            experts_.push_back(e);
            prev_end = off + layer_bytes;
            seen += layer_bytes;
        }
        if (seen != total)
            throw std::runtime_error(path_ + ": experts.layout's lines add up to " + std::to_string(seen) +
                                     " bytes, its header says " + std::to_string(total));
    }

    struct PartInfo {
        uint64_t bytes = 0;
        uint8_t pack_id[32] = {0};
    };

    std::string path_;
    uint32_t version_ = 0;
    uint32_t extra_parts_ = 0;
    uint8_t pack_id_[32] = {0};
    uint32_t gguf_part_ = 0;   // the part holding `gguf`, where every tensor is
    uint64_t total_size_ = 0;
    std::vector<std::string> part_paths_;
    std::vector<const uint8_t*> part_base_;
    std::vector<uint64_t> part_size_;
#ifdef _WIN32
    std::vector<void*> part_file_;
    std::vector<void*> part_map_;
#else
    std::vector<int> part_fd_;
#endif
    std::vector<PartInfo> part_info_;
    std::vector<BasaltSection> sections_;
    std::vector<TensorInfo> tensors_;
    std::map<std::string, MetaValue> meta_;
    BasaltJson meta_json_;   // the whole meta section, for the drafter/vision loaders
    std::vector<BasaltExpertLayer> experts_;
};

}  // namespace strata