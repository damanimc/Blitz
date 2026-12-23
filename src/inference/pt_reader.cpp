#include "inference/pt_reader.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <variant>

namespace blitz::inference {

namespace {

inline std::uint16_t rd_u16(const std::uint8_t* p) {
    return std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8);
}

inline std::uint32_t rd_u32(const std::uint8_t* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
           (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

inline std::uint64_t rd_u64(const std::uint8_t* p) {
    return std::uint64_t(rd_u32(p)) | (std::uint64_t(rd_u32(p + 4)) << 32);
}

struct ZipEntry {
    std::uint64_t data_offset{};
    std::uint64_t size{};
    std::uint16_t method{};
};

// Minimal ZIP Central Directory reader (supports ZIP32 & ZIP64 stored entries used by PyTorch .pt files).
std::unordered_map<std::string, ZipEntry> parse_zip_directory(std::ifstream& file, std::uint64_t file_size) {
    // Locate EOCD signature (PK\x05\x06) within last 66 KiB.
    const std::size_t tail_len = std::size_t(std::min<std::uint64_t>(file_size, 65560));
    std::vector<std::uint8_t> tail(tail_len);
    file.seekg(std::streamoff(file_size - tail_len), std::ios::beg);
    file.read(reinterpret_cast<char*>(tail.data()), std::streamsize(tail_len));

    std::int64_t eocd_pos = -1;
    for (std::int64_t i = std::int64_t(tail_len) - 22; i >= 0; --i) {
        if (tail[i] == 0x50 && tail[i + 1] == 0x4B && tail[i + 2] == 0x05 && tail[i + 3] == 0x06) {
            eocd_pos = i;
            break;
        }
    }
    if (eocd_pos < 0)
        throw std::runtime_error("Not a valid ZIP/.pt archive (missing EOCD)");

    std::uint64_t cd_entries = rd_u16(&tail[eocd_pos + 10]);
    std::uint64_t cd_size = rd_u32(&tail[eocd_pos + 12]);
    std::uint64_t cd_offset = rd_u32(&tail[eocd_pos + 16]);

    // Check ZIP64 EOCD locator right before EOCD (PK\x06\x07).
    if (eocd_pos >= 20 &&
        tail[eocd_pos - 20] == 0x50 && tail[eocd_pos - 19] == 0x4B &&
        tail[eocd_pos - 18] == 0x06 && tail[eocd_pos - 17] == 0x07) {
        const std::uint64_t z64_offset = rd_u64(&tail[eocd_pos - 12]);
        std::uint8_t z64[56]{};
        file.seekg(std::streamoff(z64_offset), std::ios::beg);
        file.read(reinterpret_cast<char*>(z64), 56);
        if (z64[0] == 0x50 && z64[1] == 0x4B && z64[2] == 0x06 && z64[3] == 0x06) {
            cd_entries = rd_u64(&z64[32]);
            cd_size = rd_u64(&z64[40]);
            cd_offset = rd_u64(&z64[48]);
        }
    }

    const std::size_t cd_len = std::size_t(cd_size);
    std::vector<std::uint8_t> cd(cd_len);
    file.seekg(std::streamoff(cd_offset), std::ios::beg);
    file.read(reinterpret_cast<char*>(cd.data()), std::streamsize(cd_size));

    std::unordered_map<std::string, ZipEntry> entries;
    entries.reserve(std::size_t(cd_entries));

    std::size_t pos = 0;
    for (std::uint64_t i = 0; i < cd_entries && pos + 46 <= cd.size(); ++i) {
        if (cd[pos] != 0x50 || cd[pos + 1] != 0x4B || cd[pos + 2] != 0x01 || cd[pos + 3] != 0x02)
            break;
        const std::uint16_t method = rd_u16(&cd[pos + 10]);
        std::uint64_t uncomp_size = rd_u32(&cd[pos + 24]);
        const std::uint16_t name_len = rd_u16(&cd[pos + 28]);
        const std::uint16_t extra_len = rd_u16(&cd[pos + 30]);
        const std::uint16_t comment_len = rd_u16(&cd[pos + 32]);
        std::uint64_t local_off = rd_u32(&cd[pos + 42]);

        const std::string name(reinterpret_cast<const char*>(&cd[pos + 46]), name_len);

        // Parse ZIP64 extra field (header ID 0x0001) if needed.
        std::size_t ex = pos + 46 + name_len;
        const std::size_t ex_end = ex + extra_len;
        while (ex + 4 <= ex_end && ex + 4 <= cd.size()) {
            const std::uint16_t hid = rd_u16(&cd[ex]);
            const std::uint16_t hsz = rd_u16(&cd[ex + 2]);
            ex += 4;
            if (hid == 0x0001 && ex + hsz <= cd.size()) {
                std::size_t p = ex;
                if (uncomp_size == 0xFFFFFFFFu && p + 8 <= ex + hsz) { uncomp_size = rd_u64(&cd[p]); p += 8; }
                if (rd_u32(&cd[pos + 20]) == 0xFFFFFFFFu && p + 8 <= ex + hsz) { p += 8; }
                if (local_off == 0xFFFFFFFFu && p + 8 <= ex + hsz) { local_off = rd_u64(&cd[p]); p += 8; }
            }
            ex += hsz;
        }

        // Read local file header (30 bytes) to find exact payload start offset.
        std::uint8_t lfh[30]{};
        file.seekg(std::streamoff(local_off), std::ios::beg);
        file.read(reinterpret_cast<char*>(lfh), 30);
        const std::uint16_t l_name = rd_u16(&lfh[26]);
        const std::uint16_t l_extra = rd_u16(&lfh[28]);

        ZipEntry ze;
        ze.data_offset = local_off + 30 + l_name + l_extra;
        ze.size = uncomp_size;
        ze.method = method;
        entries.emplace(name, ze);

        pos += 46 + name_len + extra_len + comment_len;
    }
    return entries;
}

// Safe, non-executing PyTorch protocol-2 pickle value representation.
struct PklVal;
using PklPtr = std::shared_ptr<PklVal>;

struct PklStorage {
    std::string storage_type;
    std::string key;
    std::int64_t numel{};
};

struct PklTensor {
    PklStorage storage;
    std::int64_t offset{};
    std::vector<int64_t> shape;
};

struct PklVal {
    enum class Kind { None, Bool, Int, Str, Tuple, Dict, Global, Storage, Tensor, Mark };
    Kind kind{Kind::None};
    bool b{};
    std::int64_t i{};
    std::string s;
    std::vector<PklPtr> list;
    std::vector<std::pair<PklPtr, PklPtr>> dict;
    PklStorage storage;
    PklTensor tensor;

    static PklPtr make(Kind k) {
        auto p = std::make_shared<PklVal>();
        p->kind = k;
        return p;
    }
};

PtDtype dtype_from_storage(const std::string& s) {
    if (s.find("BFloat16") != std::string::npos) return PtDtype::BFloat16;
    if (s.find("Half") != std::string::npos) return PtDtype::Float16;
    if (s.find("Float") != std::string::npos) return PtDtype::Float32;
    if (s.find("Long") != std::string::npos) return PtDtype::Int64;
    if (s.find("Int") != std::string::npos) return PtDtype::Int32;
    if (s.find("Byte") != std::string::npos) return PtDtype::UInt8;
    return PtDtype::Float32;
}

std::size_t elem_size(PtDtype dt) {
    switch (dt) {
        case PtDtype::Float32: return 4;
        case PtDtype::BFloat16: return 2;
        case PtDtype::Float16: return 2;
        case PtDtype::Int64: return 8;
        case PtDtype::Int32: return 4;
        case PtDtype::UInt8: return 1;
    }
    return 4;
}

PklPtr parse_pickle(const std::vector<std::uint8_t>& buf) {
    std::vector<PklPtr> stack;
    std::unordered_map<std::uint32_t, PklPtr> memo;
    std::size_t pos = 0;

    auto read_line = [&]() -> std::string {
        const std::size_t start = pos;
        while (pos < buf.size() && buf[pos] != '\n') ++pos;
        std::string line(reinterpret_cast<const char*>(&buf[start]), pos - start);
        if (pos < buf.size()) ++pos;
        return line;
    };

    auto pop = [&]() -> PklPtr {
        if (stack.empty()) throw std::runtime_error("Pickle stack underflow");
        auto v = std::move(stack.back());
        stack.pop_back();
        return v;
    };

    auto pop_to_mark = [&]() -> std::vector<PklPtr> {
        std::vector<PklPtr> items;
        while (!stack.empty()) {
            auto v = pop();
            if (v->kind == PklVal::Kind::Mark) break;
            items.push_back(std::move(v));
        }
        std::reverse(items.begin(), items.end());
        return items;
    };

    while (pos < buf.size()) {
        const std::uint8_t op = buf[pos++];
        switch (op) {
            case 0x80: // PROTO
                ++pos;
                break;
            case 0x95: // FRAME (proto 4)
                pos += 8;
                break;
            case '(': // MARK
                stack.push_back(PklVal::make(PklVal::Kind::Mark));
                break;
            case '}': // EMPTY_DICT
                stack.push_back(PklVal::make(PklVal::Kind::Dict));
                break;
            case ']': // EMPTY_LIST
            case ')': // EMPTY_TUPLE
                stack.push_back(PklVal::make(PklVal::Kind::Tuple));
                break;
            case 'N': // NONE
                stack.push_back(PklVal::make(PklVal::Kind::None));
                break;
            case 0x88: { // NEWTRUE
                auto v = PklVal::make(PklVal::Kind::Bool); v->b = true; stack.push_back(v); break;
            }
            case 0x89: { // NEWFALSE
                auto v = PklVal::make(PklVal::Kind::Bool); v->b = false; stack.push_back(v); break;
            }
            case 'K': { // BININT1
                auto v = PklVal::make(PklVal::Kind::Int); v->i = buf[pos++]; stack.push_back(v); break;
            }
            case 'M': { // BININT2
                auto v = PklVal::make(PklVal::Kind::Int); v->i = rd_u16(&buf[pos]); pos += 2; stack.push_back(v); break;
            }
            case 'J': { // BININT
                auto v = PklVal::make(PklVal::Kind::Int);
                v->i = std::int32_t(rd_u32(&buf[pos])); pos += 4;
                stack.push_back(v);
                break;
            }
            case 'X': { // BINUNICODE
                const std::uint32_t n = rd_u32(&buf[pos]); pos += 4;
                auto v = PklVal::make(PklVal::Kind::Str);
                v->s.assign(reinterpret_cast<const char*>(&buf[pos]), n);
                pos += n;
                stack.push_back(v);
                break;
            }
            case 0x8C: { // SHORT_BINUNICODE
                const std::uint8_t n = buf[pos++];
                auto v = PklVal::make(PklVal::Kind::Str);
                v->s.assign(reinterpret_cast<const char*>(&buf[pos]), n);
                pos += n;
                stack.push_back(v);
                break;
            }
            case 'c': { // GLOBAL
                const std::string mod = read_line();
                const std::string name = read_line();
                auto v = PklVal::make(PklVal::Kind::Global);
                v->s = mod + "." + name;
                stack.push_back(v);
                break;
            }
            case 0x93: { // STACK_GLOBAL
                auto name = pop();
                auto mod = pop();
                auto v = PklVal::make(PklVal::Kind::Global);
                v->s = mod->s + "." + name->s;
                stack.push_back(v);
                break;
            }
            case 'q': { // BINPUT
                const std::uint32_t id = buf[pos++];
                memo[id] = stack.back();
                break;
            }
            case 'r': { // LONG_BINPUT
                const std::uint32_t id = rd_u32(&buf[pos]); pos += 4;
                memo[id] = stack.back();
                break;
            }
            case 0x94: { // MEMOIZE
                const std::uint32_t id = std::uint32_t(memo.size());
                memo[id] = stack.back();
                break;
            }
            case 'h': { // BINGET
                const std::uint32_t id = buf[pos++];
                stack.push_back(memo.at(id));
                break;
            }
            case 'j': { // LONG_BINGET
                const std::uint32_t id = rd_u32(&buf[pos]); pos += 4;
                stack.push_back(memo.at(id));
                break;
            }
            case 't': { // TUPLE
                auto v = PklVal::make(PklVal::Kind::Tuple);
                v->list = pop_to_mark();
                stack.push_back(v);
                break;
            }
            case 0x85: { // TUPLE1
                auto a = pop();
                auto v = PklVal::make(PklVal::Kind::Tuple);
                v->list = {std::move(a)};
                stack.push_back(v);
                break;
            }
            case 0x86: { // TUPLE2
                auto b = pop(); auto a = pop();
                auto v = PklVal::make(PklVal::Kind::Tuple);
                v->list = {std::move(a), std::move(b)};
                stack.push_back(v);
                break;
            }
            case 0x87: { // TUPLE3
                auto c = pop(); auto b = pop(); auto a = pop();
                auto v = PklVal::make(PklVal::Kind::Tuple);
                v->list = {std::move(a), std::move(b), std::move(c)};
                stack.push_back(v);
                break;
            }
            case 'Q': { // BINPERSID: ('storage', storage_type, key, location, numel)
                auto pid = pop();
                auto v = PklVal::make(PklVal::Kind::Storage);
                if (pid->kind == PklVal::Kind::Tuple && pid->list.size() >= 5) {
                    v->storage.storage_type = pid->list[1]->s;
                    v->storage.key = pid->list[2]->s;
                    v->storage.numel = pid->list[4]->i;
                }
                stack.push_back(v);
                break;
            }
            case 'R': { // REDUCE: fn(args_tuple)
                auto args = pop();
                auto fn = pop();
                if (fn->s.find("_rebuild_tensor_v2") != std::string::npos && args->list.size() >= 3) {
                    auto t = PklVal::make(PklVal::Kind::Tensor);
                    t->tensor.storage = args->list[0]->storage;
                    t->tensor.offset = args->list[1]->i;
                    for (const auto& d : args->list[2]->list)
                        t->tensor.shape.push_back(d->i);
                    stack.push_back(t);
                } else {
                    // OrderedDict() or other benign metadata constructors.
                    stack.push_back(PklVal::make(PklVal::Kind::Dict));
                }
                break;
            }
            case 'u': { // SETITEMS
                auto items = pop_to_mark();
                auto& dict = stack.back();
                for (std::size_t i = 0; i + 1 < items.size(); i += 2)
                    dict->dict.emplace_back(std::move(items[i]), std::move(items[i + 1]));
                break;
            }
            case 's': { // SETITEM
                auto val = pop();
                auto key = pop();
                stack.back()->dict.emplace_back(std::move(key), std::move(val));
                break;
            }
            case '.': // STOP
                return stack.empty() ? PklVal::make(PklVal::Kind::None) : stack.back();
            default:
                throw std::runtime_error("Unsupported pickle opcode: 0x" + std::to_string(int(op)));
        }
    }
    return stack.empty() ? PklVal::make(PklVal::Kind::None) : stack.back();
}

float fp16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float f = float(mant) / 1024.0f * (1.0f / 16384.0f);
            return (sign ? -f : f);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

} // namespace

bool PtArchive::open(const std::filesystem::path& pt_path) {
    tensors_.clear();
    path_ = pt_path;
    std::ifstream file(pt_path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const std::uint64_t file_size = std::uint64_t(file.tellg());
    if (file_size < 64) return false;

    const auto entries = parse_zip_directory(file, file_size);

    // Find `<prefix>/data.pkl`
    std::string pkl_name;
    std::string prefix;
    for (const auto& [name, _] : entries) {
        if (name.size() >= 8 && name.substr(name.size() - 8) == "data.pkl") {
            pkl_name = name;
            prefix = name.substr(0, name.size() - 8);
            break;
        }
    }
    if (pkl_name.empty()) return false;
    const auto& pkl_entry = entries.at(pkl_name);
    if (pkl_entry.method != 0)
        throw std::runtime_error("Compressed .pt archives are not supported (expected ZIP_STORED)");

    const std::size_t pkl_len = std::size_t(pkl_entry.size);
    std::vector<std::uint8_t> pkl_bytes(pkl_len);
    file.seekg(std::streamoff(pkl_entry.data_offset), std::ios::beg);
    file.read(reinterpret_cast<char*>(pkl_bytes.data()), std::streamsize(pkl_entry.size));

    auto root = parse_pickle(pkl_bytes);
    if (!root || root->kind != PklVal::Kind::Dict)
        return false;

    for (const auto& [k, v] : root->dict) {
        if (!k || k->kind != PklVal::Kind::Str || !v || v->kind != PklVal::Kind::Tensor)
            continue;
        const std::string data_entry_name = prefix + "data/" + v->tensor.storage.key;
        auto it = entries.find(data_entry_name);
        if (it == entries.end() || it->second.method != 0)
            continue;

        PtTensorInfo info;
        info.name = k->s;
        info.storage_key = v->tensor.storage.key;
        info.dtype = dtype_from_storage(v->tensor.storage.storage_type);
        info.storage_offset_elems = std::uint64_t(std::max<int64_t>(0, v->tensor.offset));
        info.shape = v->tensor.shape;
        std::uint64_t numel = 1;
        for (int64_t d : info.shape) numel *= std::uint64_t(d);
        const std::size_t esz = elem_size(info.dtype);
        info.file_data_offset = it->second.data_offset + info.storage_offset_elems * esz;
        info.file_data_bytes = numel * esz;
        tensors_.emplace(info.name, std::move(info));
    }
    return !tensors_.empty();
}

bool PtArchive::contains(const std::string& key) const {
    return tensors_.find(key) != tensors_.end();
}

const PtTensorInfo* PtArchive::find(const std::string& key) const {
    auto it = tensors_.find(key);
    return it == tensors_.end() ? nullptr : &it->second;
}

std::vector<std::uint8_t> PtArchive::read_as_f32_bytes(const std::string& key) const {
    const auto* info = find(key);
    if (!info) throw std::runtime_error("Missing tensor in .pt archive: " + key);

    std::ifstream file(path_, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open .pt archive: " + path_.string());
    file.seekg(std::streamoff(info->file_data_offset), std::ios::beg);

    if (info->dtype == PtDtype::Float32) {
        const std::size_t byte_len = std::size_t(info->file_data_bytes);
    std::vector<std::uint8_t> out(byte_len);
        file.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size()));
        return out;
    }
    if (info->dtype == PtDtype::BFloat16) {
        const std::size_t n = std::size_t(info->file_data_bytes / 2);
        std::vector<std::uint16_t> raw(n);
        file.read(reinterpret_cast<char*>(raw.data()), std::streamsize(n * 2));
        std::vector<std::uint8_t> out(n * 4);
        auto* dst = reinterpret_cast<std::uint32_t*>(out.data());
        for (std::size_t i = 0; i < n; ++i)
            dst[i] = std::uint32_t(raw[i]) << 16;
        return out;
    }
    if (info->dtype == PtDtype::Float16) {
        const std::size_t n = std::size_t(info->file_data_bytes / 2);
        std::vector<std::uint16_t> raw(n);
        file.read(reinterpret_cast<char*>(raw.data()), std::streamsize(n * 2));
        std::vector<std::uint8_t> out(n * 4);
        auto* dst = reinterpret_cast<float*>(out.data());
        for (std::size_t i = 0; i < n; ++i)
            dst[i] = fp16_bits_to_f32(raw[i]);
        return out;
    }
    throw std::runtime_error("Unsupported dtype for f32 conversion: " + key);
}

std::vector<std::uint8_t> PtArchive::read_as_i64_bytes(const std::string& key) const {
    const auto* info = find(key);
    if (!info) throw std::runtime_error("Missing tensor in .pt archive: " + key);
    std::ifstream file(path_, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open .pt archive: " + path_.string());
    file.seekg(std::streamoff(info->file_data_offset), std::ios::beg);
    const std::size_t byte_len = std::size_t(info->file_data_bytes);
    std::vector<std::uint8_t> out(byte_len);
    file.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size()));
    return out;
}

} // namespace blitz::inference
