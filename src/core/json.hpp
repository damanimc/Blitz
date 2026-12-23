#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <istream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace blitz::json {

struct Value;
using Array = std::vector<Value>;
using Object = std::vector<std::pair<std::string, Value>>;

struct Value {
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;
    Storage data{nullptr};

    Value() = default;
    Value(std::nullptr_t) : data(nullptr) {}
    Value(bool v) : data(v) {}
    template<class Integer, std::enable_if_t<std::is_integral_v<Integer> && !std::is_same_v<Integer, bool>, int> = 0>
    Value(Integer v) : data(static_cast<double>(v)) {}
    Value(float v) : data(static_cast<double>(v)) {}
    Value(double v) : data(v) {}
    Value(const char* v) : data(std::string(v ? v : "")) {}
    Value(std::string_view v) : data(std::string(v)) {}
    Value(std::string v) : data(std::move(v)) {}
    Value(Array v) : data(std::move(v)) {}
    Value(Object v) : data(std::move(v)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<Array>(data); }
    bool is_object() const { return std::holds_alternative<Object>(data); }

    bool as_bool() const {
        if (const auto* p = std::get_if<bool>(&data)) return *p;
        throw std::runtime_error("Expected JSON boolean");
    }
    bool as_bool_or(bool fallback) const {
        if (const auto* p = std::get_if<bool>(&data)) return *p;
        return fallback;
    }
    double as_number() const {
        if (const auto* p = std::get_if<double>(&data)) return *p;
        throw std::runtime_error("Expected JSON number");
    }
    double as_number_or(double fallback) const {
        if (const auto* p = std::get_if<double>(&data)) return *p;
        return fallback;
    }
    int as_int() const {
        const double v = as_number();
        if (!std::isfinite(v)) throw std::runtime_error("Nonfinite JSON integer");
        return static_cast<int>(std::llround(v));
    }
    int as_int_or(int fallback) const {
        if (const auto* p = std::get_if<double>(&data); p && std::isfinite(*p))
            return static_cast<int>(std::llround(*p));
        return fallback;
    }
    std::int64_t as_i64() const {
        if (const auto* s = std::get_if<std::string>(&data)) {
            std::int64_t out{};
            const auto [ptr, ec] = std::from_chars(s->data(), s->data() + s->size(), out);
            if (ec == std::errc{} && ptr == s->data() + s->size()) return out;
        }
        const double v = as_number();
        if (!std::isfinite(v)) throw std::runtime_error("Nonfinite JSON integer");
        return static_cast<std::int64_t>(std::llround(v));
    }
    std::uint64_t as_u64() const {
        if (const auto* s = std::get_if<std::string>(&data)) {
            std::uint64_t out{};
            const auto [ptr, ec] = std::from_chars(s->data(), s->data() + s->size(), out);
            if (ec == std::errc{} && ptr == s->data() + s->size()) return out;
        }
        const double v = as_number();
        if (!std::isfinite(v) || v < 0.0) throw std::runtime_error("Invalid unsigned JSON integer");
        return static_cast<std::uint64_t>(std::llround(v));
    }
    const std::string& as_string() const {
        if (const auto* p = std::get_if<std::string>(&data)) return *p;
        throw std::runtime_error("Expected JSON string");
    }
    std::string as_string_or(std::string fallback = {}) const {
        if (const auto* p = std::get_if<std::string>(&data)) return *p;
        return fallback;
    }
    const Array& as_array() const {
        if (const auto* p = std::get_if<Array>(&data)) return *p;
        throw std::runtime_error("Expected JSON array");
    }
    Array& as_array() {
        if (auto* p = std::get_if<Array>(&data)) return *p;
        throw std::runtime_error("Expected JSON array");
    }
    const Object& as_object() const {
        if (const auto* p = std::get_if<Object>(&data)) return *p;
        throw std::runtime_error("Expected JSON object");
    }
    Object& as_object() {
        if (auto* p = std::get_if<Object>(&data)) return *p;
        throw std::runtime_error("Expected JSON object");
    }

    const Value* find(std::string_view key) const {
        const auto* obj = std::get_if<Object>(&data);
        if (!obj) return nullptr;
        for (const auto& [k, v] : *obj)
            if (k == key) return &v;
        return nullptr;
    }
    bool contains(std::string_view key) const { return find(key) != nullptr; }

    const Value& at(std::string_view key) const {
        if (const auto* v = find(key)) return *v;
        throw std::runtime_error("Missing JSON key: " + std::string(key));
    }

    Value& operator[](std::string_view key) {
        if (!is_object()) data = Object{};
        auto& obj = std::get<Object>(data);
        for (auto& [k, v] : obj)
            if (k == key) return v;
        obj.emplace_back(std::string(key), Value{});
        return obj.back().second;
    }
};

namespace detail {

inline void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {
        if (text_.size() >= 3 &&
            static_cast<unsigned char>(text_[0]) == 0xEF &&
            static_cast<unsigned char>(text_[1]) == 0xBB &&
            static_cast<unsigned char>(text_[2]) == 0xBF)
            pos_ = 3;
    }

    Value parse_root() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        if (pos_ != text_.size())
            throw std::runtime_error("Unexpected trailing data in JSON");
        return v;
    }

private:
    std::string_view text_;
    std::size_t pos_ = 0;
    int depth_ = 0;

    void skip_ws() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    char peek() const {
        if (pos_ >= text_.size()) throw std::runtime_error("Unexpected end of JSON");
        return text_[pos_];
    }

    char get() {
        const char c = peek();
        ++pos_;
        return c;
    }

    std::uint32_t parse_hex4() {
        if (pos_ + 4 > text_.size()) throw std::runtime_error("Truncated JSON unicode escape");
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid JSON unicode escape");
        }
        return v;
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected JSON string");
        std::string out;
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u)
                throw std::runtime_error("Unescaped control character in JSON string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= text_.size()) throw std::runtime_error("Truncated JSON escape");
            const char esc = text_[pos_++];
            switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                std::uint32_t cp = parse_hex4();
                if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= text_.size() &&
                    text_[pos_] == '\\' && text_[pos_ + 1] == 'u') {
                    pos_ += 2;
                    const std::uint32_t low = parse_hex4();
                    if (low >= 0xDC00u && low <= 0xDFFFu)
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                }
                append_utf8(out, cp);
                break;
            }
            default:
                throw std::runtime_error("Invalid JSON escape sequence");
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    Value parse_number() {
        const std::size_t start = pos_;
        if (text_[pos_] == '-') ++pos_;
        if (pos_ >= text_.size()) throw std::runtime_error("Invalid JSON number");
        if (text_[pos_] == '0') {
            ++pos_;
        } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        } else {
            throw std::runtime_error("Invalid JSON number");
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9')
                throw std::runtime_error("Invalid JSON number fraction");
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9')
                throw std::runtime_error("Invalid JSON number exponent");
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
        }
        double value = 0.0;
        const auto token = text_.substr(start, pos_ - start);
        const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
        if (ec != std::errc{} || ptr != token.data() + token.size() || !std::isfinite(value))
            throw std::runtime_error("JSON number out of range");
        return Value(value);
    }

    Value parse_value() {
        if (++depth_ > 256) throw std::runtime_error("JSON nesting too deep");
        struct Guard { int& d; ~Guard() { --d; } } guard{depth_};
        const char c = peek();
        if (c == '"') return Value(parse_string());
        if (c == '{') {
            ++pos_;
            Object obj;
            skip_ws();
            if (peek() == '}') { ++pos_; return Value(std::move(obj)); }
            for (;;) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
                skip_ws();
                obj.emplace_back(std::move(key), parse_value());
                skip_ws();
                const char sep = get();
                if (sep == '}') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            return Value(std::move(obj));
        }
        if (c == '[') {
            ++pos_;
            Array arr;
            skip_ws();
            if (peek() == ']') { ++pos_; return Value(std::move(arr)); }
            for (;;) {
                skip_ws();
                arr.push_back(parse_value());
                skip_ws();
                const char sep = get();
                if (sep == ']') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            return Value(std::move(arr));
        }
        if (c == 't' && text_.substr(pos_, 4) == "true") { pos_ += 4; return Value(true); }
        if (c == 'f' && text_.substr(pos_, 5) == "false") { pos_ += 5; return Value(false); }
        if (c == 'n' && text_.substr(pos_, 4) == "null") { pos_ += 4; return Value(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error("Invalid JSON token");
    }
};

inline void write_escaped_string(std::ostream& out, std::string_view s) {
    out.put('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out.write("\\\"", 2); break;
        case '\\': out.write("\\\\", 2); break;
        case '\b': out.write("\\b", 2); break;
        case '\f': out.write("\\f", 2); break;
        case '\n': out.write("\\n", 2); break;
        case '\r': out.write("\\r", 2); break;
        case '\t': out.write("\\t", 2); break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out.write(buf, 6);
            } else {
                out.put(static_cast<char>(c));
            }
            break;
        }
    }
    out.put('"');
}

inline void write_indent(std::ostream& out, int spaces) {
    for (int i = 0; i < spaces; ++i) out.put(' ');
}

inline bool is_scalar_array(const Array& arr) {
    if (arr.size() > 16) return false;
    for (const auto& elem : arr)
        if (elem.is_array() || elem.is_object()) return false;
    return true;
}

inline void dump_impl(std::ostream& out, const Value& v, int indent, int level) {
    if (v.is_null()) {
        out.write("null", 4);
    } else if (v.is_bool()) {
        if (v.as_bool()) out.write("true", 4);
        else out.write("false", 5);
    } else if (v.is_number()) {
        const double num = v.as_number();
        if (!std::isfinite(num)) throw std::runtime_error("Cannot serialize nonfinite JSON number");
        char buf[64];
        const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), num);
        if (ec != std::errc{}) throw std::runtime_error("Failed to format JSON number");
        out.write(buf, ptr - buf);
    } else if (v.is_string()) {
        write_escaped_string(out, v.as_string());
    } else if (v.is_array()) {
        const auto& arr = v.as_array();
        if (arr.empty()) { out.write("[]", 2); return; }
        const bool compact = indent <= 0 || is_scalar_array(arr);
        out.put('[');
        for (std::size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.write(compact ? (indent > 0 ? ", " : ",") : ",", compact && indent > 0 ? 2 : 1);
            if (!compact) {
                out.put('\n');
                write_indent(out, (level + 1) * indent);
            }
            dump_impl(out, arr[i], indent, level + 1);
        }
        if (!compact) {
            out.put('\n');
            write_indent(out, level * indent);
        }
        out.put(']');
    } else if (v.is_object()) {
        const auto& obj = v.as_object();
        if (obj.empty()) { out.write("{}", 2); return; }
        out.put('{');
        for (std::size_t i = 0; i < obj.size(); ++i) {
            if (i > 0) out.put(',');
            if (indent > 0) {
                out.put('\n');
                write_indent(out, (level + 1) * indent);
            }
            write_escaped_string(out, obj[i].first);
            out.write(indent > 0 ? ": " : ":", indent > 0 ? 2 : 1);
            dump_impl(out, obj[i].second, indent, level + 1);
        }
        if (indent > 0) {
            out.put('\n');
            write_indent(out, level * indent);
        }
        out.put('}');
    }
}

} // namespace detail

inline Value parse(std::string_view text) {
    return detail::Parser(text).parse_root();
}

// Reads a JSON document from a stream up to EOF or a '\0' binary-payload delimiter.
// If has_binary_payload is non-null, sets *has_binary_payload = true when stopped at '\0',
// leaving the stream positioned at the first byte of the binary payload.
inline Value parse_stream(std::istream& in, bool* has_binary_payload = nullptr) {
    if (has_binary_payload) *has_binary_payload = false;
    const auto saved_exceptions = in.exceptions();
    in.exceptions(std::ios::goodbit);
    struct RestoreExceptions {
        std::istream& stream;
        std::ios::iostate mask;
        ~RestoreExceptions() {
            stream.clear(stream.rdstate() & ~std::ios::failbit & ~std::ios::eofbit);
            stream.exceptions(mask);
        }
    } guard{in, saved_exceptions};

    std::string header;
    char chunk[4096];
    while (in.good()) {
        in.read(chunk, sizeof(chunk));
        const auto got = static_cast<std::size_t>(in.gcount());
        if (got == 0) break;
        for (std::size_t i = 0; i < got; ++i) {
            if (chunk[i] == '\0') {
                header.append(chunk, i);
                in.clear();
                in.seekg(-static_cast<std::streamoff>(got - i - 1), std::ios::cur);
                if (has_binary_payload) *has_binary_payload = true;
                return parse(header);
            }
        }
        header.append(chunk, got);
    }
    return parse(header);
}

inline bool starts_with_json(std::istream& in) {
    const auto saved_exceptions = in.exceptions();
    in.exceptions(std::ios::goodbit);
    const auto pos = in.tellg();
    unsigned char b0 = 0;
    while (in.good()) {
        const int ch = in.peek();
        if (ch == std::char_traits<char>::eof()) break;
        b0 = static_cast<unsigned char>(ch);
        if (b0 == 0xEF) {
            char bom[3]{};
            in.read(bom, 3);
            continue;
        }
        if (b0 == ' ' || b0 == '\t' || b0 == '\r' || b0 == '\n') {
            in.get();
            continue;
        }
        break;
    }
    in.clear();
    in.seekg(pos);
    in.exceptions(saved_exceptions);
    return b0 == '{' || b0 == '[';
}

inline void dump(std::ostream& out, const Value& v, int indent = 2) {
    detail::dump_impl(out, v, indent, 0);
}

inline std::string dumps(const Value& v, int indent = 2) {
    std::ostringstream out;
    dump(out, v, indent);
    return out.str();
}

} // namespace blitz::json
