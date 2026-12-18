#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common.h"

namespace carbon {

namespace {

// Deepest nesting of arrays/objects we accept before refusing the input.
// Protects against stack overflow on hostile input like "[[[[[[...".
constexpr size_t kMaxDepth = 512;

// U+FFFD, substituted for lone/broken UTF-16 surrogates in \u escapes.
constexpr uint32_t kReplacementChar = 0xFFFD;

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// strtod honours the C locale's decimal separator, so under e.g. nb_NO it
// would stop at the '.' in "1.5". Swap '.' for whatever the locale expects.
double parse_double(std::string_view s) {
    std::string buf(s);
    const char* dp = std::localeconv()->decimal_point;
    if (dp != nullptr && !(dp[0] == '.' && dp[1] == '\0')) {
        size_t dot = buf.find('.');
        if (dot != std::string::npos) buf.replace(dot, 1, dp);
    }
    return std::strtod(buf.c_str(), nullptr);
}

// Saturating double -> int64 conversion; a plain cast is UB when the value
// is out of range or NaN.
int64_t double_to_int64(double d) {
    if (std::isnan(d)) return 0;
    if (d >= 9223372036854775808.0) return INT64_MAX;  // 2^63
    if (d < -9223372036854775808.0) return INT64_MIN;  // -2^63
    return static_cast<int64_t>(d);
}

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : src_(s) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != src_.size()) fail("Unexpected trailing characters after JSON value");
        return v;
    }

private:
    std::string_view src_;
    size_t pos_ = 0;
    size_t depth_ = 0;

    struct DepthGuard {
        JsonParser& p;
        explicit DepthGuard(JsonParser& parser) : p(parser) {
            if (++p.depth_ > kMaxDepth) p.fail("JSON nested too deeply");
        }
        ~DepthGuard() { --p.depth_; }
        DepthGuard(const DepthGuard&) = delete;
        DepthGuard& operator=(const DepthGuard&) = delete;
    };

    [[noreturn]] void fail(const std::string& msg, size_t at) const {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(at) + ": " + msg);
    }
    [[noreturn]] void fail(const std::string& msg) const { fail(msg, pos_); }

    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const { return pos_ < src_.size() ? src_[pos_] : '\0'; }

    void expect(char want, const char* msg) {
        if (pos_ >= src_.size() || src_[pos_] != want) fail(msg);
        ++pos_;
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) fail("Truncated \\u escape");
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("Invalid hex digit in \\u escape");
            ++pos_;
        }
        return val;
    }

    // Called with pos_ just past "\u". Combines surrogate pairs; a lone or
    // mismatched surrogate becomes U+FFFD without consuming what follows it.
    uint32_t parse_unicode_escape() {
        uint32_t cp = parse_hex4();
        if (cp >= 0xDC00 && cp <= 0xDFFF) return kReplacementChar;  // lone low surrogate
        if (cp < 0xD800 || cp > 0xDBFF) return cp;                  // not a surrogate

        if (pos_ + 6 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
            return kReplacementChar;  // high surrogate with no following \u
        }
        size_t save = pos_;
        pos_ += 2;
        uint32_t low = parse_hex4();
        if (low < 0xDC00 || low > 0xDFFF) {
            pos_ = save;  // leave the second escape to be decoded on its own
            return kReplacementChar;
        }
        return 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
    }

    std::string parse_string_raw() {
        expect('"', "Expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            // Copy the run of ordinary characters in one go.
            size_t run = pos_;
            while (run < src_.size()) {
                unsigned char c = static_cast<unsigned char>(src_[run]);
                if (c == '"' || c == '\\' || c < 0x20) break;
                ++run;
            }
            out.append(src_.data() + pos_, run - pos_);
            pos_ = run;
            if (pos_ >= src_.size()) break;

            size_t at = pos_;
            unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return out;
            if (c < 0x20) fail("Unescaped control character in string", at);

            // c == '\\'
            if (pos_ >= src_.size()) break;
            char e = src_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': append_utf8(out, parse_unicode_escape()); break;
                default: fail("Invalid escape sequence in string", at);
            }
        }
        fail("Unterminated string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        bool is_float = false;

        if (peek() == '-') ++pos_;
        if (peek() == '0') {
            ++pos_;
            if (is_digit(peek())) fail("Leading zeros are not allowed in numbers");
        } else if (is_digit(peek())) {
            while (is_digit(peek())) ++pos_;
        } else {
            fail("Expected digit in number");
        }
        if (peek() == '.') {
            is_float = true;
            ++pos_;
            if (!is_digit(peek())) fail("Expected digit after decimal point");
            while (is_digit(peek())) ++pos_;
        }
        if (peek() == 'e' || peek() == 'E') {
            is_float = true;
            ++pos_;
            if (peek() == '+' || peek() == '-') ++pos_;
            if (!is_digit(peek())) fail("Expected digit in exponent");
            while (is_digit(peek())) ++pos_;
        }

        std::string_view num = src_.substr(start, pos_ - start);
        JsonValue v;
        v.type = JsonValue::NUMBER;
        if (!is_float) {
            int64_t iv = 0;
            const char* last = num.data() + num.size();
            auto [p, ec] = std::from_chars(num.data(), last, iv);
            if (ec == std::errc() && p == last) {
                v.is_int = true;
                v.i_val = iv;
                v.n_val = static_cast<double>(iv);
                return v;
            }
            // Integer too large for int64: fall through and store as double.
        }
        v.is_int = false;
        v.n_val = parse_double(num);
        v.i_val = double_to_int64(v.n_val);
        return v;
    }

    bool consume_literal(std::string_view lit) {
        if (src_.substr(pos_, lit.size()) != lit) return false;
        pos_ += lit.size();
        return true;
    }

    JsonValue parse_value() {
        skip_ws();
        if (pos_ >= src_.size()) fail("Unexpected end of input");
        char c = src_[pos_];

        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::STRING;
            v.s_val = parse_string_raw();
            return v;
        }
        if (c == '{') {
            DepthGuard guard(*this);
            ++pos_;
            JsonValue v;
            v.type = JsonValue::OBJECT;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return v;
            }
            while (true) {
                skip_ws();
                std::string key = parse_string_raw();
                skip_ws();
                expect(':', "Expected ':' in object");
                // Note: on duplicate keys the first value wins (emplace doesn't overwrite).
                v.obj_val.emplace(std::move(key), parse_value());
                skip_ws();
                if (peek() == '}') {
                    ++pos_;
                    break;
                }
                expect(',', "Expected ',' or '}' in object");
            }
            return v;
        }
        if (c == '[') {
            DepthGuard guard(*this);
            ++pos_;
            JsonValue v;
            v.type = JsonValue::ARRAY;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return v;
            }
            while (true) {
                v.arr_val.push_back(parse_value());
                skip_ws();
                if (peek() == ']') {
                    ++pos_;
                    break;
                }
                expect(',', "Expected ',' or ']' in array");
            }
            return v;
        }
        if (consume_literal("true")) {
            JsonValue v;
            v.type = JsonValue::BOOL;
            v.b_val = true;
            return v;
        }
        if (consume_literal("false")) {
            JsonValue v;
            v.type = JsonValue::BOOL;
            v.b_val = false;
            return v;
        }
        if (consume_literal("null")) {
            return JsonValue{};
        }
        if (c == '-' || is_digit(c)) {
            return parse_number();
        }

        unsigned char uc = static_cast<unsigned char>(c);
        if (uc < 0x20 || uc >= 0x7F) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "0x%02X", static_cast<unsigned>(uc));
            fail(std::string("Unexpected byte ") + buf);
        }
        fail(std::string("Unexpected character '") + c + "'");
    }
};

}  // namespace

JsonValue parse_json(std::string_view src) {
    JsonParser p(src);
    return p.parse();
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

}  // namespace carbon
