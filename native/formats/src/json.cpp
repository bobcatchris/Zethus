#include "zethus/formats/json.hpp"

#include <charconv>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <utility>

#include "zethus/formats/utf8.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::json {

// ------------------------------------------------------------------------------------------ Value

Value Value::make_bool(bool b) {
  Value v;
  v.v_ = b;
  return v;
}
Value Value::make_number(Number n) {
  Value v;
  v.v_ = std::move(n);
  return v;
}
Value Value::make_string(std::string s) {
  Value v;
  v.v_ = std::move(s);
  return v;
}
Value Value::make_array(std::vector<Value> items) {
  Value v;
  v.v_ = std::move(items);
  return v;
}
Value Value::make_object(std::vector<Member> members) {
  Value v;
  v.v_ = std::move(members);
  return v;
}

const Value* Value::find(std::string_view key) const noexcept {
  if (!is_object()) return nullptr;
  for (const Member& m : std::get<std::vector<Member>>(v_)) {
    if (m.key == key) return &m.value;
  }
  return nullptr;
}

// ----------------------------------------------------------------------------------------- parser

namespace {

class Parser {
 public:
  Parser(std::string_view text, const ParseLimits& limits) : s_(text), limits_(limits) {}

  Result<Value> run() {
    skip_ws();
    auto v = parse_value(0);
    if (!v) return v;
    skip_ws();
    if (pos_ != s_.size()) return fail("unexpected data after the top-level value");
    return v;
  }

 private:
  Error fail(const std::string& what) const {
    return make_error(Errc::Corrupt, strf("json: %s at byte %zu", what.c_str(), pos_));
  }

  void skip_ws() {
    while (pos_ < s_.size()) {
      const char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool consume_literal(std::string_view lit) {
    if (s_.size() - pos_ >= lit.size() && s_.compare(pos_, lit.size(), lit) == 0) {
      pos_ += lit.size();
      return true;
    }
    return false;
  }

  Result<Value> parse_value(std::size_t depth) {
    if (++nodes_ > limits_.max_nodes) {
      return make_error(Errc::LimitExceeded, strf("json: more than %zu values", limits_.max_nodes));
    }
    if (pos_ >= s_.size()) return fail("unexpected end of input");
    const char c = s_[pos_];
    switch (c) {
      case '{': return parse_object(depth);
      case '[': return parse_array(depth);
      case '"': {
        auto str = parse_string();
        if (!str) return std::move(str).take_error();
        return Value::make_string(std::move(str).value());
      }
      case 't':
        if (consume_literal("true")) return Value::make_bool(true);
        return fail("invalid literal");
      case 'f':
        if (consume_literal("false")) return Value::make_bool(false);
        return fail("invalid literal");
      case 'n':
        if (consume_literal("null")) return Value{};
        return fail("invalid literal");
      default:
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return fail("unexpected character");
    }
  }

  Result<Value> parse_object(std::size_t depth) {
    if (depth + 1 > limits_.max_depth) {
      return make_error(Errc::LimitExceeded, strf("json: nesting deeper than %zu", limits_.max_depth));
    }
    ++pos_;  // '{'
    std::vector<Member> members;
    // Small objects are checked by scanning; once an object is large, a hash set takes over so that a
    // hostile header with a huge number of keys cannot make the duplicate check quadratic.
    constexpr std::size_t kScanLimit = 16;
    std::unordered_set<std::string> seen;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      return Value::make_object(std::move(members));
    }
    for (;;) {
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected a string key");
      const std::size_t key_pos = pos_;
      auto key = parse_string();
      if (!key) return std::move(key).take_error();
      bool duplicate = false;
      if (members.size() < kScanLimit) {
        for (const Member& m : members) {
          if (m.key == key.value()) {
            duplicate = true;
            break;
          }
        }
      } else {
        if (seen.empty()) {
          for (const Member& m : members) seen.insert(m.key);
        }
        duplicate = !seen.insert(key.value()).second;
      }
      if (duplicate) {
        return make_error(Errc::Corrupt, strf("json: duplicate object key '%s' at byte %zu",
                                              escape(key.value()).c_str(), key_pos));
      }
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected ':' after the key");
      ++pos_;
      skip_ws();
      auto val = parse_value(depth + 1);
      if (!val) return val;
      members.push_back(Member{std::move(key).value(), std::move(val).value()});
      skip_ws();
      if (pos_ >= s_.size()) return fail("unterminated object");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == '}') {
        ++pos_;
        return Value::make_object(std::move(members));
      }
      return fail("expected ',' or '}'");
    }
  }

  Result<Value> parse_array(std::size_t depth) {
    if (depth + 1 > limits_.max_depth) {
      return make_error(Errc::LimitExceeded, strf("json: nesting deeper than %zu", limits_.max_depth));
    }
    ++pos_;  // '['
    std::vector<Value> items;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      return Value::make_array(std::move(items));
    }
    for (;;) {
      skip_ws();
      auto val = parse_value(depth + 1);
      if (!val) return val;
      items.push_back(std::move(val).value());
      skip_ws();
      if (pos_ >= s_.size()) return fail("unterminated array");
      if (s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (s_[pos_] == ']') {
        ++pos_;
        return Value::make_array(std::move(items));
      }
      return fail("expected ',' or ']'");
    }
  }

  static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  }

  bool read_u4(std::uint32_t* out) {
    if (s_.size() - pos_ < 4) return false;
    std::uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      const int d = hex_digit(s_[pos_ + i]);
      if (d < 0) return false;
      v = (v << 4) | static_cast<std::uint32_t>(d);
    }
    pos_ += 4;
    *out = v;
    return true;
  }

  Result<std::string> parse_string() {
    ++pos_;  // opening quote
    std::string out;
    for (;;) {
      if (pos_ >= s_.size()) return fail("unterminated string");
      const auto b = static_cast<std::uint8_t>(s_[pos_]);
      if (b == '"') {
        ++pos_;
        return out;
      }
      if (b < 0x20) return fail("unescaped control character in a string");
      if (b == '\\') {
        ++pos_;
        if (pos_ >= s_.size()) return fail("unterminated escape");
        const char e = s_[pos_++];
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
            std::uint32_t cp = 0;
            if (!read_u4(&cp)) return fail("invalid \\u escape");
            if (cp >= 0xdc00u && cp <= 0xdfffu) return fail("lone low surrogate escape");
            if (cp >= 0xd800u && cp <= 0xdbffu) {
              if (s_.size() - pos_ < 6 || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                return fail("high surrogate escape without a low surrogate");
              }
              pos_ += 2;
              std::uint32_t lo = 0;
              if (!read_u4(&lo)) return fail("invalid \\u escape");
              if (lo < 0xdc00u || lo > 0xdfffu) return fail("high surrogate escape without a low surrogate");
              cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
            }
            utf8_append(out, cp);
            break;
          }
          default:
            --pos_;
            return fail("invalid escape");
        }
        continue;
      }
      if (b < 0x80) {
        out.push_back(static_cast<char>(b));
        ++pos_;
        continue;
      }
      std::uint32_t cp = 0;
      const std::size_t n = utf8_decode(s_, pos_, &cp);
      if (n == 0) return fail("invalid UTF-8 in a string");
      out.append(s_.substr(pos_, n));
      pos_ += n;
    }
  }

  Result<Value> parse_number() {
    const std::size_t start = pos_;
    Number num;
    if (s_[pos_] == '-') {
      num.negative = true;
      ++pos_;
    }
    if (pos_ >= s_.size()) return fail("incomplete number");
    if (s_[pos_] == '0') {
      ++pos_;
      if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') return fail("leading zero in a number");
    } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    } else {
      return fail("invalid number");
    }
    bool integral = true;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      integral = false;
      ++pos_;
      const std::size_t digits = pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      if (pos_ == digits) return fail("digits required after the decimal point");
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      integral = false;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      const std::size_t digits = pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
      if (pos_ == digits) return fail("digits required in the exponent");
    }
    num.text.assign(s_.substr(start, pos_ - start));
    num.integral = integral;
    if (integral && !num.negative) {
      std::uint64_t v = 0;
      const auto res = std::from_chars(num.text.data(), num.text.data() + num.text.size(), v);
      if (res.ec == std::errc{} && res.ptr == num.text.data() + num.text.size()) {
        num.fits_u64 = true;
        num.u64 = v;
      }
    }
    double d = 0.0;
    const auto res = std::from_chars(num.text.data(), num.text.data() + num.text.size(), d);
    if (res.ec == std::errc{}) {
      num.f64 = d;
    } else if (res.ec == std::errc::result_out_of_range) {
      // The text is a valid number beyond the double's range, and from_chars leaves `d` untouched then. The nearest double
      // is what `f64` promises: infinity for 1e999 (a caller that checks isfinite refuses it), zero for 1e-999. Leaving
      // 0.0 would let a value written as 1e999 pass for a legitimate zero. strtod gives exactly that answer; it reads the
      // process's C locale, which nothing in this code base changes (there is no setlocale), so '.' is the point.
      num.f64 = std::strtod(num.text.c_str(), nullptr);
    }
    return Value::make_number(std::move(num));
  }

  std::string_view s_;
  ParseLimits limits_;
  std::size_t pos_{0};
  std::size_t nodes_{0};
};

}  // namespace

Result<Value> parse(std::string_view text, const ParseLimits& limits) { return Parser(text, limits).run(); }

// ----------------------------------------------------------------------------------------- writer

std::string escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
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
          out += strf("\\u%04x", static_cast<unsigned>(c));
        } else {
          out.push_back(ch);
        }
    }
  }
  return out;
}

void Writer::newline() {
  if (!pretty_) return;
  out_.push_back('\n');
  out_.append(stack_.size() * static_cast<std::size_t>(indent_), ' ');
}

void Writer::before_item() {
  if (after_key_) {
    after_key_ = false;
    return;
  }
  if (!stack_.empty()) {
    if (stack_.back().count > 0) out_.push_back(',');
    ++stack_.back().count;
    newline();
  }
}

Writer& Writer::begin_object() {
  before_item();
  out_.push_back('{');
  stack_.push_back({true, 0});
  return *this;
}

Writer& Writer::end_object() {
  const bool had_items = !stack_.empty() && stack_.back().count > 0;
  if (!stack_.empty()) stack_.pop_back();
  if (had_items) newline();
  out_.push_back('}');
  return *this;
}

Writer& Writer::begin_array() {
  before_item();
  out_.push_back('[');
  stack_.push_back({false, 0});
  return *this;
}

Writer& Writer::end_array() {
  const bool had_items = !stack_.empty() && stack_.back().count > 0;
  if (!stack_.empty()) stack_.pop_back();
  if (had_items) newline();
  out_.push_back(']');
  return *this;
}

Writer& Writer::key(std::string_view name) {
  before_item();
  out_.push_back('"');
  out_ += escape(name);
  out_ += pretty_ ? "\": " : "\":";
  after_key_ = true;
  return *this;
}

Writer& Writer::value(std::string_view s) {
  before_item();
  out_.push_back('"');
  out_ += escape(s);
  out_.push_back('"');
  return *this;
}

Writer& Writer::value(bool b) {
  before_item();
  out_ += b ? "true" : "false";
  return *this;
}

Writer& Writer::value(std::int64_t v) {
  before_item();
  char buf[32];
  const auto res = std::to_chars(buf, buf + sizeof buf, v);
  out_.append(buf, res.ptr);
  return *this;
}

Writer& Writer::value(std::uint64_t v) {
  before_item();
  char buf[32];
  const auto res = std::to_chars(buf, buf + sizeof buf, v);
  out_.append(buf, res.ptr);
  return *this;
}

Writer& Writer::null() {
  before_item();
  out_ += "null";
  return *this;
}

Writer& Writer::raw(std::string_view valid_json) {
  before_item();
  out_ += valid_json;
  return *this;
}

}  // namespace zethus::json
