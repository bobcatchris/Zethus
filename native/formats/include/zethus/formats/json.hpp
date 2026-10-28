// A strict JSON reader and a small writer.
//
// The reader exists to parse untrusted checkpoint headers, so it is deliberately stricter than most
// libraries: RFC 8259 grammar with no extensions, valid UTF-8 only, no duplicate object keys, lone
// surrogate escapes rejected, bounded nesting depth and node count, and integers kept exactly (a
// tensor offset is a 64-bit integer, never a double). Errors name the byte offset.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::json {

struct ParseLimits {
  std::size_t max_depth = 32;
  // Every value (object, array, string, number, literal) counts as one node. A real model header has
  // tens of thousands; the cap bounds the memory a hostile header can make the parser allocate.
  std::size_t max_nodes = 2'000'000;
};

struct Number {
  std::string text;            // exactly as written in the source
  bool integral{false};        // no fraction and no exponent
  bool negative{false};
  bool fits_u64{false};        // integral, non-negative and <= 2^64-1; u64 is then exact
  std::uint64_t u64{0};
  double f64{0.0};             // nearest double; meaningful for any number, exact only when small
};

enum class Kind { Null, Bool, Number, String, Array, Object };

struct Member;

class Value {
 public:
  Value() = default;  // null

  static Value make_bool(bool b);
  static Value make_number(Number n);
  static Value make_string(std::string s);
  static Value make_array(std::vector<Value> items);
  static Value make_object(std::vector<Member> members);

  Kind kind() const noexcept { return static_cast<Kind>(v_.index()); }
  bool is_null() const noexcept { return kind() == Kind::Null; }
  bool is_bool() const noexcept { return kind() == Kind::Bool; }
  bool is_number() const noexcept { return kind() == Kind::Number; }
  bool is_string() const noexcept { return kind() == Kind::String; }
  bool is_array() const noexcept { return kind() == Kind::Array; }
  bool is_object() const noexcept { return kind() == Kind::Object; }

  // The accessors require the matching kind (checked by the caller via is_*).
  bool as_bool() const { return std::get<bool>(v_); }
  const Number& as_number() const { return std::get<Number>(v_); }
  const std::string& as_string() const { return std::get<std::string>(v_); }
  const std::vector<Value>& as_array() const { return std::get<std::vector<Value>>(v_); }
  const std::vector<Member>& as_object() const { return std::get<std::vector<Member>>(v_); }

  // Member lookup on an object; nullptr when absent or when this is not an object.
  const Value* find(std::string_view key) const noexcept;

 private:
  // The alternative order matches Kind.
  std::variant<std::monostate, bool, Number, std::string, std::vector<Value>, std::vector<Member>> v_;
};

struct Member {
  std::string key;
  Value value;
};

Result<Value> parse(std::string_view text, const ParseLimits& limits = {});

// ----------------------------------------------------------------------------------------- writer

std::string escape(std::string_view utf8);

class Writer {
 public:
  explicit Writer(bool pretty = true, int indent = 2) : pretty_(pretty), indent_(indent) {}

  Writer& begin_object();
  Writer& end_object();
  Writer& begin_array();
  Writer& end_array();
  Writer& key(std::string_view name);

  Writer& value(std::string_view s);
  Writer& value(const char* s) { return value(std::string_view(s)); }
  Writer& value(const std::string& s) { return value(std::string_view(s)); }
  Writer& value(bool b);
  Writer& value(std::int64_t v);
  Writer& value(std::uint64_t v);
  Writer& value(int v) { return value(static_cast<std::int64_t>(v)); }
  Writer& value(unsigned v) { return value(static_cast<std::uint64_t>(v)); }
  Writer& null();
  // Inserts text that is already valid JSON (a pre-rendered number, for example).
  Writer& raw(std::string_view valid_json);

  // The finished document. All containers must be closed.
  std::string str() const { return out_ + (pretty_ ? "\n" : ""); }

 private:
  struct Level {
    bool is_object;
    std::size_t count;
  };
  void before_item();
  void newline();

  bool pretty_;
  int indent_;
  bool after_key_{false};
  std::string out_;
  std::vector<Level> stack_;
};

}  // namespace zethus::json
