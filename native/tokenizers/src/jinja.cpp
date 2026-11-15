// The native Jinja-subset chat-template engine (Z-840 Step 1b.4). See jinja.hpp for the contract.
//
// Pipeline: lex the template into text/output/block/comment nodes with whitespace-control flags ->
// apply HF's whitespace rules (trim_blocks/lstrip_blocks plus explicit {%- -%}) -> parse into an AST ->
// evaluate against a scoped context built from the messages and the injected special tokens. Internal
// errors use JinjaError, caught at the public Result boundary (host code does not throw across APIs).
#include "zethus/tokenizers/jinja.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

namespace un = zethus::tokenizers::unicode;

struct JinjaError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const std::string& m) { throw JinjaError(m); }

// -------------------------------------------------------------------------------------------- Value

struct Value;
using List = std::vector<Value>;
using Dict = std::vector<std::pair<std::string, Value>>;
struct NamespaceData {
  Dict fields;
};
struct MacroData;

struct Value {
  enum class Kind { Undefined, None, Bool, Int, Float, String, List, Dict, Namespace, Macro };
  Kind kind = Kind::Undefined;
  bool b = false;
  std::int64_t i = 0;
  double f = 0.0;
  std::string s;
  std::shared_ptr<List> list;
  std::shared_ptr<Dict> dict;
  std::shared_ptr<NamespaceData> ns;
  std::shared_ptr<MacroData> macro;

  static Value undefined() { return Value{}; }
  static Value none() { Value v; v.kind = Kind::None; return v; }
  static Value boolean(bool x) { Value v; v.kind = Kind::Bool; v.b = x; return v; }
  static Value integer(std::int64_t x) { Value v; v.kind = Kind::Int; v.i = x; return v; }
  static Value floating(double x) { Value v; v.kind = Kind::Float; v.f = x; return v; }
  static Value string(std::string x) { Value v; v.kind = Kind::String; v.s = std::move(x); return v; }
  static Value make_list(List x) { Value v; v.kind = Kind::List; v.list = std::make_shared<List>(std::move(x)); return v; }
  static Value make_dict(Dict x) { Value v; v.kind = Kind::Dict; v.dict = std::make_shared<Dict>(std::move(x)); return v; }
  static Value make_ns(std::shared_ptr<NamespaceData> x) { Value v; v.kind = Kind::Namespace; v.ns = std::move(x); return v; }
  static Value make_macro(std::shared_ptr<MacroData> x) { Value v; v.kind = Kind::Macro; v.macro = std::move(x); return v; }

  bool is_undefined() const { return kind == Kind::Undefined; }
  bool is_none() const { return kind == Kind::None; }
  bool is_string() const { return kind == Kind::String; }
  bool is_list() const { return kind == Kind::List; }
  bool is_dict() const { return kind == Kind::Dict; }
};

const Value* dict_find(const Dict& d, std::string_view key) {
  for (const auto& kv : d) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}
Value* dict_find_mut(Dict& d, std::string_view key) {
  for (auto& kv : d) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}
void dict_set(Dict& d, const std::string& key, Value v) {
  for (auto& kv : d) {
    if (kv.first == key) { kv.second = std::move(v); return; }
  }
  d.emplace_back(key, std::move(v));
}

bool truthy(const Value& v) {
  switch (v.kind) {
    case Value::Kind::Undefined:
    case Value::Kind::None: return false;
    case Value::Kind::Bool: return v.b;
    case Value::Kind::Int: return v.i != 0;
    case Value::Kind::Float: return v.f != 0.0;
    case Value::Kind::String: return !v.s.empty();
    case Value::Kind::List: return !v.list->empty();
    case Value::Kind::Dict: return !v.dict->empty();
    case Value::Kind::Namespace:
    case Value::Kind::Macro: return true;
  }
  return false;
}

std::string float_repr(double d) {
  if (std::isinf(d)) return d > 0 ? "inf" : "-inf";
  if (std::isnan(d)) return "nan";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", d);
  std::string r(buf);
  if (r.find('.') == std::string::npos && r.find('e') == std::string::npos &&
      r.find("inf") == std::string::npos && r.find("nan") == std::string::npos) {
    r += ".0";
  }
  return r;
}

std::string py_repr(const Value& v);

std::string to_str(const Value& v) {
  switch (v.kind) {
    case Value::Kind::Undefined: return "";
    case Value::Kind::None: return "None";
    case Value::Kind::Bool: return v.b ? "True" : "False";
    case Value::Kind::Int: return std::to_string(v.i);
    case Value::Kind::Float: return float_repr(v.f);
    case Value::Kind::String: return v.s;
    case Value::Kind::List:
    case Value::Kind::Dict: return py_repr(v);
    case Value::Kind::Namespace: return "<namespace>";
    case Value::Kind::Macro: return "<macro>";
  }
  return "";
}

std::string py_repr(const Value& v) {
  switch (v.kind) {
    case Value::Kind::String: {
      std::string r = "'";
      for (char c : v.s) {
        if (c == '\\' || c == '\'') { r += '\\'; r += c; }
        else if (c == '\n') r += "\\n";
        else if (c == '\t') r += "\\t";
        else if (c == '\r') r += "\\r";
        else r += c;
      }
      r += "'";
      return r;
    }
    case Value::Kind::List: {
      std::string r = "[";
      for (std::size_t k = 0; k < v.list->size(); ++k) {
        if (k) r += ", ";
        r += py_repr((*v.list)[k]);
      }
      return r + "]";
    }
    case Value::Kind::Dict: {
      std::string r = "{";
      bool first = true;
      for (const auto& kv : *v.dict) {
        if (!first) r += ", ";
        first = false;
        r += py_repr(Value::string(kv.first)) + ": " + py_repr(kv.second);
      }
      return r + "}";
    }
    default: return to_str(v);
  }
}

bool values_equal(const Value& a, const Value& b) {
  if (a.kind == Value::Kind::String && b.kind == Value::Kind::String) return a.s == b.s;
  if (a.kind == Value::Kind::Int && b.kind == Value::Kind::Int) return a.i == b.i;
  if (a.kind == Value::Kind::Bool && b.kind == Value::Kind::Bool) return a.b == b.b;
  if (a.kind == Value::Kind::Float && b.kind == Value::Kind::Float) return a.f == b.f;
  if (a.kind == Value::Kind::Int && b.kind == Value::Kind::Float) return static_cast<double>(a.i) == b.f;
  if (a.kind == Value::Kind::Float && b.kind == Value::Kind::Int) return a.f == static_cast<double>(b.i);
  if (a.kind == Value::Kind::None && b.kind == Value::Kind::None) return true;
  if (a.kind == Value::Kind::Undefined && b.kind == Value::Kind::Undefined) return true;
  if (a.kind == Value::Kind::List && b.kind == Value::Kind::List) {
    if (a.list->size() != b.list->size()) return false;
    for (std::size_t k = 0; k < a.list->size(); ++k) {
      if (!values_equal((*a.list)[k], (*b.list)[k])) return false;
    }
    return true;
  }
  return false;
}

Value from_json(const json::Value& j) {
  switch (j.kind()) {
    case json::Kind::Null: return Value::none();
    case json::Kind::Bool: return Value::boolean(j.as_bool());
    case json::Kind::Number: {
      const auto& n = j.as_number();
      if (n.integral) {
        if (n.fits_u64 && n.u64 <= static_cast<std::uint64_t>(INT64_MAX)) return Value::integer(static_cast<std::int64_t>(n.u64));
        return Value::integer(static_cast<std::int64_t>(n.f64));
      }
      return Value::floating(n.f64);
    }
    case json::Kind::String: return Value::string(j.as_string());
    case json::Kind::Array: {
      List l;
      for (const auto& it : j.as_array()) l.push_back(from_json(it));
      return Value::make_list(std::move(l));
    }
    case json::Kind::Object: {
      Dict d;
      for (const auto& m : j.as_object()) d.emplace_back(m.key, from_json(m.value));
      return Value::make_dict(std::move(d));
    }
  }
  return Value::undefined();
}

// Python json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False) — the exact
// serialization HF's overridden tojson filter produces. json::escape already matches Python's string
// escaping (short escapes, lowercase \u00xx for control chars, raw unicode/DEL); separators are ", "
// and ": ", and object keys keep insertion order (sort_keys=False).
std::string tojson(const Value& v) {
  switch (v.kind) {
    case Value::Kind::Undefined:
    case Value::Kind::None: return "null";
    case Value::Kind::Bool: return v.b ? "true" : "false";
    case Value::Kind::Int: return std::to_string(v.i);
    case Value::Kind::Float: {
      char buf[64];
      auto r = std::to_chars(buf, buf + sizeof(buf), v.f);
      std::string s(buf, r.ptr);
      if (s.find_first_of(".eE") == std::string::npos) s += ".0";  // Python keeps a fractional marker
      return s;
    }
    case Value::Kind::String: return "\"" + json::escape(v.s) + "\"";
    case Value::Kind::List: {
      std::string out = "[";
      for (std::size_t k = 0; k < v.list->size(); ++k) {
        if (k) out += ", ";
        out += tojson((*v.list)[k]);
      }
      return out + "]";
    }
    case Value::Kind::Dict: {
      std::string out = "{";
      bool first = true;
      for (const auto& kv : *v.dict) {
        if (!first) out += ", ";
        first = false;
        out += "\"" + json::escape(kv.first) + "\": " + tojson(kv.second);
      }
      return out + "}";
    }
    case Value::Kind::Namespace:
    case Value::Kind::Macro: fail("tojson: unsupported value");
  }
  return "null";
}

// ---------------------------------------------------------------------------------------------- AST

struct Expr;
using ExprPtr = std::unique_ptr<Expr>;
struct Stmt;
using StmtPtr = std::unique_ptr<Stmt>;
using Body = std::vector<StmtPtr>;

struct Expr {
  enum class Kind { Literal, Ident, Attr, Subscript, Slice, Call, Filter, Test, Binary, Unary, Conditional, ListLit, DictLit, TupleLit };
  Kind kind;
  Value value;                       // Literal
  std::string name;                  // Ident, Attr, Filter, Test
  ExprPtr obj, lhs, rhs, cond, then_e, else_e, start, stop, step, index;
  std::vector<ExprPtr> items;        // ListLit, TupleLit, Call args
  std::vector<std::pair<std::string, ExprPtr>> kwargs;  // Call kwargs
  std::vector<std::pair<ExprPtr, ExprPtr>> pairs;       // DictLit
  std::string op;                    // Binary, Unary
  bool negated = false;              // Test
};

ExprPtr mkexpr(Expr::Kind k) { auto e = std::make_unique<Expr>(); e->kind = k; return e; }

struct MacroData {
  std::string name;
  std::vector<std::string> params;
  std::vector<ExprPtr> defaults;  // aligned with params; null where no default
  const Body* body = nullptr;
  std::vector<Dict> closure;
};

struct Stmt {
  enum class Kind { Text, Output, If, For, Set, Macro };
  Kind kind;
  std::string text;                              // Text
  ExprPtr expr;                                  // Output, Set value, For iter
  ExprPtr target;                                // Set target
  std::vector<std::pair<ExprPtr, Body>> branches;  // If
  Body else_body;                                // If, For
  std::vector<std::string> vars;                 // For
  std::string name;                              // Macro
  std::vector<std::string> params;               // Macro
  std::vector<ExprPtr> defaults;                 // Macro
  Body body;                                     // For, Macro
};

StmtPtr mkstmt(Stmt::Kind k) { auto s = std::make_unique<Stmt>(); s->kind = k; return s; }

// -------------------------------------------------------------------------------------------- Lexer

enum class RawKind { Text, Output, Block, Comment };
struct RawNode {
  RawKind kind;
  std::string content;
  bool left_minus = false;
  bool right_minus = false;
};

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

// Scan a tag body starting just after the opening delimiter, respecting quoted strings, and return
// the index of the closing delimiter's first char. Sets right_minus when a '-' precedes the close.
std::size_t scan_tag_close(std::string_view t, std::size_t start, std::string_view close, bool& right_minus) {
  right_minus = false;
  char quote = 0;
  for (std::size_t p = start; p < t.size(); ++p) {
    char c = t[p];
    if (quote) {
      if (c == '\\') { ++p; continue; }
      if (c == quote) quote = 0;
      continue;
    }
    if (c == '\'' || c == '"') { quote = c; continue; }
    if (t.compare(p, close.size(), close) == 0) {
      if (p > start && t[p - 1] == '-') right_minus = true;
      return p;
    }
  }
  fail("unterminated template tag");
}

std::vector<RawNode> lex(std::string_view t) {
  std::vector<RawNode> nodes;
  std::size_t pos = 0;
  auto push_text = [&](std::string s) {
    if (!s.empty()) nodes.push_back({RawKind::Text, std::move(s), false, false});
  };
  while (pos < t.size()) {
    std::size_t open = std::string_view::npos;
    for (std::size_t p = pos; p + 1 < t.size(); ++p) {
      if (t[p] == '{' && (t[p + 1] == '{' || t[p + 1] == '%' || t[p + 1] == '#')) { open = p; break; }
    }
    if (open == std::string_view::npos) { push_text(std::string(t.substr(pos))); break; }
    push_text(std::string(t.substr(pos, open - pos)));
    char kindc = t[open + 1];
    RawKind kind = kindc == '{' ? RawKind::Output : (kindc == '%' ? RawKind::Block : RawKind::Comment);
    std::string_view close = kindc == '{' ? "}}" : (kindc == '%' ? "%}" : "#}");
    std::size_t body_start = open + 2;
    bool left_minus = body_start < t.size() && t[body_start] == '-';
    if (left_minus) ++body_start;
    bool right_minus = false;
    std::size_t close_pos = scan_tag_close(t, body_start, close, right_minus);
    std::size_t body_end = close_pos;
    if (right_minus) --body_end;
    std::string content(t.substr(body_start, body_end - body_start));
    nodes.push_back({kind, std::move(content), left_minus, right_minus});
    pos = close_pos + close.size();
  }
  return nodes;
}

// HF whitespace rules. Explicit {%- -%} strip all adjacent whitespace; trim_blocks removes the first
// newline after a block/comment tag; lstrip_blocks strips a block/comment tag's line indentation.
void apply_whitespace(std::vector<RawNode>& nodes) {
  auto rstrip_all = [](std::string& s) {
    std::size_t e = s.size();
    while (e > 0 && is_ws(s[e - 1])) --e;
    s.resize(e);
  };
  auto lstrip_all = [](std::string& s) {
    std::size_t b = 0;
    while (b < s.size() && is_ws(s[b])) ++b;
    s.erase(0, b);
  };
  auto lstrip_line = [](std::string& s) {
    std::size_t e = s.size();
    while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t')) --e;
    if (e == 0 || s[e - 1] == '\n') s.resize(e);
  };
  auto trim_newline = [](std::string& s) {
    if (!s.empty() && s[0] == '\n') s.erase(0, 1);
    else if (s.size() >= 2 && s[0] == '\r' && s[1] == '\n') s.erase(0, 2);
  };
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const RawNode& n = nodes[k];
    if (n.kind == RawKind::Text) continue;
    bool is_block = n.kind == RawKind::Block || n.kind == RawKind::Comment;
    if (k > 0 && nodes[k - 1].kind == RawKind::Text) {
      std::string& prev = nodes[k - 1].content;
      if (n.left_minus) rstrip_all(prev);
      else if (is_block) lstrip_line(prev);
    }
    if (k + 1 < nodes.size() && nodes[k + 1].kind == RawKind::Text) {
      std::string& next = nodes[k + 1].content;
      if (n.right_minus) lstrip_all(next);
      else if (is_block) trim_newline(next);
    }
  }
}

// ------------------------------------------------------------------------------------ Expression lex

enum class TokKind { Ident, Int, Float, String, Op, End };
struct Tok {
  TokKind kind;
  std::string text;
  std::int64_t ival = 0;
  double fval = 0.0;
};

std::vector<Tok> tokenize_expr(std::string_view s) {
  std::vector<Tok> toks;
  std::size_t p = 0;
  auto is_id_start = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
  auto is_id_cont = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
  auto is_digit = [](char c) { return c >= '0' && c <= '9'; };
  while (p < s.size()) {
    char c = s[p];
    if (is_ws(c)) { ++p; continue; }
    if (c == '\'' || c == '"') {
      char q = c; ++p;
      std::string out;
      while (p < s.size() && s[p] != q) {
        if (s[p] == '\\' && p + 1 < s.size()) {
          ++p;
          char e = s[p++];
          switch (e) {
            case 'n': out += '\n'; break;
            case 't': out += '\t'; break;
            case 'r': out += '\r'; break;
            case '\\': out += '\\'; break;
            case '\'': out += '\''; break;
            case '"': out += '"'; break;
            case '0': out += '\0'; break;
            default: out += '\\'; out += e; break;
          }
        } else {
          out += s[p++];
        }
      }
      if (p >= s.size()) fail("unterminated string in template expression");
      ++p;
      toks.push_back({TokKind::String, out, 0, 0.0});
      continue;
    }
    if (is_digit(c) || (c == '.' && p + 1 < s.size() && is_digit(s[p + 1]))) {
      std::size_t start = p;
      bool is_float = false;
      while (p < s.size() && is_digit(s[p])) ++p;
      if (p < s.size() && s[p] == '.') { is_float = true; ++p; while (p < s.size() && is_digit(s[p])) ++p; }
      if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        is_float = true; ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        while (p < s.size() && is_digit(s[p])) ++p;
      }
      std::string num(s.substr(start, p - start));
      Tok t;
      t.text = num;
      if (is_float) { t.kind = TokKind::Float; t.fval = std::stod(num); }
      else { t.kind = TokKind::Int; t.ival = std::stoll(num); }
      toks.push_back(t);
      continue;
    }
    if (is_id_start(c)) {
      std::size_t start = p;
      while (p < s.size() && is_id_cont(s[p])) ++p;
      toks.push_back({TokKind::Ident, std::string(s.substr(start, p - start)), 0, 0.0});
      continue;
    }
    // multi-char operators
    std::string_view rest = s.substr(p);
    std::string op;
    for (std::string_view cand : {"==", "!=", "<=", ">=", "//", "**"}) {
      if (rest.compare(0, cand.size(), cand) == 0) { op = std::string(cand); break; }
    }
    if (!op.empty()) { toks.push_back({TokKind::Op, op, 0, 0.0}); p += op.size(); continue; }
    if (std::string_view("+-*/%~<>=()[]{}.,:|").find(c) != std::string_view::npos) {
      toks.push_back({TokKind::Op, std::string(1, c), 0, 0.0}); ++p; continue;
    }
    fail(std::string("unexpected character in template expression: ") + c);
  }
  toks.push_back({TokKind::End, "", 0, 0.0});
  return toks;
}

// ------------------------------------------------------------------------------------------- Parser

class ExprParser {
 public:
  explicit ExprParser(std::vector<Tok> toks) : t_(std::move(toks)) {}

  ExprPtr parse() {
    auto e = ternary();
    if (!at_end()) fail("unexpected token '" + peek().text + "' in template expression");
    return e;
  }

  // Parse a comma-separated target list for `for` (idents only), stopping at the `in` keyword.
  std::vector<std::string> parse_for_targets() {
    std::vector<std::string> vars;
    vars.push_back(expect_ident());
    while (peek().text == ",") {
      advance();
      vars.push_back(expect_ident());
    }
    if (peek().text != "in") fail("expected 'in' in for loop");
    advance();
    return vars;
  }

  bool at_end() const { return t_[pos_].kind == TokKind::End; }
  const Tok& peek() const { return t_[pos_]; }
  const Tok& advance() { return t_[pos_++]; }
  bool eat(const std::string& op) {
    if (t_[pos_].kind == TokKind::Op && t_[pos_].text == op) { ++pos_; return true; }
    return false;
  }
  bool eat_kw(const std::string& kw) {
    if (t_[pos_].kind == TokKind::Ident && t_[pos_].text == kw) { ++pos_; return true; }
    return false;
  }
  void expect(const std::string& op) {
    if (!eat(op)) fail("expected '" + op + "' in template expression");
  }
  std::string expect_ident() {
    if (t_[pos_].kind != TokKind::Ident) fail("expected identifier in template expression");
    return t_[pos_++].text;
  }

  ExprPtr ternary() {
    auto e = or_expr();
    if (eat_kw("if")) {
      auto c = mkexpr(Expr::Kind::Conditional);
      c->then_e = std::move(e);
      c->cond = or_expr();
      if (eat_kw("else")) c->else_e = ternary();
      return c;
    }
    return e;
  }
  ExprPtr or_expr() {
    auto e = and_expr();
    while (eat_kw("or")) { auto b = mkexpr(Expr::Kind::Binary); b->op = "or"; b->lhs = std::move(e); b->rhs = and_expr(); e = std::move(b); }
    return e;
  }
  ExprPtr and_expr() {
    auto e = not_expr();
    while (eat_kw("and")) { auto b = mkexpr(Expr::Kind::Binary); b->op = "and"; b->lhs = std::move(e); b->rhs = not_expr(); e = std::move(b); }
    return e;
  }
  ExprPtr not_expr() {
    if (eat_kw("not")) { auto u = mkexpr(Expr::Kind::Unary); u->op = "not"; u->obj = not_expr(); return u; }
    return comparison();
  }
  ExprPtr comparison() {
    auto e = add();
    for (;;) {
      std::string op;
      if (peek().kind == TokKind::Op && (peek().text == "==" || peek().text == "!=" || peek().text == "<" ||
                                         peek().text == ">" || peek().text == "<=" || peek().text == ">=")) {
        op = advance().text;
      } else if (peek().kind == TokKind::Ident && peek().text == "in") {
        advance(); op = "in";
      } else if (peek().kind == TokKind::Ident && peek().text == "not" && t_[pos_ + 1].kind == TokKind::Ident && t_[pos_ + 1].text == "in") {
        advance(); advance(); op = "not in";
      } else if (peek().kind == TokKind::Ident && peek().text == "is") {
        advance();
        bool negated = eat_kw("not");
        auto test = mkexpr(Expr::Kind::Test);
        test->obj = std::move(e);
        test->name = expect_ident();
        test->negated = negated;
        if (eat("(")) {
          if (!eat(")")) {
            test->items.push_back(ternary());
            while (eat(",")) test->items.push_back(ternary());
            expect(")");
          }
        }
        e = std::move(test);
        continue;
      } else {
        break;
      }
      auto b = mkexpr(Expr::Kind::Binary);
      b->op = op; b->lhs = std::move(e); b->rhs = add();
      e = std::move(b);
    }
    return e;
  }
  ExprPtr add() {
    auto e = mul();
    while (peek().kind == TokKind::Op && (peek().text == "+" || peek().text == "-" || peek().text == "~")) {
      auto b = mkexpr(Expr::Kind::Binary);
      b->op = advance().text; b->lhs = std::move(e); b->rhs = mul();
      e = std::move(b);
    }
    return e;
  }
  ExprPtr mul() {
    auto e = unary();
    while (peek().kind == TokKind::Op && (peek().text == "*" || peek().text == "/" || peek().text == "%" || peek().text == "//")) {
      auto b = mkexpr(Expr::Kind::Binary);
      b->op = advance().text; b->lhs = std::move(e); b->rhs = unary();
      e = std::move(b);
    }
    return e;
  }
  ExprPtr unary() {
    if (peek().kind == TokKind::Op && (peek().text == "-" || peek().text == "+")) {
      auto u = mkexpr(Expr::Kind::Unary);
      u->op = advance().text; u->obj = unary();
      return u;
    }
    return postfix();
  }
  ExprPtr postfix() {
    auto e = primary();
    for (;;) {
      if (eat(".")) {
        auto a = mkexpr(Expr::Kind::Attr);
        a->obj = std::move(e); a->name = expect_ident();
        e = std::move(a);
      } else if (eat("[")) {
        e = subscript(std::move(e));
      } else if (eat("(")) {
        auto c = mkexpr(Expr::Kind::Call);
        c->obj = std::move(e);
        parse_args(c->items, c->kwargs);
        e = std::move(c);
      } else if (eat("|")) {
        auto f = mkexpr(Expr::Kind::Filter);
        f->obj = std::move(e); f->name = expect_ident();
        if (eat("(")) parse_args(f->items, f->kwargs);
        e = std::move(f);
      } else {
        break;
      }
    }
    return e;
  }
  ExprPtr subscript(ExprPtr obj) {
    ExprPtr start, stop, step;
    bool is_slice = false;
    if (peek().text != ":") start = ternary();
    if (eat(":")) {
      is_slice = true;
      if (peek().text != ":" && peek().text != "]") stop = ternary();
      if (eat(":")) {
        if (peek().text != "]") step = ternary();
      }
    }
    expect("]");
    if (is_slice) {
      auto s = mkexpr(Expr::Kind::Slice);
      s->obj = std::move(obj); s->start = std::move(start); s->stop = std::move(stop); s->step = std::move(step);
      return s;
    }
    auto s = mkexpr(Expr::Kind::Subscript);
    s->obj = std::move(obj); s->index = std::move(start);
    return s;
  }
  void parse_args(std::vector<ExprPtr>& args, std::vector<std::pair<std::string, ExprPtr>>& kwargs) {
    if (eat(")")) return;
    for (;;) {
      if (peek().kind == TokKind::Ident && t_[pos_ + 1].kind == TokKind::Op && t_[pos_ + 1].text == "=") {
        std::string name = advance().text;
        advance();
        kwargs.emplace_back(name, ternary());
      } else {
        args.push_back(ternary());
      }
      if (eat(",")) continue;
      expect(")");
      break;
    }
  }
  ExprPtr primary() {
    const Tok& tk = peek();
    if (tk.kind == TokKind::String) {
      advance();
      std::string val = tk.text;
      while (peek().kind == TokKind::String) val += advance().text;  // Jinja implicit adjacent-string concat
      auto e = mkexpr(Expr::Kind::Literal); e->value = Value::string(val); return e;
    }
    if (tk.kind == TokKind::Int) { advance(); auto e = mkexpr(Expr::Kind::Literal); e->value = Value::integer(tk.ival); return e; }
    if (tk.kind == TokKind::Float) { advance(); auto e = mkexpr(Expr::Kind::Literal); e->value = Value::floating(tk.fval); return e; }
    if (tk.kind == TokKind::Ident) {
      if (tk.text == "true" || tk.text == "True") { advance(); auto e = mkexpr(Expr::Kind::Literal); e->value = Value::boolean(true); return e; }
      if (tk.text == "false" || tk.text == "False") { advance(); auto e = mkexpr(Expr::Kind::Literal); e->value = Value::boolean(false); return e; }
      if (tk.text == "none" || tk.text == "None") { advance(); auto e = mkexpr(Expr::Kind::Literal); e->value = Value::none(); return e; }
      advance();
      auto e = mkexpr(Expr::Kind::Ident); e->name = tk.text; return e;
    }
    if (eat("(")) {
      auto e = ternary();
      if (eat(",")) {
        auto tup = mkexpr(Expr::Kind::TupleLit);
        tup->items.push_back(std::move(e));
        if (peek().text != ")") {
          tup->items.push_back(ternary());
          while (eat(",")) { if (peek().text == ")") break; tup->items.push_back(ternary()); }
        }
        expect(")");
        return tup;
      }
      expect(")");
      return e;
    }
    if (eat("[")) {
      auto l = mkexpr(Expr::Kind::ListLit);
      if (!eat("]")) {
        l->items.push_back(ternary());
        while (eat(",")) { if (peek().text == "]") break; l->items.push_back(ternary()); }
        expect("]");
      }
      return l;
    }
    if (eat("{")) {
      auto d = mkexpr(Expr::Kind::DictLit);
      if (!eat("}")) {
        for (;;) {
          auto k = ternary();
          expect(":");
          auto v = ternary();
          d->pairs.emplace_back(std::move(k), std::move(v));
          if (eat(",")) { if (peek().text == "}") break; continue; }
          expect("}");
          break;
        }
      }
      return d;
    }
    fail("unexpected token '" + tk.text + "' in template expression");
  }

 private:
  std::vector<Tok> t_;
  std::size_t pos_ = 0;
};

// Parse a whole block/variable body into an expression.
ExprPtr parse_expr(std::string_view s) {
  ExprParser p(tokenize_expr(s));
  return p.parse();
}

class TemplateParser {
 public:
  explicit TemplateParser(std::vector<RawNode> nodes) : n_(std::move(nodes)) {}

  Body parse() {
    Body b = parse_body({});
    if (pos_ != n_.size()) fail("unexpected block '" + first_word(n_[pos_].content) + "'");
    return b;
  }

 private:
  static std::string first_word(const std::string& s) {
    std::size_t b = 0;
    while (b < s.size() && is_ws(s[b])) ++b;
    std::size_t e = b;
    while (e < s.size() && !is_ws(s[e])) ++e;
    return s.substr(b, e - b);
  }
  static std::string after_word(const std::string& s) {
    std::size_t b = 0;
    while (b < s.size() && is_ws(s[b])) ++b;
    while (b < s.size() && !is_ws(s[b])) ++b;
    return s.substr(b);
  }

  Body parse_body(const std::vector<std::string>& stop) {
    Body out;
    while (pos_ < n_.size()) {
      const RawNode& node = n_[pos_];
      if (node.kind == RawKind::Text) {
        auto s = mkstmt(Stmt::Kind::Text); s->text = node.content; out.push_back(std::move(s)); ++pos_;
      } else if (node.kind == RawKind::Comment) {
        ++pos_;
      } else if (node.kind == RawKind::Output) {
        auto s = mkstmt(Stmt::Kind::Output); s->expr = parse_expr(node.content); out.push_back(std::move(s)); ++pos_;
      } else {
        std::string kw = first_word(node.content);
        if (std::find(stop.begin(), stop.end(), kw) != stop.end()) break;
        if (kw == "if") out.push_back(parse_if());
        else if (kw == "for") out.push_back(parse_for());
        else if (kw == "set") out.push_back(parse_set());
        else if (kw == "macro") out.push_back(parse_macro());
        else fail("unsupported block '" + kw + "'");
      }
    }
    return out;
  }

  StmtPtr parse_if() {
    auto s = mkstmt(Stmt::Kind::If);
    std::string rest = after_word(n_[pos_].content); ++pos_;
    auto cond = parse_expr(rest);
    Body body = parse_body({"elif", "else", "endif"});
    s->branches.emplace_back(std::move(cond), std::move(body));
    while (pos_ < n_.size() && n_[pos_].kind == RawKind::Block && first_word(n_[pos_].content) == "elif") {
      rest = after_word(n_[pos_].content); ++pos_;
      auto c2 = parse_expr(rest);
      Body b2 = parse_body({"elif", "else", "endif"});
      s->branches.emplace_back(std::move(c2), std::move(b2));
    }
    if (pos_ < n_.size() && n_[pos_].kind == RawKind::Block && first_word(n_[pos_].content) == "else") {
      ++pos_;
      s->else_body = parse_body({"endif"});
    }
    if (pos_ >= n_.size() || first_word(n_[pos_].content) != "endif") fail("expected endif");
    ++pos_;
    return s;
  }

  StmtPtr parse_for() {
    auto s = mkstmt(Stmt::Kind::For);
    std::string rest = after_word(n_[pos_].content); ++pos_;
    ExprParser p(tokenize_expr(rest));
    s->vars = p.parse_for_targets();
    // The iterator expression is the remainder of the token stream.
    std::string iter_src = rest_after_in(rest);
    s->expr = parse_expr(iter_src);
    s->body = parse_body({"else", "endfor"});
    if (pos_ < n_.size() && n_[pos_].kind == RawKind::Block && first_word(n_[pos_].content) == "else") {
      ++pos_;
      s->else_body = parse_body({"endfor"});
    }
    if (pos_ >= n_.size() || first_word(n_[pos_].content) != "endfor") fail("expected endfor");
    ++pos_;
    return s;
  }

  static std::string rest_after_in(const std::string& s) {
    // Find the 'in' keyword at token level (skip the target list).
    auto toks = tokenize_expr(s);
    std::size_t depth = 0;
    for (std::size_t k = 0; k < toks.size(); ++k) {
      if (toks[k].kind == TokKind::Op) {
        if (toks[k].text == "(" || toks[k].text == "[") ++depth;
        else if (toks[k].text == ")" || toks[k].text == "]") --depth;
      }
      if (depth == 0 && toks[k].kind == TokKind::Ident && toks[k].text == "in") {
        // Reconstruct source after this token by re-tokenizing a suffix; simpler: join remaining tokens.
        return join_tokens(toks, k + 1);
      }
    }
    fail("expected 'in' in for loop");
  }

  static std::string join_tokens(const std::vector<Tok>& toks, std::size_t from) {
    // Re-serialize tokens with spaces; string literals are re-quoted. Adequate for iterator exprs.
    std::string out;
    for (std::size_t k = from; k < toks.size() && toks[k].kind != TokKind::End; ++k) {
      if (!out.empty()) out += ' ';
      const Tok& t = toks[k];
      if (t.kind == TokKind::String) {
        out += '"';
        for (char c : t.text) {
          if (c == '"' || c == '\\') out += '\\';
          if (c == '\n') { out += "\\n"; continue; }
          if (c == '\t') { out += "\\t"; continue; }
          if (c == '\r') { out += "\\r"; continue; }
          out += c;
        }
        out += '"';
      } else {
        out += t.text;
      }
    }
    return out;
  }

  StmtPtr parse_set() {
    auto s = mkstmt(Stmt::Kind::Set);
    std::string rest = after_word(n_[pos_].content); ++pos_;
    auto toks = tokenize_expr(rest);
    ExprParser p(toks);
    // target: ident or ident.ident
    auto target = mkexpr(Expr::Kind::Ident);
    target->name = p.expect_ident();
    if (p.eat(".")) {
      auto a = mkexpr(Expr::Kind::Attr);
      a->obj = std::move(target); a->name = p.expect_ident();
      s->target = std::move(a);
    } else {
      s->target = std::move(target);
    }
    if (p.at_end()) {
      // Block capture: {% set x %} ... {% endset %} renders the body to a string.
      s->body = parse_body({"endset"});
      if (pos_ >= n_.size() || first_word(n_[pos_].content) != "endset") fail("expected endset");
      ++pos_;
      return s;
    }
    p.expect("=");
    // value is the remainder
    std::string val_src = rest_after_eq(rest);
    s->expr = parse_expr(val_src);
    return s;
  }

  static std::string rest_after_eq(const std::string& s) {
    auto toks = tokenize_expr(s);
    for (std::size_t k = 0; k < toks.size(); ++k) {
      if (toks[k].kind == TokKind::Op && toks[k].text == "=") return join_tokens(toks, k + 1);
    }
    fail("expected '=' in set");
  }

  StmtPtr parse_macro() {
    auto s = mkstmt(Stmt::Kind::Macro);
    std::string rest = after_word(n_[pos_].content); ++pos_;
    auto toks = tokenize_expr(rest);
    ExprParser p(toks);
    s->name = p.expect_ident();
    p.expect("(");
    if (!p.eat(")")) {
      for (;;) {
        std::string param = p.expect_ident();
        s->params.push_back(param);
        if (p.eat("=")) s->defaults.push_back(p.ternary());
        else s->defaults.push_back(nullptr);
        if (p.eat(",")) continue;
        p.expect(")");
        break;
      }
    }
    s->body = parse_body({"endmacro"});
    if (pos_ >= n_.size() || first_word(n_[pos_].content) != "endmacro") fail("expected endmacro");
    ++pos_;
    return s;
  }

  std::vector<RawNode> n_;
  std::size_t pos_ = 0;
};

// ---------------------------------------------------------------------------------------- Evaluator

struct Context {
  std::vector<Dict> scopes;
  std::string* out = nullptr;

  Value* find(const std::string& name) {
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
      if (Value* v = dict_find_mut(*it, name)) return v;
    }
    return nullptr;
  }
  void set(const std::string& name, Value v) { dict_set(scopes.back(), name, std::move(v)); }
};

std::string strip_ws(const std::string& s) {
  auto cps = un::decode_utf8(s);
  std::size_t b = 0, e = cps.size();
  while (b < e && un::is_whitespace(cps[b])) ++b;
  while (e > b && un::is_whitespace(cps[e - 1])) --e;
  return un::encode_utf8(std::u32string_view(cps.data() + b, e - b));
}

std::string upper_ascii(const std::string& s) {
  std::string r = s;
  for (char& c : r) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  return r;
}
std::string lower_ascii(const std::string& s) {
  std::string r = s;
  for (char& c : r) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return r;
}

class Evaluator {
 public:
  explicit Evaluator(const Body& root) : root_(root) {}

  std::string render(const Value& messages, const Dict& context) {
    std::string out;
    Context ctx;
    ctx.out = &out;
    Dict root_scope = context;
    dict_set(root_scope, "messages", messages);
    ctx.scopes.push_back(std::move(root_scope));
    exec_body(root_, ctx);
    return out;
  }

 private:
  const Body& root_;

  void exec_body(const Body& body, Context& ctx) {
    for (const auto& s : body) exec_stmt(*s, ctx);
  }

  void exec_stmt(const Stmt& s, Context& ctx) {
    switch (s.kind) {
      case Stmt::Kind::Text: *ctx.out += s.text; break;
      case Stmt::Kind::Output: *ctx.out += to_str(eval(*s.expr, ctx)); break;
      case Stmt::Kind::If: {
        bool done = false;
        for (const auto& br : s.branches) {
          if (truthy(eval(*br.first, ctx))) { exec_body(br.second, ctx); done = true; break; }
        }
        if (!done) exec_body(s.else_body, ctx);
        break;
      }
      case Stmt::Kind::For: exec_for(s, ctx); break;
      case Stmt::Kind::Set: exec_set(s, ctx); break;
      case Stmt::Kind::Macro: exec_macro(s, ctx); break;
    }
  }

  List to_iterable(const Value& v) {
    if (v.kind == Value::Kind::List) return *v.list;
    if (v.kind == Value::Kind::Dict) {
      List keys;
      for (const auto& kv : *v.dict) keys.push_back(Value::string(kv.first));
      return keys;
    }
    if (v.kind == Value::Kind::String) {
      List chars;
      auto cps = un::decode_utf8(v.s);
      for (char32_t c : cps) chars.push_back(Value::string(un::encode_utf8(std::u32string_view(&c, 1))));
      return chars;
    }
    if (v.kind == Value::Kind::Undefined || v.kind == Value::Kind::None) return {};
    fail("value is not iterable");
  }

  void exec_for(const Stmt& s, Context& ctx) {
    Value iter = eval(*s.expr, ctx);
    List items = to_iterable(iter);
    if (items.empty()) { exec_body(s.else_body, ctx); return; }
    ctx.scopes.emplace_back();
    const std::size_t n = items.size();
    for (std::size_t idx = 0; idx < n; ++idx) {
      Dict& scope = ctx.scopes.back();
      scope.clear();
      if (s.vars.size() == 1) {
        dict_set(scope, s.vars[0], items[idx]);
      } else {
        if (items[idx].kind != Value::Kind::List || items[idx].list->size() != s.vars.size())
          fail("cannot unpack for-loop item");
        for (std::size_t k = 0; k < s.vars.size(); ++k) dict_set(scope, s.vars[k], (*items[idx].list)[k]);
      }
      Dict loop;
      dict_set(loop, "index0", Value::integer(static_cast<std::int64_t>(idx)));
      dict_set(loop, "index", Value::integer(static_cast<std::int64_t>(idx + 1)));
      dict_set(loop, "first", Value::boolean(idx == 0));
      dict_set(loop, "last", Value::boolean(idx + 1 == n));
      dict_set(loop, "length", Value::integer(static_cast<std::int64_t>(n)));
      dict_set(loop, "previtem", idx > 0 ? items[idx - 1] : Value::undefined());
      dict_set(loop, "nextitem", idx + 1 < n ? items[idx + 1] : Value::undefined());
      dict_set(scope, "loop", Value::make_dict(std::move(loop)));
      exec_body(s.body, ctx);
    }
    ctx.scopes.pop_back();
  }

  void exec_set(const Stmt& s, Context& ctx) {
    Value v = s.expr ? eval(*s.expr, ctx) : Value::string(capture_body(s.body, ctx));
    if (s.target->kind == Expr::Kind::Ident) {
      ctx.set(s.target->name, std::move(v));
    } else if (s.target->kind == Expr::Kind::Attr) {
      Value obj = eval(*s.target->obj, ctx);
      if (obj.kind != Value::Kind::Namespace) fail("can only set attributes on a namespace");
      dict_set(obj.ns->fields, s.target->name, std::move(v));
    } else {
      fail("unsupported set target");
    }
  }

  std::string capture_body(const Body& body, Context& ctx) {
    Context sub;
    std::string out;
    sub.out = &out;
    sub.scopes = ctx.scopes;
    exec_body(body, sub);
    return out;
  }

  void exec_macro(const Stmt& s, Context& ctx) {
    auto m = std::make_shared<MacroData>();
    m->name = s.name;
    m->params = s.params;
    for (const auto& d : s.defaults) m->defaults.push_back(d ? clone_expr(*d) : nullptr);
    m->body = &s.body;
    m->closure = ctx.scopes;
    ctx.set(s.name, Value::make_macro(std::move(m)));
  }

  static ExprPtr clone_expr(const Expr& e) {
    auto c = std::make_unique<Expr>();
    c->kind = e.kind; c->value = e.value; c->name = e.name; c->op = e.op; c->negated = e.negated;
    if (e.obj) c->obj = clone_expr(*e.obj);
    if (e.lhs) c->lhs = clone_expr(*e.lhs);
    if (e.rhs) c->rhs = clone_expr(*e.rhs);
    if (e.cond) c->cond = clone_expr(*e.cond);
    if (e.then_e) c->then_e = clone_expr(*e.then_e);
    if (e.else_e) c->else_e = clone_expr(*e.else_e);
    if (e.start) c->start = clone_expr(*e.start);
    if (e.stop) c->stop = clone_expr(*e.stop);
    if (e.step) c->step = clone_expr(*e.step);
    if (e.index) c->index = clone_expr(*e.index);
    for (const auto& it : e.items) c->items.push_back(clone_expr(*it));
    for (const auto& kw : e.kwargs) c->kwargs.emplace_back(kw.first, clone_expr(*kw.second));
    for (const auto& pr : e.pairs) c->pairs.emplace_back(clone_expr(*pr.first), clone_expr(*pr.second));
    return c;
  }

  Value call_macro(const MacroData& m, const std::vector<Value>& args, const std::vector<std::pair<std::string, Value>>& kwargs, Context& ctx) {
    Context mctx;
    std::string out;
    mctx.out = &out;
    mctx.scopes = m.closure;
    // A macro is bound at the root scope only after its closure snapshot is taken, so it cannot see
    // itself or later siblings there. Refresh macro bindings from the caller's live root scope to
    // support recursion and mutual recursion (format_parameters / format_argument).
    if (!ctx.scopes.empty() && !mctx.scopes.empty()) {
      Dict& croot = mctx.scopes.front();
      for (const auto& kv : ctx.scopes.front())
        if (kv.second.kind == Value::Kind::Macro) dict_set(croot, kv.first, kv.second);
    }
    Dict param_scope;
    for (std::size_t k = 0; k < m.params.size(); ++k) {
      Value v = Value::undefined();
      if (k < args.size()) v = args[k];
      else {
        for (const auto& kw : kwargs) if (kw.first == m.params[k]) { v = kw.second; break; }
      }
      if (v.is_undefined() && m.defaults[k]) v = eval(*m.defaults[k], mctx);
      dict_set(param_scope, m.params[k], std::move(v));
    }
    mctx.scopes.push_back(std::move(param_scope));
    exec_body(*m.body, mctx);
    return Value::string(out);
  }

  Value eval(const Expr& e, Context& ctx) {
    switch (e.kind) {
      case Expr::Kind::Literal: return e.value;
      case Expr::Kind::Ident: {
        if (Value* v = ctx.find(e.name)) return *v;
        return Value::undefined();
      }
      case Expr::Kind::Attr: return eval_attr(e, ctx);
      case Expr::Kind::Subscript: return eval_subscript(e, ctx);
      case Expr::Kind::Slice: return eval_slice(e, ctx);
      case Expr::Kind::Call: return eval_call(e, ctx);
      case Expr::Kind::Filter: return eval_filter(e, ctx);
      case Expr::Kind::Test: return eval_test(e, ctx);
      case Expr::Kind::Binary: return eval_binary(e, ctx);
      case Expr::Kind::Unary: return eval_unary(e, ctx);
      case Expr::Kind::Conditional: {
        if (truthy(eval(*e.cond, ctx))) return eval(*e.then_e, ctx);
        return e.else_e ? eval(*e.else_e, ctx) : Value::undefined();
      }
      case Expr::Kind::ListLit: {
        List l;
        for (const auto& it : e.items) l.push_back(eval(*it, ctx));
        return Value::make_list(std::move(l));
      }
      case Expr::Kind::TupleLit: {
        List l;
        for (const auto& it : e.items) l.push_back(eval(*it, ctx));
        return Value::make_list(std::move(l));
      }
      case Expr::Kind::DictLit: {
        Dict d;
        for (const auto& pr : e.pairs) {
          Value k = eval(*pr.first, ctx);
          Value v = eval(*pr.second, ctx);
          dict_set(d, to_str(k), std::move(v));
        }
        return Value::make_dict(std::move(d));
      }
    }
    return Value::undefined();
  }

  Value eval_attr(const Expr& e, Context& ctx) {
    Value o = eval(*e.obj, ctx);
    if (o.kind == Value::Kind::Dict) {
      if (const Value* v = dict_find(*o.dict, e.name)) return *v;
      return Value::undefined();
    }
    if (o.kind == Value::Kind::Namespace) {
      if (const Value* v = dict_find(o.ns->fields, e.name)) return *v;
      return Value::undefined();
    }
    return Value::undefined();
  }

  Value eval_subscript(const Expr& e, Context& ctx) {
    Value o = eval(*e.obj, ctx);
    Value idx = eval(*e.index, ctx);
    if (o.kind == Value::Kind::Dict) {
      if (const Value* v = dict_find(*o.dict, to_str(idx))) return *v;
      return Value::undefined();
    }
    if (o.kind == Value::Kind::List) {
      if (idx.kind != Value::Kind::Int) fail("list index must be an integer");
      std::int64_t k = idx.i;
      if (k < 0) k += static_cast<std::int64_t>(o.list->size());
      if (k < 0 || static_cast<std::size_t>(k) >= o.list->size()) return Value::undefined();
      return (*o.list)[static_cast<std::size_t>(k)];
    }
    if (o.kind == Value::Kind::String) {
      auto cps = un::decode_utf8(o.s);
      if (idx.kind != Value::Kind::Int) fail("string index must be an integer");
      std::int64_t k = idx.i;
      if (k < 0) k += static_cast<std::int64_t>(cps.size());
      if (k < 0 || static_cast<std::size_t>(k) >= cps.size()) return Value::undefined();
      return Value::string(un::encode_utf8(std::u32string_view(&cps[static_cast<std::size_t>(k)], 1)));
    }
    return Value::undefined();
  }

  Value eval_slice(const Expr& e, Context& ctx) {
    Value o = eval(*e.obj, ctx);
    auto get_int = [&](const ExprPtr& p, std::int64_t def) -> std::int64_t {
      if (!p) return def;
      Value v = eval(*p, ctx);
      if (v.kind == Value::Kind::Int) return v.i;
      if (v.is_none() || v.is_undefined()) return def;
      fail("slice bound must be an integer");
    };
    if (o.kind == Value::Kind::List) {
      std::int64_t n = static_cast<std::int64_t>(o.list->size());
      std::int64_t step = get_int(e.step, 1);
      if (step == 0) fail("slice step cannot be zero");
      std::int64_t start = get_int(e.start, step > 0 ? 0 : n - 1);
      std::int64_t stop = get_int(e.stop, step > 0 ? n : -1);
      if (start < 0) start += n;
      if (stop < 0 && e.stop) stop += n;
      List out;
      if (step > 0) {
        start = std::max<std::int64_t>(0, std::min(start, n));
        stop = std::max<std::int64_t>(0, std::min(stop, n));
        for (std::int64_t k = start; k < stop; k += step) out.push_back((*o.list)[static_cast<std::size_t>(k)]);
      } else {
        start = std::max<std::int64_t>(-1, std::min(start, n - 1));
        stop = std::max<std::int64_t>(-1, std::min(stop, n - 1));
        for (std::int64_t k = start; k > stop; k += step) out.push_back((*o.list)[static_cast<std::size_t>(k)]);
      }
      return Value::make_list(std::move(out));
    }
    if (o.kind == Value::Kind::String) {
      auto cps = un::decode_utf8(o.s);
      std::int64_t n = static_cast<std::int64_t>(cps.size());
      std::int64_t step = get_int(e.step, 1);
      if (step == 0) fail("slice step cannot be zero");
      std::int64_t start = get_int(e.start, step > 0 ? 0 : n - 1);
      std::int64_t stop = get_int(e.stop, step > 0 ? n : -1);
      if (start < 0) start += n;
      if (stop < 0 && e.stop) stop += n;
      std::u32string out;
      if (step > 0) {
        start = std::max<std::int64_t>(0, std::min(start, n));
        stop = std::max<std::int64_t>(0, std::min(stop, n));
        for (std::int64_t k = start; k < stop; k += step) out += cps[static_cast<std::size_t>(k)];
      } else {
        start = std::max<std::int64_t>(-1, std::min(start, n - 1));
        stop = std::max<std::int64_t>(-1, std::min(stop, n - 1));
        for (std::int64_t k = start; k > stop; k += step) out += cps[static_cast<std::size_t>(k)];
      }
      return Value::string(un::encode_utf8(out));
    }
    fail("value is not sliceable");
  }

  Value eval_call(const Expr& e, Context& ctx) {
    std::vector<Value> args;
    for (const auto& a : e.items) args.push_back(eval(*a, ctx));
    std::vector<std::pair<std::string, Value>> kwargs;
    for (const auto& kw : e.kwargs) kwargs.emplace_back(kw.first, eval(*kw.second, ctx));

    if (e.obj->kind == Expr::Kind::Ident) {
      const std::string& name = e.obj->name;
      if (name == "namespace") {
        auto ns = std::make_shared<NamespaceData>();
        for (const auto& kw : kwargs) dict_set(ns->fields, kw.first, kw.second);
        return Value::make_ns(std::move(ns));
      }
      if (name == "raise_exception") {
        std::string msg = args.empty() ? "template error" : to_str(args[0]);
        fail(msg);
      }
      if (name == "range") {
        std::int64_t start = 0, stop = 0, step = 1;
        if (args.size() == 1) stop = args[0].i;
        else if (args.size() == 2) { start = args[0].i; stop = args[1].i; }
        else if (args.size() == 3) { start = args[0].i; stop = args[1].i; step = args[2].i; }
        else fail("range: expected 1 to 3 arguments");
        if (step == 0) fail("range: step must not be zero");
        List out;
        if (step > 0) for (std::int64_t k = start; k < stop; k += step) out.push_back(Value::integer(k));
        else for (std::int64_t k = start; k > stop; k += step) out.push_back(Value::integer(k));
        return Value::make_list(std::move(out));
      }
      if (Value* v = ctx.find(name)) {
        if (v->kind == Value::Kind::Macro) return call_macro(*v->macro, args, kwargs, ctx);
      }
      fail("unknown function '" + name + "'");
    }
    if (e.obj->kind == Expr::Kind::Attr) {
      Value obj = eval(*e.obj->obj, ctx);
      const std::string& m = e.obj->name;
      if (obj.kind == Value::Kind::String) return string_method(obj.s, m, args);
      if (obj.kind == Value::Kind::Dict) return dict_method(*obj.dict, m, args);
      if (obj.kind == Value::Kind::Macro) return call_macro(*obj.macro, args, kwargs, ctx);
      fail("unsupported method call '" + m + "'");
    }
    Value fn = eval(*e.obj, ctx);
    if (fn.kind == Value::Kind::Macro) return call_macro(*fn.macro, args, kwargs, ctx);
    fail("value is not callable");
  }

  Value string_method(const std::string& s, const std::string& m, const std::vector<Value>& args) {
    auto arg_str = [&](std::size_t k, const std::string& def) -> std::string {
      return k < args.size() ? to_str(args[k]) : def;
    };
    if (m == "startswith") return Value::boolean(s.compare(0, arg_str(0, "").size(), arg_str(0, "")) == 0);
    if (m == "endswith") {
      std::string suf = arg_str(0, "");
      return Value::boolean(s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0);
    }
    if (m == "strip" || m == "lstrip" || m == "rstrip") {
      // Python str.strip([chars]): with chars, strip only that codepoint set; without, strip whitespace.
      const bool has_chars = !args.empty() && args[0].kind != Value::Kind::None && args[0].kind != Value::Kind::Undefined;
      const std::u32string set = has_chars ? un::decode_utf8(to_str(args[0])) : std::u32string();
      auto cps = un::decode_utf8(s);
      auto in_set = [&](char32_t c) { return has_chars ? set.find(c) != std::u32string::npos : un::is_whitespace(c); };
      std::size_t b = 0, e = cps.size();
      if (m != "rstrip") while (b < e && in_set(cps[b])) ++b;
      if (m != "lstrip") while (e > b && in_set(cps[e - 1])) --e;
      return Value::string(un::encode_utf8(std::u32string_view(cps.data() + b, e - b)));
    }
    if (m == "upper") return Value::string(upper_ascii(s));
    if (m == "lower") return Value::string(lower_ascii(s));
    if (m == "split") {
      std::string sep = arg_str(0, "");
      List parts;
      if (sep.empty()) {
        // split on whitespace runs, dropping empties (Python str.split())
        auto cps = un::decode_utf8(s);
        std::u32string cur;
        for (char32_t c : cps) {
          if (un::is_whitespace(c)) { if (!cur.empty()) { parts.push_back(Value::string(un::encode_utf8(cur))); cur.clear(); } }
          else cur += c;
        }
        if (!cur.empty()) parts.push_back(Value::string(un::encode_utf8(cur)));
      } else {
        std::size_t start = 0;
        for (;;) {
          std::size_t hit = s.find(sep, start);
          if (hit == std::string::npos) { parts.push_back(Value::string(s.substr(start))); break; }
          parts.push_back(Value::string(s.substr(start, hit - start)));
          start = hit + sep.size();
        }
      }
      return Value::make_list(std::move(parts));
    }
    if (m == "replace") {
      std::string from = arg_str(0, ""), to = arg_str(1, "");
      if (from.empty()) return Value::string(s);
      std::string out; std::size_t start = 0;
      for (;;) {
        std::size_t hit = s.find(from, start);
        if (hit == std::string::npos) { out += s.substr(start); break; }
        out += s.substr(start, hit - start); out += to; start = hit + from.size();
      }
      return Value::string(out);
    }
    fail("unsupported string method '" + m + "'");
  }

  Value dict_method(const Dict& d, const std::string& m, const std::vector<Value>& args) {
    if (m == "items") {
      List out;
      for (const auto& kv : d) { List pair; pair.push_back(Value::string(kv.first)); pair.push_back(kv.second); out.push_back(Value::make_list(std::move(pair))); }
      return Value::make_list(std::move(out));
    }
    if (m == "keys") {
      List out; for (const auto& kv : d) out.push_back(Value::string(kv.first));
      return Value::make_list(std::move(out));
    }
    if (m == "values") {
      List out; for (const auto& kv : d) out.push_back(kv.second);
      return Value::make_list(std::move(out));
    }
    if (m == "get") {
      std::string key = args.empty() ? "" : to_str(args[0]);
      if (const Value* v = dict_find(d, key)) return *v;
      return args.size() > 1 ? args[1] : Value::none();
    }
    fail("unsupported dict method '" + m + "'");
  }

  Value eval_filter(const Expr& e, Context& ctx) {
    Value v = eval(*e.obj, ctx);
    std::vector<Value> args;
    for (const auto& a : e.items) args.push_back(eval(*a, ctx));
    return apply_filter(e.name, std::move(v), args, ctx);
  }

  Value apply_filter(const std::string& f, Value v, const std::vector<Value>& args, Context& ctx) {
    if (f == "trim") return Value::string(strip_ws(to_str(v)));
    if (f == "string") return Value::string(to_str(v));
    if (f == "safe") return v;
    if (f == "upper") return Value::string(upper_ascii(to_str(v)));
    if (f == "lower") return Value::string(lower_ascii(to_str(v)));
    if (f == "length") {
      if (v.kind == Value::Kind::String) return Value::integer(static_cast<std::int64_t>(un::decode_utf8(v.s).size()));
      if (v.kind == Value::Kind::List) return Value::integer(static_cast<std::int64_t>(v.list->size()));
      if (v.kind == Value::Kind::Dict) return Value::integer(static_cast<std::int64_t>(v.dict->size()));
      fail("length: unsupported value");
    }
    if (f == "list") return Value::make_list(to_iterable(v));
    if (f == "default") {
      // Jinja default(default_value='', boolean=False): the boolean flag is the SECOND argument.
      bool boolean = args.size() > 1 && args[1].kind == Value::Kind::Bool && args[1].b;
      bool use_default = v.is_undefined() || (boolean && !truthy(v));
      if (use_default) return args.empty() ? Value::string("") : args[0];
      return v;
    }
    if (f == "items") {
      if (v.kind != Value::Kind::Dict) fail("items: expected a mapping");
      return dict_method(*v.dict, "items", {});
    }
    if (f == "tojson") return Value::string(tojson(v));
    if (f == "dictsort") {
      if (v.kind != Value::Kind::Dict) fail("dictsort: expected a mapping");
      bool case_sensitive = !args.empty() && args[0].kind == Value::Kind::Bool && args[0].b;
      std::string by = args.size() > 1 ? to_str(args[1]) : "key";
      if (by != "key") fail("dictsort: only by='key' is supported");
      const Dict& d = *v.dict;
      std::vector<std::size_t> idx(d.size());
      for (std::size_t k = 0; k < idx.size(); ++k) idx[k] = k;
      auto key_of = [&](std::size_t k) { return case_sensitive ? d[k].first : lower_ascii(d[k].first); };
      std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return key_of(a) < key_of(b); });
      List out;
      for (std::size_t k : idx) {
        List pair;
        pair.push_back(Value::string(d[k].first));
        pair.push_back(d[k].second);
        out.push_back(Value::make_list(std::move(pair)));
      }
      return Value::make_list(std::move(out));
    }
    if (f == "map") {
      if (args.empty() || args[0].kind != Value::Kind::String) fail("map: expected a filter name");
      std::string fname = args[0].s;
      std::vector<Value> fargs(args.begin() + 1, args.end());
      List out;
      for (const auto& it : to_iterable(v)) out.push_back(apply_filter(fname, it, fargs, ctx));
      return Value::make_list(std::move(out));
    }
    fail("unsupported filter '" + f + "'");
  }

  Value eval_test(const Expr& e, Context& ctx) {
    Value v = eval(*e.obj, ctx);
    const std::string& t = e.name;
    bool r = false;
    if (t == "string") r = v.kind == Value::Kind::String;
    else if (t == "iterable") r = v.kind == Value::Kind::List || v.kind == Value::Kind::Dict || v.kind == Value::Kind::String;
    else if (t == "mapping") r = v.kind == Value::Kind::Dict || v.kind == Value::Kind::Namespace;
    else if (t == "none") r = v.kind == Value::Kind::None;
    else if (t == "undefined") r = v.kind == Value::Kind::Undefined;
    else if (t == "defined") r = v.kind != Value::Kind::Undefined;
    else if (t == "sequence") r = v.kind == Value::Kind::List || v.kind == Value::Kind::String;
    else if (t == "boolean") r = v.kind == Value::Kind::Bool;
    else if (t == "true") r = v.kind == Value::Kind::Bool && v.b;
    else if (t == "false") r = v.kind == Value::Kind::Bool && !v.b;
    else if (t == "number") r = v.kind == Value::Kind::Int || v.kind == Value::Kind::Float;
    else fail("unsupported test '" + t + "'");
    return Value::boolean(e.negated ? !r : r);
  }

  Value eval_binary(const Expr& e, Context& ctx) {
    const std::string& op = e.op;
    if (op == "and") { Value a = eval(*e.lhs, ctx); return truthy(a) ? eval(*e.rhs, ctx) : a; }
    if (op == "or") { Value a = eval(*e.lhs, ctx); return truthy(a) ? a : eval(*e.rhs, ctx); }
    Value a = eval(*e.lhs, ctx);
    Value b = eval(*e.rhs, ctx);
    if (op == "==") return Value::boolean(values_equal(a, b));
    if (op == "!=") return Value::boolean(!values_equal(a, b));
    if (op == "in" || op == "not in") {
      bool found = false;
      if (b.kind == Value::Kind::Dict) found = dict_find(*b.dict, to_str(a)) != nullptr;
      else if (b.kind == Value::Kind::List) { for (const auto& it : *b.list) if (values_equal(it, a)) { found = true; break; } }
      else if (b.kind == Value::Kind::String) found = to_str(a).empty() || b.s.find(to_str(a)) != std::string::npos;
      else fail("'in' requires a container");
      return Value::boolean(op == "in" ? found : !found);
    }
    if (op == "~") return Value::string(to_str(a) + to_str(b));
    if (op == "+") {
      if (a.kind == Value::Kind::String && b.kind == Value::Kind::String) return Value::string(a.s + b.s);
      if (a.kind == Value::Kind::List && b.kind == Value::Kind::List) { List l = *a.list; for (const auto& it : *b.list) l.push_back(it); return Value::make_list(std::move(l)); }
      if (a.kind == Value::Kind::Int && b.kind == Value::Kind::Int) return Value::integer(a.i + b.i);
      return Value::floating(num(a) + num(b));
    }
    if (op == "-") { if (a.kind == Value::Kind::Int && b.kind == Value::Kind::Int) return Value::integer(a.i - b.i); return Value::floating(num(a) - num(b)); }
    if (op == "*") { if (a.kind == Value::Kind::Int && b.kind == Value::Kind::Int) return Value::integer(a.i * b.i); return Value::floating(num(a) * num(b)); }
    if (op == "%") { return Value::integer(a.i % b.i); }
    if (op == "/") return Value::floating(num(a) / num(b));
    if (op == "//") { if (a.kind == Value::Kind::Int && b.kind == Value::Kind::Int) return Value::integer(a.i / b.i); return Value::floating(std::floor(num(a) / num(b))); }
    if (op == "<" || op == ">" || op == "<=" || op == ">=") {
      if (a.kind == Value::Kind::String && b.kind == Value::Kind::String) {
        int c = a.s.compare(b.s);
        return Value::boolean(op == "<" ? c < 0 : op == ">" ? c > 0 : op == "<=" ? c <= 0 : c >= 0);
      }
      double x = num(a), y = num(b);
      return Value::boolean(op == "<" ? x < y : op == ">" ? x > y : op == "<=" ? x <= y : x >= y);
    }
    fail("unsupported operator '" + op + "'");
  }

  static double num(const Value& v) {
    if (v.kind == Value::Kind::Int) return static_cast<double>(v.i);
    if (v.kind == Value::Kind::Float) return v.f;
    fail("expected a number");
  }

  Value eval_unary(const Expr& e, Context& ctx) {
    Value v = eval(*e.obj, ctx);
    if (e.op == "not") return Value::boolean(!truthy(v));
    if (e.op == "-") { if (v.kind == Value::Kind::Int) return Value::integer(-v.i); return Value::floating(-num(v)); }
    if (e.op == "+") return v;
    fail("unsupported unary operator");
  }
};

// ------------------------------------------------------------------------------------- ChatTemplate

std::string read_file(const std::filesystem::path& p) {
  std::FILE* f = std::fopen(p.string().c_str(), "rb");
  if (!f) fail("cannot open '" + p.string() + "'");
  std::string data;
  char buf[65536];
  std::size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) data.append(buf, n);
  std::fclose(f);
  return data;
}

}  // namespace

struct ChatTemplate::Impl {
  Body root;
};

ChatTemplate::ChatTemplate() = default;
ChatTemplate::~ChatTemplate() = default;
ChatTemplate::ChatTemplate(const ChatTemplate&) = default;
ChatTemplate& ChatTemplate::operator=(const ChatTemplate&) = default;
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;

Result<ChatTemplate> ChatTemplate::from_string(std::string_view template_text) {
  try {
    auto nodes = lex(template_text);
    apply_whitespace(nodes);
    TemplateParser parser(std::move(nodes));
    ChatTemplate ct;
    ct.impl_ = std::make_shared<Impl>();
    ct.impl_->root = parser.parse();
    return ct;
  } catch (const JinjaError& e) {
    return make_error(Errc::Unsupported, std::string("chat template: ") + e.what());
  } catch (const std::exception& e) {
    return make_error(Errc::Internal, std::string("chat template: ") + e.what());
  }
}

Result<ChatTemplate> ChatTemplate::from_file(const std::filesystem::path& path) {
  try {
    std::string data = read_file(path);
    std::string ext = path.extension().string();
    std::string tmpl;
    if (ext == ".jinja" || ext == ".j2" || ext == ".txt") {
      tmpl = data;
    } else {
      auto j = json::parse(data);
      if (!j) return make_error(j.error().code, "chat template file '" + path.string() + "': " + j.error().message);
      const json::Value* ct = j->find("chat_template");
      if (!ct || !ct->is_string()) return make_error(Errc::Unsupported, "no chat_template string in '" + path.string() + "'");
      tmpl = ct->as_string();
    }
    return from_string(tmpl);
  } catch (const JinjaError& e) {
    return make_error(Errc::Unsupported, std::string("chat template: ") + e.what());
  } catch (const std::exception& e) {
    return make_error(Errc::Internal, std::string("chat template: ") + e.what());
  }
}

Result<std::string> ChatTemplate::render(const json::Value& messages, const json::Value& context) const {
  if (!impl_) return make_error(Errc::InvalidArgument, "chat template not loaded");
  try {
    Value msgs = from_json(messages);
    Dict ctx;
    if (context.is_object()) {
      for (const auto& m : context.as_object()) ctx.emplace_back(m.key, from_json(m.value));
    }
    Evaluator ev(impl_->root);
    return ev.render(msgs, ctx);
  } catch (const JinjaError& e) {
    return make_error(Errc::Unsupported, std::string("chat template render: ") + e.what());
  } catch (const std::exception& e) {
    return make_error(Errc::Internal, std::string("chat template render: ") + e.what());
  }
}

}  // namespace zethus::tokenizers