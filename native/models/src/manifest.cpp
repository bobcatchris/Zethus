#include "zethus/models/manifest.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <system_error>

#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

namespace fs = std::filesystem;

const ManifestComponent* Manifest::find(std::string_view id) const noexcept {
  for (const ManifestComponent& c : components) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

// ------------------------------------------------------------------------------------------ parsing

namespace {

Error bad(const std::string& where, const std::string& what) {
  return make_error(Errc::Corrupt, "manifest: " + where + ": " + what);
}

bool is_hex_digest(const std::string& s) {
  if (s.size() != 64) return false;
  return std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool is_safe_relative_path(const std::string& p) {
  if (p.empty() || p.front() == '/' || p.find('\\') != std::string::npos || p.find(':') != std::string::npos) {
    return false;
  }
  std::size_t pos = 0;
  while (pos <= p.size()) {
    const std::size_t slash = p.find('/', pos);
    const std::string_view part =
        std::string_view(p).substr(pos, (slash == std::string::npos ? p.size() : slash) - pos);
    if (part.empty() || part == "." || part == "..") return false;
    if (slash == std::string::npos) break;
    pos = slash + 1;
  }
  return true;
}

// Typed field access on an object; finish() rejects any key outside the allowed set.
class Fields {
 public:
  Fields(const json::Value& object, std::string where, std::vector<std::string_view> allowed)
      : object_(object), where_(std::move(where)), allowed_(std::move(allowed)) {}

  Result<std::string> text(std::string_view key, bool required = true) const {
    const json::Value* v = object_.find(key);
    if (v == nullptr) {
      if (!required) return std::string();
      return bad(where_, "missing field '" + std::string(key) + "'");
    }
    if (!v->is_string()) return bad(where_, "field '" + std::string(key) + "' is not a string");
    return v->as_string();
  }

  Result<std::uint64_t> number(std::string_view key) const {
    const json::Value* v = object_.find(key);
    if (v == nullptr) return bad(where_, "missing field '" + std::string(key) + "'");
    if (!v->is_number() || !v->as_number().fits_u64) {
      return bad(where_, "field '" + std::string(key) + "' is not a non-negative integer");
    }
    return v->as_number().u64;
  }

  Result<bool> boolean(std::string_view key) const {
    const json::Value* v = object_.find(key);
    if (v == nullptr) return bad(where_, "missing field '" + std::string(key) + "'");
    if (!v->is_bool()) return bad(where_, "field '" + std::string(key) + "' is not a boolean");
    return v->as_bool();
  }

  Status finish() const {
    for (const json::Member& m : object_.as_object()) {
      if (std::find(allowed_.begin(), allowed_.end(), std::string_view(m.key)) == allowed_.end()) {
        return bad(where_, "unknown field '" + m.key + "'");
      }
    }
    return {};
  }

 private:
  const json::Value& object_;
  std::string where_;
  std::vector<std::string_view> allowed_;
};

#define ZT_TRY_ASSIGN(var, expr)                    \
  auto var##_r = (expr);                            \
  if (!var##_r) return std::move(var##_r).take_error(); \
  auto& var = var##_r.value()

Result<ManifestComponent> parse_component(const json::Value& v, std::size_t index) {
  const std::string where = strf("components[%zu]", index);
  if (!v.is_object()) return bad(where, "is not an object");
  const Fields f(v, where,
                 {"id", "path", "rule", "file_size", "tensor_count", "tensor_table_sha256", "binding_count",
                  "binding_table_sha256", "skipped", "passthrough", "config_sha256", "file_sha256"});
  if (Status s = f.finish(); !s) return s.error();

  ManifestComponent c;
  { ZT_TRY_ASSIGN(x, f.text("id")); c.id = x; }
  { ZT_TRY_ASSIGN(x, f.text("path")); c.path = x; }
  { ZT_TRY_ASSIGN(x, f.text("rule")); c.rule = x; }
  { ZT_TRY_ASSIGN(x, f.number("file_size")); c.file_size = x; }
  {
    ZT_TRY_ASSIGN(x, f.number("tensor_count"));
    if (x > 0xFFFFFFFFull) return bad(where, "tensor_count is out of range");
    c.tensor_count = static_cast<std::uint32_t>(x);
  }
  { ZT_TRY_ASSIGN(x, f.text("tensor_table_sha256")); c.tensor_table_sha256 = x; }
  {
    ZT_TRY_ASSIGN(x, f.number("binding_count"));
    if (x > 0xFFFFFFFFull) return bad(where, "binding_count is out of range");
    c.binding_count = static_cast<std::uint32_t>(x);
  }
  { ZT_TRY_ASSIGN(x, f.text("binding_table_sha256")); c.binding_table_sha256 = x; }
  {
    ZT_TRY_ASSIGN(x, f.number("skipped"));
    if (x > 0xFFFFFFFFull) return bad(where, "skipped is out of range");
    c.skipped = static_cast<std::uint32_t>(x);
  }
  { ZT_TRY_ASSIGN(x, f.boolean("passthrough")); c.passthrough = x; }
  { ZT_TRY_ASSIGN(x, f.text("config_sha256")); c.config_sha256 = x; }
  { ZT_TRY_ASSIGN(x, f.text("file_sha256", false)); c.file_sha256 = x; }

  if (c.id.empty()) return bad(where, "id is empty");
  if (!is_safe_relative_path(c.path)) {
    return bad(where, "path '" + c.path + "' must be a relative path with '/' separators and no '.' or '..'");
  }
  if (!is_hex_digest(c.tensor_table_sha256)) return bad(where, "tensor_table_sha256 is not 64 lowercase hex digits");
  if (!is_hex_digest(c.binding_table_sha256)) return bad(where, "binding_table_sha256 is not 64 lowercase hex digits");
  if (!c.config_sha256.empty() && !is_hex_digest(c.config_sha256)) {
    return bad(where, "config_sha256 is neither empty nor 64 lowercase hex digits");
  }
  if (!c.file_sha256.empty() && !is_hex_digest(c.file_sha256)) {
    return bad(where, "file_sha256 is neither empty nor 64 lowercase hex digits");
  }
  return c;
}

}  // namespace

Result<Manifest> parse_manifest(std::string_view json_text) {
  Result<json::Value> parsed = json::parse(json_text);
  if (!parsed) return std::move(parsed).take_error();
  const json::Value& root = parsed.value();
  if (!root.is_object()) return bad("document", "is not an object");

  Manifest m;
  const Fields top(root, "document", {"schema", "family", "note", "components"});
  if (Status s = top.finish(); !s) return s.error();
  {
    ZT_TRY_ASSIGN(x, top.text("schema"));
    if (x != kManifestSchema) {
      return bad("document", "schema is '" + x + "' but this reader understands '" + kManifestSchema + "'");
    }
    m.schema = x;
  }
  { ZT_TRY_ASSIGN(x, top.text("family")); m.family = x; }
  { ZT_TRY_ASSIGN(x, top.text("note", false)); m.note = x; }

  const json::Value* comps = root.find("components");
  if (comps == nullptr || !comps->is_array()) return bad("document", "'components' is missing or not an array");
  for (std::size_t i = 0; i < comps->as_array().size(); ++i) {
    Result<ManifestComponent> c = parse_component(comps->as_array()[i], i);
    if (!c) return std::move(c).take_error();
    if (m.find(c.value().id) != nullptr) return bad(strf("components[%zu]", i), "duplicate id '" + c.value().id + "'");
    m.components.push_back(std::move(c).value());
  }
  return m;
}

Result<Manifest> load_manifest(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::error_code ec;
    return make_error(fs::exists(path, ec) ? Errc::Io : Errc::NotFound,
                      "cannot open manifest '" + path_to_utf8(path) + "'");
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<Manifest> m = parse_manifest(text);
  if (!m) {
    Error e = std::move(m).take_error();
    e.message += " (in " + path_to_utf8(path) + ")";
    return e;
  }
  return m;
}

std::string manifest_to_json(const Manifest& manifest) {
  json::Writer w(true, 2);
  w.begin_object();
  w.key("schema").value(manifest.schema);
  w.key("family").value(manifest.family);
  w.key("note").value(manifest.note);
  w.key("components").begin_array();
  for (const ManifestComponent& c : manifest.components) {
    w.begin_object();
    w.key("id").value(c.id);
    w.key("path").value(c.path);
    w.key("rule").value(c.rule);
    w.key("file_size").value(c.file_size);
    w.key("tensor_count").value(c.tensor_count);
    w.key("tensor_table_sha256").value(c.tensor_table_sha256);
    w.key("binding_count").value(c.binding_count);
    w.key("binding_table_sha256").value(c.binding_table_sha256);
    w.key("skipped").value(c.skipped);
    w.key("passthrough").value(c.passthrough);
    w.key("config_sha256").value(c.config_sha256);
    if (!c.file_sha256.empty()) w.key("file_sha256").value(c.file_sha256);
    w.end_object();
  }
  w.end_array();
  w.end_object();
  return w.str();
}

// ------------------------------------------------------------------------------------- measuring

namespace {

// Where a checkpoint keeps the configuration it was saved with: the LTX files under "config", the text
// encoder's under "gemma_config". A file with neither has no configuration to digest.
const std::string* embedded_config(const SafetensorsIndex& index) {
  for (const char* key : {"config", "gemma_config"}) {
    if (const std::string* value = index.find_metadata(key)) return value;
  }
  return nullptr;
}

}  // namespace

Result<ManifestComponent> measure_component(std::string_view id, std::string_view relative_path, const fs::path& file,
                                            const KeyRule& rule, bool with_file_digest, const ProgressFn& progress) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(file);
  if (!opened) return std::move(opened).take_error();
  const SafetensorsIndex& index = opened->index();

  Result<BindingSet> bound = bind_tensors(rule, index);
  if (!bound) {
    Error e = std::move(bound).take_error();
    e.message += " (in " + path_to_utf8(file) + ")";
    return e;
  }

  ManifestComponent c;
  c.id = std::string(id);
  c.path = std::string(relative_path);
  c.rule = rule.name();
  c.file_size = index.file_size;
  c.tensor_count = static_cast<std::uint32_t>(index.tensors.size());
  c.tensor_table_sha256 = tensor_table_digest(index);
  c.binding_count = static_cast<std::uint32_t>(bound->bindings.size());
  c.binding_table_sha256 = binding_table_digest(*bound, index);
  c.skipped = bound->skipped;
  c.passthrough = bound->passthrough;
  if (const std::string* config = embedded_config(index)) c.config_sha256 = sha256_hex(std::string_view(*config));

  if (with_file_digest) {
    Result<std::string> d = file_digest(file, progress);
    if (!d) return std::move(d).take_error();
    c.file_sha256 = std::move(d).value();
  }
  return c;
}

std::vector<std::string> diff_components(const ManifestComponent& expected, const ManifestComponent& measured) {
  std::vector<std::string> out;
  auto text = [&](const char* what, const std::string& want, const std::string& got) {
    if (want != got) out.push_back(strf("%s: manifest has '%s', file has '%s'", what, want.c_str(), got.c_str()));
  };
  auto num = [&](const char* what, std::uint64_t want, std::uint64_t got) {
    if (want != got) {
      out.push_back(strf("%s: manifest has %llu, file has %llu", what, static_cast<unsigned long long>(want),
                         static_cast<unsigned long long>(got)));
    }
  };
  text("rule", expected.rule, measured.rule);
  num("file_size", expected.file_size, measured.file_size);
  num("tensor_count", expected.tensor_count, measured.tensor_count);
  text("tensor_table_sha256", expected.tensor_table_sha256, measured.tensor_table_sha256);
  num("binding_count", expected.binding_count, measured.binding_count);
  text("binding_table_sha256", expected.binding_table_sha256, measured.binding_table_sha256);
  num("skipped", expected.skipped, measured.skipped);
  num("passthrough", static_cast<std::uint64_t>(expected.passthrough), static_cast<std::uint64_t>(measured.passthrough));
  text("config_sha256", expected.config_sha256, measured.config_sha256);
  if (!expected.file_sha256.empty() && !measured.file_sha256.empty()) {
    text("file_sha256", expected.file_sha256, measured.file_sha256);
  }
  return out;
}

fs::path checkpoint_root(const fs::path& repo_root) {
  const char* env = std::getenv("ZETHUS_CKPTS_DIR");
  if (env != nullptr && *env != '\0') return path_from_utf8(env);
  return repo_root / "ckpts";
}

std::optional<fs::path> locate_checkpoint(const fs::path& root, std::string_view relative_path) {
  std::error_code ec;
  fs::path rel = path_from_utf8(relative_path);
  rel.make_preferred();
  const fs::path direct = root / rel;
  if (fs::is_regular_file(direct, ec)) return direct;

  const fs::path name = rel.filename();
  std::vector<fs::path> hits;
  ec.clear();
  fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
  const fs::recursive_directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code entry_ec;
    if (it->path().filename() == name && it->is_regular_file(entry_ec)) hits.push_back(it->path());
  }
  if (hits.empty()) return std::nullopt;
  std::sort(hits.begin(), hits.end());
  return hits.front();
}

std::string_view canonical_family(std::string_view key) noexcept {
  struct Alias {
    std::string_view legacy;
    std::string_view canonical;
  };
  static constexpr Alias kAliases[] = {{"ltx2_5_distilled", "ltx25_distilled"}};
  for (const Alias& alias : kAliases) {
    if (alias.legacy == key) return alias.canonical;
  }
  return key;
}

Result<Manifest> seed_ltx25_distilled(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  Manifest m;
  m.family = "ltx25_distilled";
  m.note =
      "Measured from the files present when the manifest was generated. It records structure (names, types, "
      "shapes, sizes), the key binding the loader applies, and the embedded config; it is not a licence or a "
      "provenance statement.";
  for (const ltx25::FileSpec& spec : ltx25::distilled_files()) {
    const ltx25::ComponentSpec* component = ltx25::find_component(spec.id);
    if (component == nullptr) {
      return make_error(Errc::Internal, "no key rule is defined for component '" + std::string(spec.id) + "'");
    }
    const std::optional<fs::path> file = locate_checkpoint(root, spec.path);
    if (!file) {
      return make_error(Errc::NotFound, "cannot find '" + std::string(spec.path) + "' under '" + path_to_utf8(root) + "'");
    }
    Result<ManifestComponent> c = measure_component(spec.id, spec.path, *file, ltx25::rule_for(component->component),
                                                    with_file_digest, progress);
    if (!c) return std::move(c).take_error();
    m.components.push_back(std::move(c).value());
  }
  return m;
}

std::vector<ComponentVerdict> verify_manifest(const Manifest& manifest, const fs::path& root, bool with_file_digest,
                                              const ProgressFn& progress) {
  std::vector<ComponentVerdict> out;
  for (const ManifestComponent& want : manifest.components) {
    ComponentVerdict v;
    v.id = want.id;

    const ltx25::ComponentSpec* component = ltx25::find_component(want.id);
    if (component == nullptr) {
      v.verdict = Verdict::Failed;
      v.problems.push_back("no key rule is defined for component '" + want.id + "'");
      out.push_back(std::move(v));
      continue;
    }
    const std::optional<fs::path> file = locate_checkpoint(root, want.path);
    if (!file) {
      v.verdict = Verdict::Missing;
      v.problems.push_back("'" + want.path + "' was not found under '" + path_to_utf8(root) + "'");
      out.push_back(std::move(v));
      continue;
    }
    v.file = *file;

    Result<ManifestComponent> got = measure_component(want.id, want.path, *file, ltx25::rule_for(component->component),
                                                      with_file_digest && !want.file_sha256.empty(), progress);
    if (!got) {
      v.verdict = Verdict::Failed;
      v.problems.push_back(std::string(errc_name(got.error().code)) + ": " + got.error().message);
    } else {
      v.problems = diff_components(want, got.value());
      v.verdict = v.problems.empty() ? Verdict::Match : Verdict::Mismatch;
    }
    out.push_back(std::move(v));
  }
  return out;
}

}  // namespace zethus::models
