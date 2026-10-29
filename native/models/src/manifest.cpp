#include "zethus/models/manifest.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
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

  Result<std::uint32_t> count(std::string_view key) const {
    Result<std::uint64_t> v = number(key);
    if (!v) return std::move(v).take_error();
    if (v.value() > 0xFFFFFFFFull) return bad(where_, "field '" + std::string(key) + "' is out of range");
    return static_cast<std::uint32_t>(v.value());
  }

  Result<double> real(std::string_view key) const {
    const json::Value* v = object_.find(key);
    if (v == nullptr) return bad(where_, "missing field '" + std::string(key) + "'");
    if (!v->is_number() || !std::isfinite(v->as_number().f64)) {
      return bad(where_, "field '" + std::string(key) + "' is not a finite number");
    }
    return v->as_number().f64;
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

// --------------------------------------------------------------------------------- the family fields

Result<std::vector<double>> sigma_vector(const json::Value& sigmas, std::string_view key, bool required) {
  const std::string where = "sigmas";
  const json::Value* v = sigmas.find(key);
  if (v == nullptr) {
    if (!required) return std::vector<double>();
    return bad(where, "missing field '" + std::string(key) + "'");
  }
  if (!v->is_array()) return bad(where, "field '" + std::string(key) + "' is not an array");
  std::vector<double> out;
  for (const json::Value& entry : v->as_array()) {
    if (!entry.is_number() || !std::isfinite(entry.as_number().f64)) {
      return bad(where, "field '" + std::string(key) + "' holds a value that is not a finite number");
    }
    out.push_back(entry.as_number().f64);
  }
  if (out.size() < 2) return bad(where, "field '" + std::string(key) + "' needs at least a first and a last sigma");
  if (!(out.front() > 0.0) || out.back() != 0.0) {
    return bad(where, "field '" + std::string(key) + "' must start above zero and end at zero");
  }
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (!(out[i] < out[i - 1])) return bad(where, "field '" + std::string(key) + "' must strictly descend");
  }
  return out;
}

Result<std::vector<std::string>> string_list(const json::Value& root, std::string_view key, bool required) {
  const std::string where = "document";
  const json::Value* v = root.find(key);
  if (v == nullptr) {
    if (!required) return std::vector<std::string>();
    return bad(where, "missing field '" + std::string(key) + "'");
  }
  if (!v->is_array()) return bad(where, "field '" + std::string(key) + "' is not an array");
  std::vector<std::string> out;
  for (const json::Value& entry : v->as_array()) {
    if (!entry.is_string() || entry.as_string().empty()) {
      return bad(where, "field '" + std::string(key) + "' holds an empty or non-string entry");
    }
    if (std::find(out.begin(), out.end(), entry.as_string()) != out.end()) {
      return bad(where, "field '" + std::string(key) + "' lists '" + entry.as_string() + "' twice");
    }
    out.push_back(entry.as_string());
  }
  return out;
}

// "major.minor", both numeric.
bool is_abi_version(const std::string& s) {
  const std::size_t dot = s.find('.');
  if (dot == std::string::npos || dot == 0 || dot + 1 >= s.size()) return false;
  const auto digits = [](std::string_view part) {
    return !part.empty() && std::all_of(part.begin(), part.end(), [](char c) { return c >= '0' && c <= '9'; });
  };
  return digits(std::string_view(s).substr(0, dot)) && digits(std::string_view(s).substr(dot + 1));
}

// The section 7.3 group, when the document declares any of it. `components` are the ids the quant specs
// must name (every component exactly once: a spec for a file the manifest does not carry, or a component
// with no spec, is a manifest that disagrees with itself).
Result<ManifestFamilyFields> parse_family_fields(const json::Value& root, const Manifest& so_far) {
  ManifestFamilyFields f;
  { ZT_TRY_ASSIGN(x, Fields(root, "document", {}).text("scheduler")); f.scheduler = x; }
  if (f.scheduler.empty()) return bad("document", "field 'scheduler' is empty");

  const json::Value* sigmas = root.find("sigmas");
  if (sigmas == nullptr || !sigmas->is_object()) return bad("document", "field 'sigmas' is missing or not an object");
  const Fields sig_fields(*sigmas, "sigmas", {"stage_1", "stage_2", "stage_2_compact"});
  if (Status s = sig_fields.finish(); !s) return s.error();
  { ZT_TRY_ASSIGN(x, sigma_vector(*sigmas, "stage_1", true)); f.stage_1_sigmas = x; }
  { ZT_TRY_ASSIGN(x, sigma_vector(*sigmas, "stage_2", true)); f.stage_2_sigmas = x; }
  { ZT_TRY_ASSIGN(x, sigma_vector(*sigmas, "stage_2_compact", false)); f.stage_2_compact_sigmas = x; }

  const Fields top(root, "document", {});
  { ZT_TRY_ASSIGN(x, top.real("fps")); f.fps = x; }
  if (!(f.fps > 0.0)) return bad("document", "field 'fps' must be above zero");
  { ZT_TRY_ASSIGN(x, top.count("size_snap")); f.size_snap = x; }
  if (f.size_snap == 0) return bad("document", "field 'size_snap' must be at least 1");
  {
    const json::Value* v = root.find("frame_formula");
    if (v == nullptr || !v->is_array() || v->as_array().size() != 2) {
      return bad("document", "field 'frame_formula' is not a pair [a, b] (frames = a * k + b)");
    }
    for (std::size_t i = 0; i < 2; ++i) {
      const json::Value& entry = v->as_array()[i];
      if (!entry.is_number() || !entry.as_number().fits_u64 || entry.as_number().u64 > 0xFFFFFFFFull) {
        return bad("document", "field 'frame_formula' holds a value that is not a non-negative integer");
      }
      f.frame_formula[i] = static_cast<std::uint32_t>(entry.as_number().u64);
    }
  }
  if (f.frame_formula[0] == 0) return bad("document", "field 'frame_formula' must count at least one frame per step");
  if (root.find("frame_min") != nullptr) { ZT_TRY_ASSIGN(x, top.count("frame_min")); f.frame_min = x; }
  { ZT_TRY_ASSIGN(x, top.count("audio_sample_rate")); f.audio_sample_rate = x; }

  {
    const json::Value* v = root.find("quant");
    if (v == nullptr || !v->is_object()) return bad("document", "field 'quant' is missing or not an object");
    for (const json::Member& member : v->as_object()) {
      if (member.key.empty() || !member.value.is_string() || member.value.as_string().empty()) {
        return bad("document", "field 'quant' must map every component id to a non-empty spec");
      }
      if (so_far.find(member.key) == nullptr) {
        return bad("document", "field 'quant' names '" + member.key + "', which is not a component of this manifest");
      }
      f.quant.emplace_back(member.key, member.value.as_string());
    }
    if (f.quant.size() != so_far.components.size()) {
      return bad("document", "field 'quant' must give a spec for every component (and only those)");
    }
  }
  { ZT_TRY_ASSIGN(x, top.text("min_abi")); f.min_abi = x; }
  if (!is_abi_version(f.min_abi)) return bad("document", "field 'min_abi' is not a 'major.minor' version");
  { ZT_TRY_ASSIGN(x, string_list(root, "backend_capabilities", false)); f.backend_capabilities = x; }
  { ZT_TRY_ASSIGN(x, string_list(root, "golden_workloads", true)); f.golden_workloads = x; }
  if (f.golden_workloads.empty()) return bad("document", "field 'golden_workloads' is empty");
  { ZT_TRY_ASSIGN(x, string_list(root, "attention_modes", true)); f.attention_modes = x; }
  if (f.attention_modes.empty()) return bad("document", "field 'attention_modes' is empty");
  { ZT_TRY_ASSIGN(x, string_list(root, "cache_modes", true)); f.cache_modes = x; }
  if (f.cache_modes.empty()) return bad("document", "field 'cache_modes' is empty");
  return f;
}

}  // namespace

Result<Manifest> parse_manifest(std::string_view json_text) {
  Result<json::Value> parsed = json::parse(json_text);
  if (!parsed) return std::move(parsed).take_error();
  const json::Value& root = parsed.value();
  if (!root.is_object()) return bad("document", "is not an object");

  Manifest m;
  const Fields top(root, "document",
                   {"schema", "family", "note", "components", "scheduler", "sigmas", "fps", "size_snap", "frame_formula",
                    "frame_min", "audio_sample_rate", "quant", "min_abi", "backend_capabilities", "golden_workloads",
                    "attention_modes", "cache_modes"});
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

  // The section 7.3 group: declared whole or not at all.
  static constexpr std::array<std::string_view, 13> kFamilyKeys = {
      "scheduler", "sigmas", "fps", "size_snap", "frame_formula", "frame_min", "audio_sample_rate", "quant",
      "min_abi", "backend_capabilities", "golden_workloads", "attention_modes", "cache_modes"};
  const bool declares_family =
      std::any_of(kFamilyKeys.begin(), kFamilyKeys.end(), [&](std::string_view k) { return root.find(k) != nullptr; });
  if (declares_family) {
    Result<ManifestFamilyFields> f = parse_family_fields(root, m);
    if (!f) return std::move(f).take_error();
    m.family_fields = std::move(f).value();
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

namespace {

// The shortest decimal that reads back as exactly this double (the writer has no double value()).
std::string json_number(double v) {
  char buf[32];
  const auto res = std::to_chars(buf, buf + sizeof buf, v);
  return std::string(buf, res.ptr);
}

}  // namespace

std::string manifest_to_json(const Manifest& manifest) {
  json::Writer w(true, 2);
  w.begin_object();
  w.key("schema").value(manifest.schema);
  w.key("family").value(manifest.family);
  w.key("note").value(manifest.note);
  if (manifest.family_fields.has_value()) {
    const ManifestFamilyFields& f = manifest.family_fields.value();
    w.key("scheduler").value(f.scheduler);
    w.key("sigmas").begin_object();
    const auto sigmas = [&w](const char* key, const std::vector<double>& values) {
      w.key(key).begin_array();
      for (const double v : values) w.raw(json_number(v));
      w.end_array();
    };
    sigmas("stage_1", f.stage_1_sigmas);
    sigmas("stage_2", f.stage_2_sigmas);
    if (!f.stage_2_compact_sigmas.empty()) sigmas("stage_2_compact", f.stage_2_compact_sigmas);
    w.end_object();
    w.key("fps").raw(json_number(f.fps));
    w.key("size_snap").value(static_cast<std::uint64_t>(f.size_snap));
    w.key("frame_formula").begin_array();
    w.value(static_cast<std::uint64_t>(f.frame_formula[0]));
    w.value(static_cast<std::uint64_t>(f.frame_formula[1]));
    w.end_array();
    w.key("frame_min").value(static_cast<std::uint64_t>(f.frame_min));
    w.key("audio_sample_rate").value(static_cast<std::uint64_t>(f.audio_sample_rate));
    w.key("quant").begin_object();
    for (const auto& [id, spec] : f.quant) w.key(id).value(spec);
    w.end_object();
    w.key("min_abi").value(f.min_abi);
    const auto list = [&w](const char* key, const std::vector<std::string>& values) {
      w.key(key).begin_array();
      for (const std::string& v : values) w.value(v);
      w.end_array();
    };
    list("backend_capabilities", f.backend_capabilities);
    list("golden_workloads", f.golden_workloads);
    list("attention_modes", f.attention_modes);
    list("cache_modes", f.cache_modes);
  }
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

// The family's section 7.3 declarations. The values are the engine's own: its pipeline constants (the sigma
// schedules), its family table (rate, snap, frame grid, audio rate) and the golden workloads on disk; the
// quant specs are what the component filenames carry (an int8 ConvRot file, a bf16 file).
ManifestFamilyFields ltx25_distilled_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "distilled_8_steps_ancestral";
  f.stage_1_sigmas = {1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0};
  f.stage_2_sigmas = {0.85, 0.725, 0.4219, 0.0};
  f.stage_2_compact_sigmas = {0.909375, 0.725, 0.421875, 0.0};
  f.fps = 24.0;
  f.size_snap = 32;
  f.frame_formula = {8, 1};
  f.frame_min = 17;
  f.audio_sample_rate = 48000;
  f.quant = {{"transformer", "int8_convrot"},
             {"video_vae", "bf16"},
             {"audio_vae", "bf16"},
             {"vocoder", "bf16"},
             {"text_embedding_projection", "bf16"},
             {"video_connector", "int8_convrot"},
             {"audio_connector", "int8_convrot"},
             {"spatial_upscaler", "bf16"},
             {"temporal_upscaler", "bf16"},
             {"text_encoder", "int8_convrot"}};
  f.min_abi = "1.2";
  f.backend_capabilities = {"gemm",       "gemm.int8",   "op.row_norm",     "op.bias_add",  "op.gelu_tanh",
                            "op.softmax_rows", "op.heads_split", "op.heads_merge", "op.gated_residual",
                            "op.add",     "op.depth_to_space", "op.conv"};
  f.golden_workloads = {"ltx25_block",     "ltx25_transformer", "ltx25_connector", "ltx25_sampler", "ltx25_pass",
                        "ltx25_audio",     "ltx25_joint",       "ltx25_joint_chain", "ltx25_joint_second_pass",
                        "ltx25_video_vae", "ltx25_audio_vae"};
  f.attention_modes = {"sdpa"};
  f.cache_modes = {"none"};
  return f;
}

Result<Manifest> seed_ltx25_distilled(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  Manifest m;
  m.family = "ltx25_distilled";
  m.family_fields = ltx25_distilled_family_fields();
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
