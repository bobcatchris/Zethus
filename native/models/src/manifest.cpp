#include "zethus/models/manifest.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
#include <system_error>

#include "zethus/formats/gguf.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/h3.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/wan22.hpp"
#include "zethus/models/wan22_sampler.hpp"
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

Result<std::vector<double>> sigma_vector(const json::Value& sigmas, std::string_view key, bool required,
                                         bool allow_empty = false) {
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
  if (allow_empty && out.empty()) return out;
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

  const Fields top(root, "document", {});
  bool is_image = false;
  {
    const json::Value* v = root.find("frame_formula");
    if (v != nullptr && v->is_null()) {
      is_image = true;
      f.frame_formula = {0, 0};
    } else {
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
      if (f.frame_formula[0] == 0) {
        return bad("document", "field 'frame_formula' must count at least one frame per step");
      }
    }
  }

  const json::Value* sigmas = root.find("sigmas");
  if (sigmas == nullptr || !sigmas->is_object()) return bad("document", "field 'sigmas' is missing or not an object");
  const Fields sig_fields(*sigmas, "sigmas", {"stage_1", "stage_2", "stage_2_compact"});
  if (Status s = sig_fields.finish(); !s) return s.error();
  { ZT_TRY_ASSIGN(x, sigma_vector(*sigmas, "stage_1", true, is_image)); f.stage_1_sigmas = x; }
  // A family that runs one stage declares no second one; the shorter variant is of the second stage, so it
  // needs it.
  { ZT_TRY_ASSIGN(x, sigma_vector(*sigmas, "stage_2", false)); f.stage_2_sigmas = x; }
  { ZT_TRY_ASSIGN(x, sigma_vector(*sigmas, "stage_2_compact", false)); f.stage_2_compact_sigmas = x; }
  if (!f.stage_2_compact_sigmas.empty() && f.stage_2_sigmas.empty()) {
    return bad("sigmas", "field 'stage_2_compact' is the shorter variant of 'stage_2', which is missing");
  }

  // The flow shifts the vectors were derived from, when the family's schedule is a shifted one. The audio
  // stream's is the counterpart of the video stream's, so it cannot be declared alone.
  if (root.find("shift") != nullptr) {
    ZT_TRY_ASSIGN(x, top.real("shift"));
    if (!(x > 0.0)) return bad("document", "field 'shift' must be above zero");
    f.shift = x;
  }
  if (root.find("audio_shift") != nullptr) {
    ZT_TRY_ASSIGN(x, top.real("audio_shift"));
    if (!(x > 0.0)) return bad("document", "field 'audio_shift' must be above zero");
    if (f.shift == 0.0) return bad("document", "field 'audio_shift' is the audio stream's counterpart of 'shift', which is missing");
    f.audio_shift = x;
  }
  { ZT_TRY_ASSIGN(x, top.real("fps")); f.fps = x; }
  if (is_image) {
    if (f.fps != 0.0) return bad("document", "field 'fps' must be 0 for a still-image family (frame_formula is null)");
  } else {
    if (!(f.fps > 0.0)) return bad("document", "field 'fps' must be above zero");
  }
  { ZT_TRY_ASSIGN(x, top.count("size_snap")); f.size_snap = x; }
  if (f.size_snap == 0) return bad("document", "field 'size_snap' must be at least 1");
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
  // The list must be declared; it may be empty, which says the family has no golden workload yet.
  { ZT_TRY_ASSIGN(x, string_list(root, "golden_workloads", true)); f.golden_workloads = x; }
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
                   {"schema", "family", "note", "components", "scheduler", "sigmas", "shift", "audio_shift", "fps",
                    "size_snap", "frame_formula", "frame_min", "audio_sample_rate", "quant", "min_abi",
                    "backend_capabilities", "golden_workloads", "attention_modes", "cache_modes"});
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
  static constexpr std::array<std::string_view, 15> kFamilyKeys = {
      "scheduler", "sigmas", "shift", "audio_shift", "fps", "size_snap", "frame_formula", "frame_min",
      "audio_sample_rate", "quant", "min_abi", "backend_capabilities", "golden_workloads", "attention_modes",
      "cache_modes"};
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
    if (!f.stage_2_sigmas.empty()) sigmas("stage_2", f.stage_2_sigmas);
    if (!f.stage_2_compact_sigmas.empty()) sigmas("stage_2_compact", f.stage_2_compact_sigmas);
    w.end_object();
    if (f.shift != 0.0) w.key("shift").raw(json_number(f.shift));
    if (f.audio_shift != 0.0) w.key("audio_shift").raw(json_number(f.audio_shift));
    w.key("fps").raw(json_number(f.fps));
    w.key("size_snap").value(static_cast<std::uint64_t>(f.size_snap));
    if (f.frame_formula[0] == 0 && f.frame_formula[1] == 0) {
      w.key("frame_formula").null();
    } else {
      w.key("frame_formula").begin_array();
      w.value(static_cast<std::uint64_t>(f.frame_formula[0]));
      w.value(static_cast<std::uint64_t>(f.frame_formula[1]));
      w.end_array();
    }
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

// Where a checkpoint keeps the configuration it was saved with: the LTX files under "config", the LTX text
// encoder's under "gemma_config", the MiniMax H3 video VAE's (its latent statistics among it) under
// "minimax_h3_video_vae". A file with none of them has no configuration to digest.
const std::string* embedded_config(const SafetensorsIndex& index) {
  for (const char* key : {"config", "gemma_config", "minimax_h3_video_vae"}) {
    if (const std::string* value = index.find_metadata(key)) return value;
  }
  return nullptr;
}

}  // namespace

namespace {

// A component file carried as GGUF (the uncensored family's transformer): measured from the GGUF
// header. The binding is the identity the loader applies, so the rule is not consulted for names;
// it names the component in the manifest as it does for a safetensors component.
Result<ManifestComponent> measure_component_gguf(std::string_view id, std::string_view relative_path, const fs::path& file,
                                                 const KeyRule& rule, bool with_file_digest, const ProgressFn& progress) {
  Result<GgufFile> opened = GgufFile::open(file);
  if (!opened) return std::move(opened).take_error();
  const GgufIndex& index = opened->index();

  ManifestComponent c;
  c.id = std::string(id);
  c.path = std::string(relative_path);
  c.rule = rule.name();
  c.file_size = index.file_size;
  c.tensor_count = static_cast<std::uint32_t>(index.tensors.size());
  c.tensor_table_sha256 = gguf_tensor_table_digest(index);
  c.binding_table_sha256 = gguf_binding_table_digest(index, c.binding_count, c.skipped);
  c.passthrough = false;
  if (const std::optional<std::string_view> config = index.metadata_string("config")) {
    c.config_sha256 = sha256_hex(*config);
  }

  if (with_file_digest) {
    Result<std::string> d = file_digest(file, progress);
    if (!d) return std::move(d).take_error();
    c.file_sha256 = std::move(d).value();
  }
  return c;
}

bool file_starts_with_gguf(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  char magic[4] = {};
  in.read(magic, 4);
  return in.gcount() == 4 && std::string_view(magic, 4) == "GGUF";
}

}  // namespace

Result<ManifestComponent> measure_component(std::string_view id, std::string_view relative_path, const fs::path& file,
                                            const KeyRule& rule, bool with_file_digest, const ProgressFn& progress) {
  if (file_starts_with_gguf(file)) return measure_component_gguf(id, relative_path, file, rule, with_file_digest, progress);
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
  // Z-764 (finding 66): the walk follows junctions and directory symlinks. The store reaches weights
  // through NTFS junctions to other volumes (ckpts/encoders -> G:), and without
  // follow_directory_symlink MSVC's recursive_directory_iterator lists a junction as a directory but
  // never descends into it, so weights that are present read as absent to the name search (the direct
  // path above still resolves through a junction; only the discovery walk was blind). The flag admits
  // cycles a junction loop can form, so the descent is guarded: a directory whose canonical path is
  // already walked (two reparse points resolving to one target, or a junction back to an ancestor)
  // is not entered again, and a directory whose canonical path cannot be resolved at all (an invalid
  // reparse point) is listed but never descended into.
  std::set<fs::path> descended;
  ec.clear();
  fs::recursive_directory_iterator it(root, fs::directory_options::follow_directory_symlink | fs::directory_options::skip_permission_denied, ec);
  const fs::recursive_directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    std::error_code entry_ec;
    if (it->is_directory(entry_ec) && !entry_ec) {
      std::error_code can_ec;
      const fs::path resolved = fs::canonical(it->path(), can_ec);
      if (can_ec || !descended.insert(fs::path{resolved}.make_preferred()).second) {
        it.disable_recursion_pending();
        if (can_ec) continue;  // unresolvable entry: its name can still be a file's, but never descend
      }
    }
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
                            "op.add",     "op.depth_to_space", "op.conv", "op.flash_attn"};
  f.golden_workloads = {"ltx25_block",     "ltx25_transformer", "ltx25_connector", "ltx25_sampler", "ltx25_pass",
                        "ltx25_audio",     "ltx25_joint",       "ltx25_joint_chain", "ltx25_joint_second_pass",
                        "ltx25_video_vae", "ltx25_audio_vae"};
  f.attention_modes = {"sdpa", "flash"};
  f.cache_modes = {"none"};
  return f;
}

// The uncensored family's section 7.3 declarations: the distilled pipeline's schedule and rates (the
// checkpoint is a distilled one, and the reference recipe runs the distilled solver), with the
// transformer carried as Q6_K in a GGUF file. The pipeline needs DEQUANT_Q6_K, so the minimum ABI is
// 1.15. golden_workloads is empty: the family has no goldens of its own yet, and naming the distilled
// ones would promise checks that have never run against this checkpoint.
ManifestFamilyFields ltx25_uncensored_family_fields() {
  ManifestFamilyFields f = ltx25_distilled_family_fields();
  for (auto& [id, spec] : f.quant) {
    if (id == "transformer") spec = "q6_k_gguf";
  }
  f.min_abi = "1.15";
  f.backend_capabilities.push_back("op.dequant_q6_k");
  f.golden_workloads = {};
  return f;
}

ManifestFamilyFields ltx23_distilled_family_fields() {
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
  f.quant = {{"transformer", "quanto_bf16_int8"},
             {"spatial_upscaler", "bf16"},
             {"temporal_upscaler", "bf16"},
             {"video_vae", "bf16"},
             {"audio_vae", "bf16"},
             {"vocoder", "bf16"},
             {"text_embedding_projection", "bf16"},
             {"text_connector", "bf16"},
             {"text_encoder", "quanto_bf16_int8"}};
  f.min_abi = "1.2";
  f.backend_capabilities = {"gemm", "gemm.int8", "op.row_norm", "op.bias_add", "op.gelu_tanh",
                            "op.softmax_rows", "op.heads_split", "op.heads_merge", "op.gated_residual",
                            "op.add", "op.depth_to_space", "op.conv", "op.flash_attn"};
  f.golden_workloads = {};
  f.attention_modes = {"sdpa", "flash"};
  f.cache_modes = {"none"};
  return f;
}

ManifestFamilyFields ltx23_uncensored_family_fields() {
  ManifestFamilyFields f = ltx23_distilled_family_fields();
  for (auto& [id, spec] : f.quant) {
    if (id == "transformer") spec = "q6_k_gguf";
  }
  f.min_abi = "1.15";
  f.backend_capabilities.push_back("op.dequant_q6_k");
  f.golden_workloads = {};
  return f;
}

ManifestFamilyFields sulphur_family_fields() {
  ManifestFamilyFields f = ltx23_distilled_family_fields();
  f.scheduler = "euler";
  // The dev two-stage schedule, not the distilled 8+3 it used to inherit: the dev checkpoint runs its
  // stage 1 over the LTX2Scheduler's own 30-step grid (ltx_pipelines/ti2vid_two_stages.py 336, no latent,
  // so the shift anchor is MAX_SHIFT_ANCHOR and the schedule is a fixed list; terminal 0.1 stretch), and
  // stage 2 keeps the LTX-2.3-class distilled refine sigmas (DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES).
  // validate_two_stage_job therefore admits steps 30 (stage 1) and 33 (30 + 3), and run_ltx runs both.
  f.stage_1_sigmas = {1.0, 0.99495697021484375, 0.98960304260253906, 0.98390841484069824,
                      0.97783952951431274, 0.97135818004608154, 0.96442121267318726, 0.9569782018661499,
                      0.94897204637527466, 0.94033640623092651, 0.93099385499954224, 0.92085379362106323,
                      0.90980982780456543, 0.89773523807525635, 0.88447880744934082, 0.86985796689987183,
                      0.85365068912506104, 0.83558410406112671, 0.81531858444213867, 0.79242682456970215,
                      0.76636278629302979, 0.73641800880432129, 0.70165622234344482, 0.66081333160400391,
                      0.61214065551757813, 0.55314785242080688, 0.48016375303268433, 0.38754081726074219,
                      0.26612043380737305, 0.10000002384185791, 0.0};
  for (auto& [id, spec] : f.quant) {
    if (id == "transformer") spec = "fp8_mixed";
  }
  f.golden_workloads = {};
  return f;
}

ManifestFamilyFields qwen21_base_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "euler";
  f.fps = 0.0;
  f.size_snap = 32;
  f.frame_formula = {0, 0};
  f.frame_min = 0;
  f.audio_sample_rate = 0;
  f.quant = {{"transformer", "int8_convrot"}, {"text_encoder", "bf16"}};
  f.min_abi = "1.2";
  f.backend_capabilities = {"gemm", "gemm.int8"};
  f.golden_workloads = {};
  f.attention_modes = {"sdpa"};
  f.cache_modes = {"none"};
  return f;
}

ManifestFamilyFields qwen21_turbo_family_fields() {
  ManifestFamilyFields f = qwen21_base_family_fields();
  f.scheduler = "qwen21_turbo";
  return f;
}

ManifestFamilyFields qwen21_noctq_family_fields() {
  ManifestFamilyFields f = qwen21_base_family_fields();
  f.scheduler = "euler";
  return f;
}

ManifestFamilyFields krea_noct_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "euler";
  f.fps = 0.0;
  f.size_snap = 32;
  f.frame_formula = {0, 0};
  f.frame_min = 0;
  f.audio_sample_rate = 0;
  f.quant = {{"transformer", "int8_convrot"}, {"text_encoder", "quanto_bf16_int8"}};
  f.min_abi = "1.2";
  f.backend_capabilities = {"gemm", "gemm.int8"};
  f.golden_workloads = {};
  f.attention_modes = {"sdpa"};
  f.cache_modes = {"none"};
  return f;
}

ManifestFamilyFields krea2_turbo_family_fields() {
  ManifestFamilyFields f = krea_noct_family_fields();
  f.quant = {{"transformer", "quanto_bf16_int8"}, {"text_encoder", "quanto_bf16_int8"}};
  return f;
}

ManifestFamilyFields krea2_raw_family_fields() {
  ManifestFamilyFields f = krea2_turbo_family_fields();
  return f;
}

namespace {

// The schedule minimax_h3/pipeline.py builds from a flow shift and a step count: base sigmas run from 1 to 0 in
// `steps` even steps (torch.linspace(1, 0, steps + 1)) and each goes through the shift,
// s' = shift * s / (1 + (shift - 1) * s). The engine does it in float32; this is the same arithmetic in double,
// which is what a manifest can state exactly. With the default scale the first value is exactly 1 and the last
// exactly 0. A FastH3 student scales the whole grid by its checkpoint's grid_max_t (the pipeline multiplies the
// shifted sigmas by it), so its first value is the scale itself and the last is still 0.
std::vector<double> shifted_flow_sigmas(std::uint32_t steps, double shift, double scale = 1.0) {
  std::vector<double> out;
  out.reserve(steps + 1u);
  for (std::uint32_t i = 0; i <= steps; ++i) {
    const double base = static_cast<double>(steps - i) / static_cast<double>(steps);
    const double shifted = shift * base / (1.0 + (shift - 1.0) * base);
    out.push_back(scale == 1.0 ? shifted : shifted * scale);
  }
  return out;
}

}  // namespace

// The family's section 7.3 declarations, from the engine's family table (rate, snap, frame grid, audio rate,
// default steps and flow shift: backend/app/engine/engine_bridge.py FAMILY_SPECS["h3_fl2va"]) and the files'
// own quantization (the metadata and dtypes of each checkpoint). The frame minimum is the grid's first step
// above the offset (22), which is what the engine's clip_spec returns for a family with no explicit minimum.
//
// The flow shifts: the video stream's is the family table's default (gen_defaults shift, 12) and the audio
// stream's is the constant the reference pipeline hard-codes for its audio schedule (3.0 * s / (1 + 2 * s)).
// Both are parameters, not a fixed table, because a job chooses its own step count (the 8-step h3-short
// workload against the family's 20); the stage_1 vector is the video schedule at the family's default.
//
// Two declarations are deliberately short. golden_workloads is empty: the family has none yet, and naming
// goldens that do not exist would make the field a promise. backend_capabilities names the operators the
// family shares with the LTX paths (gemm, int8 gemm, row norm, bias, softmax, head split and merge, add,
// convolution) and the two attention operators ABI 1.4 adds (flash attention, and Veda's block-sparse one),
// which the transformer runs on; the operators only H3 uses besides (the SiLU-gated MLP, its rotary
// embedding) are named by their conformance cases when the forward pass adds them.
//
// The attention modes are the three the gateway offers for this family: the dense composition (sdpa), the
// fused dense kernel (flash) and Veda's sparse one (veda).
ManifestFamilyFields h3_fl2va_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "shifted_flow_20_steps_euler";
  f.stage_1_sigmas = shifted_flow_sigmas(20, 12.0);
  f.shift = 12.0;
  f.audio_shift = 3.0;
  f.fps = 24.0;
  f.size_snap = 16;
  f.frame_formula = {17, 5};
  f.frame_min = 22;
  f.audio_sample_rate = 32000;
  f.quant = {{"transformer", "int8_convrot"}, {"veda_predictor", "int8_convrot"}, {"text_encoder", "nvfp4_awq"},
             {"video_vae", "int8_convrot"},   {"audio_vae", "fp32"},              {"latent_upscaler", "bf16"}};
  f.min_abi = "1.4";
  f.backend_capabilities = {"gemm",           "gemm.int8",      "op.row_norm", "op.bias_add",
                            "op.softmax_rows", "op.heads_split", "op.heads_merge", "op.add",
                            "op.conv",         "op.flash_attn",  "op.veda_sparse_attn"};
  f.attention_modes = {"sdpa", "flash", "veda"};
  f.cache_modes = {"none"};
  return f;
}

ManifestFamilyFields h3_eros_family_fields() {
  ManifestFamilyFields f = h3_fl2va_family_fields();
  f.quant = {{"transformer", "nvfp4"},        {"veda_predictor", "int8_convrot"}, {"text_encoder", "nvfp4_awq"},
             {"video_vae", "int8_convrot"},   {"audio_vae", "fp32"},              {"latent_upscaler", "bf16"}};
  f.backend_capabilities = {"gemm",           "gemm.nvfp4",      "op.row_norm", "op.bias_add",
                            "op.softmax_rows", "op.heads_split", "op.heads_merge", "op.add",
                            "op.conv",         "op.flash_attn",  "op.veda_sparse_attn"};
  f.cache_modes = {"first_block", "none"};
  return f;
}

std::vector<std::pair<std::string_view, std::string_view>> h3_eros_file_list() {
  std::vector<std::pair<std::string_view, std::string_view>> out;
  for (const auto& f : h3::eros_files()) out.emplace_back(f.id, f.path);
  return out;
}

// FastH3 Omni's section 7.3 declarations. The clip grid, snap, rates and the two flow shifts are the engine's family
// table (engine_bridge.py FAMILY_SPECS["h3_fasth3_omni"]: 24 fps, snap 16, frames 17 k + 5, shift 12, audio shift 3,
// 8 steps, one guide phase, Euler) and the reference's own audio constant; the schedule is minimax_h3/pipeline.py's
// FastH3 branch: a student runs its trained contract, so the video shift is the checkpoint's (12), the step count is
// its PDD indices' (8) and the grid is scaled to grid_max_t (0.999, the checkpoint's "fasth3_inference" metadata).
// The vector therefore starts at 0.999 and ends at 0.
//
// The quant map has the five components the family loads (no predictor). backend_capabilities names the operators
// the native transformer runs on: the dense building blocks FL2VA's transformer uses, the tile operators VSA
// gathers and pools with, the sparse attention it ends the fine branch in and the gated scatter that ends the
// coarse one. Convolution is not named: the VAEs run on the Python side of the hybrid route. golden_workloads is
// empty for the reason FL2VA's is: none exists yet, and the manifest does not name goldens that do not.
// The W4A8 export of the pruned FL2VA: FL2VA's declarations with the transformer carried as W4A8 indices.
ManifestFamilyFields h3_fl2va_w4a8_family_fields() {
  ManifestFamilyFields f = h3_fl2va_family_fields();
  f.quant = {{"transformer", "w4a8"}, {"veda_predictor", "int8_convrot"}, {"text_encoder", "nvfp4_awq"},
             {"video_vae", "int8_convrot"}, {"audio_vae", "fp32"},          {"latent_upscaler", "bf16"}};
  f.min_abi = "1.20";  // the DEQUANT_W4A8 operation (a backend without it forms the rows on the host)
  return f;
}

// Ref2VA, pruned, W4A8: FL2VA W4A8's declarations (the same architecture, schedule, grid and rates: the reference handler's defaults for the two are the same, 20 steps,
// shift 12, Euler, no guidance) without the Veda predictor. The quant map has the five components the family loads; the attention modes are the two dense ones and

// Ref2VA, pruned, W4A8: FL2VA W4A8's declarations (the same architecture, schedule, grid and rates: the reference handler's defaults for the two are the same, 20 steps,
// shift 12, Euler, no guidance) without the Veda predictor. The quant map has the five components the family loads; the attention modes are the two dense ones and
// the sparse operator is not named, because nothing in the family runs on it (the model's own predictor is not a file the engine carries).
ManifestFamilyFields h3_ref2va_w4a8_family_fields() {
  ManifestFamilyFields f = h3_fl2va_w4a8_family_fields();
  f.quant = {{"transformer", "w4a8"},
             {"text_encoder", "nvfp4_awq"},
             {"video_vae", "int8_convrot"},
             {"audio_vae", "fp32"},
             {"latent_upscaler", "bf16"}};
  f.attention_modes = {"sdpa", "flash"};
  f.backend_capabilities.erase(std::remove(f.backend_capabilities.begin(), f.backend_capabilities.end(), std::string("op.veda_sparse_attn")),
                               f.backend_capabilities.end());
  return f;
}

ManifestFamilyFields h3_fasth3_omni_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "pdd_shifted_flow_8_steps_euler";
  f.stage_1_sigmas = shifted_flow_sigmas(8, 12.0, 0.999);
  f.shift = 12.0;
  f.audio_shift = 3.0;
  f.fps = 24.0;
  f.size_snap = 16;
  f.frame_formula = {17, 5};
  f.frame_min = 22;
  f.audio_sample_rate = 32000;
  f.quant = {{"transformer", "int8_convrot"},
             {"text_encoder", "nvfp4_awq"},
             {"video_vae", "int8_convrot"},
             {"audio_vae", "fp32"},
             {"latent_upscaler", "bf16"}};
  f.min_abi = "1.8";
  f.backend_capabilities = {"gemm",           "gemm.int8",     "op.row_norm",    "op.bias_add",     "op.softmax_rows",
                            "op.heads_split", "op.heads_merge", "op.add",         "op.gather_tiles", "op.scatter_tiles",
                            "op.trip_pool",   "op.veda_sparse_attn", "op.scatter_gated"};
  f.attention_modes = {"vsa"};
  f.cache_modes = {"none"};
  return f;
}

ManifestFamilyFields h3_fasth3_omni_w4a8_family_fields() {
  ManifestFamilyFields f = h3_fasth3_omni_family_fields();
  f.quant.front().second = "w4a8";
  f.min_abi = "1.20";
  f.backend_capabilities.push_back("op.dequant_w4a8");
  return f;
}

ManifestFamilyFields ph3_image_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "manual_8_steps_euler";
  f.stage_1_sigmas = {1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0};
  f.shift = 1.0;
  f.audio_shift = 1.0;
  f.fps = 24.0;
  f.size_snap = 32;
  f.frame_formula = {1, 0};
  f.frame_min = 1;
  f.audio_sample_rate = 32000;
  f.quant = {{"transformer", "w4a8"},
             {"text_encoder", "int8_convrot"},
             {"video_vae", "int8_convrot"},
             {"audio_vae", "fp32"}};
  f.min_abi = "1.20";
  f.backend_capabilities = {"gemm",           "gemm.int8",      "op.row_norm",      "op.bias_add",
                            "op.softmax_rows", "op.heads_split", "op.heads_merge",   "op.add",
                            "op.conv",        "op.dequant_w4a8"};
  f.attention_modes = {"sdpa", "flash"};
  f.cache_modes = {"none"};
  return f;
}

ManifestFamilyFields minimax_h3_image_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "manual_6_steps_pdd_euler";
  // the checkpoint's own distilled PDD grid (metadata config.transformer.pdd_sigmas); step i fuses head i
  f.stage_1_sigmas = {1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0};
  f.shift = 1.0;
  f.audio_shift = 1.0;
  f.fps = 24.0;
  f.size_snap = 32;
  f.frame_formula = {1, 0};
  f.frame_min = 1;
  f.audio_sample_rate = 32000;
  f.quant = {{"transformer", "convrot_w4a4"},
             {"text_encoder", "int8_convrot"},
             {"video_vae", "fp16"}};
  f.min_abi = "1.20";
  f.backend_capabilities = {"gemm",           "gemm.int8",      "op.row_norm",      "op.bias_add",
                            "op.softmax_rows", "op.heads_split", "op.heads_merge",   "op.add",
                            "op.conv",        "op.dequant_w4a8"};
  f.attention_modes = {"sdpa", "flash"};
  f.cache_modes = {"none"};
  return f;
}

// speedyrulz/minimax-h3-image-int8-w4a8-hybrid: the same MiniMax-H3-Image architecture and distilled PDD grid as
// minimax_h3_image, with a mixed-precision transformer. Blocks 0-29 carry asym_w4a8_int8 weights (decoded with
// DEQUANT_W4A8), blocks 30-49 and the remaining tensors int8_tensorwise ConvRot; the loader reads each weight's own
// record, so the schedule, the no-audio image grid and the fp16 image VAE are identical. The quant label names the
// mix rather than one format.
ManifestFamilyFields minimax_h3_image_hybrid_family_fields() {
  ManifestFamilyFields f = minimax_h3_image_family_fields();
  f.quant = {{"transformer", "asym_w4a8_int8+int8_tensorwise"},
             {"text_encoder", "int8_convrot"},
             {"video_vae", "fp16"}};
  return f;
}

// Wan 2.2's section 7.3 declarations, from the engine's family table (backend/app/engine/engine_bridge.py
// FAMILY_SPECS["wan22"]: 16 fps, snap 16, frames 4 k + 1, 16 steps, shift 5, the UniPC solver, two guide phases
// with the expert switch at timestep 900) and the files' own quantization (quanto int8, weight-only). The schedule
// is the shifted flow grid at the family's default step count; the shift is a parameter, not a fixed table, because
// a job chooses its own step count. The frame minimum is the grid's first step above the offset (4 * 1 + 1 = 5).
//
// There is no audio stream: the family denoises video only, so audio_shift and audio_sample_rate stay 0 (not
// declared). golden_workloads is empty for the reason the other new families' is: none exists yet, and the manifest
// does not name goldens that do not. backend_capabilities names what the implemented F32 pipeline runs, no more:
// the dense building blocks the LTX and H3 transformers share, DEQUANT_INT8 (the quanto int8 pairs decode on the
// device into BF16/F32 weights, so no int8 GEMM is asked of the backend), the conv stack of the causal VAEs
// (CONV, CONV_TRANSPOSE, DEPTH_TO_SPACE) and the ABI 1.18 row operations DIV_ROWS and FINITE_ROWS the VAE
// de-scaling and the sampler's finite guards use - hence min_abi 1.18. The attention is the dense composition
// (heads split, score GEMMs, softmax, merge), not a fused flash_attn kernel.
ManifestFamilyFields wan22_family_fields() {
  ManifestFamilyFields f;
  f.scheduler = "shifted_flow_16_steps_unipc";
  const auto schedule = wan22::sampler_schedule();
  for (const auto& step : *schedule) f.stage_1_sigmas.push_back(static_cast<double>(step.sigma));
  f.stage_1_sigmas.push_back(0.0);
  f.shift = 5.0;
  f.fps = 16.0;
  f.size_snap = 16;
  f.frame_formula = {4, 1};
  f.frame_min = 5;
  f.quant = {{"high", "quanto_int8"}, {"low", "quanto_int8"}, {"text_encoder", "quanto_int8"}};
  f.min_abi = "1.18";
  f.backend_capabilities = {"gemm",           "op.row_norm",      "op.bias_add",       "op.gelu_tanh",
                            "op.softmax_rows", "op.heads_split",   "op.heads_merge",    "op.gated_residual",
                            "op.add",          "op.depth_to_space", "op.conv",          "op.conv_transpose",
                            "op.mul",          "op.convert_rows",  "op.dequant_int8",   "op.div_rows",
                            "op.finite_rows",  "op.flash_attn"};
  f.attention_modes = {"sdpa", "flash"};
  f.cache_modes = {"none"};
  return f;
}

// ----------------------------------------------------------------------------------------- the families

namespace {

using FileList = std::vector<std::pair<std::string_view, std::string_view>>;  // component id, path under the root

// What the library knows about one family: its section 7.3 declaration, its files, and the key rule of each
// component. The families are described by their own modules (ltx25.hpp, h3.hpp, which holds both MiniMax H3
// ones); this is the one place that lines them up.
struct FamilyKit {
  std::string_view key;  // canonical
  ManifestFamilyFields (*fields)();
  FileList (*files)();
  const KeyRule* (*rule)(std::string_view component_id);
  std::vector<FamilyComponent> (*components)();
};

FileList ltx25_file_list() {
  FileList out;
  for (const ltx25::FileSpec& f : ltx25::distilled_files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* ltx25_rule(std::string_view id) {
  const ltx25::ComponentSpec* c = ltx25::find_component(id);
  return c != nullptr ? &ltx25::rule_for(c->component) : nullptr;
}

std::vector<FamilyComponent> ltx25_component_list() {
  std::vector<FamilyComponent> out;
  for (const ltx25::ComponentSpec& c : ltx25::components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

FileList ltx25_uncensored_file_list() {
  FileList out;
  for (const ltx25::FileSpec& f : ltx25::uncensored_files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* ltx25_uncensored_rule(std::string_view id) {
  if (id == "transformer") return &ltx25::gguf_transformer_rule();
  return ltx25_rule(id);
}

std::vector<FamilyComponent> ltx25_uncensored_component_list() {
  std::vector<FamilyComponent> out = ltx25_component_list();
  for (FamilyComponent& c : out) {
    if (c.id == "transformer") c.rule = "GGUF identity (names are the model's own; the embedded connectors are not bound)";
  }
  return out;
}

FileList h3_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::fl2va_files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* h3_rule(std::string_view id) {
  const h3::ComponentSpec* c = h3::find_component(id);
  return c != nullptr ? &h3::rule_for(c->component) : nullptr;
}

std::vector<FamilyComponent> h3_component_list() {
  std::vector<FamilyComponent> out;
  for (const h3::ComponentSpec& c : h3::components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

FileList h3_eros_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::eros_files()) out.emplace_back(f.id, f.path);
  return out;
}

FileList h3_fl2va_w4a8_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::fl2va_w4a8_files()) out.emplace_back(f.id, f.path);
  return out;
}

FileList h3_fasth3_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::fasth3_omni_files()) out.emplace_back(f.id, f.path);
  return out;
}

FileList h3_fasth3_w4a8_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::fasth3_omni_w4a8_files()) out.emplace_back(f.id, f.path);
  return out;
}

FileList h3_ref2va_w4a8_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::ref2va_w4a8_files()) out.emplace_back(f.id, f.path);
  return out;
}

// A component Ref2VA does not ship (the predictor) has no rule, as FastH3's has none; the ones it ships are bound by FL2VA's own rule objects.
const KeyRule* h3_ref2va_rule(std::string_view id) {
  const h3::ComponentSpec* c = h3::find_ref2va_component(id);
  return c != nullptr && c->shipped ? &h3::rule_for(c->component) : nullptr;
}

std::vector<FamilyComponent> h3_ref2va_component_list() {
  std::vector<FamilyComponent> out;
  for (const h3::ComponentSpec& c : h3::ref2va_components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

// A component FastH3 does not ship (the predictor) has no rule: nothing is bound with it, and a manifest naming it
// fails verification with "no key rule" rather than being bound by the other family's.
const KeyRule* h3_fasth3_rule(std::string_view id) {
  const h3::ComponentSpec* c = h3::find_fasth3_component(id);
  return c != nullptr && c->shipped ? &h3::fasth3_rule_for(c->component) : nullptr;
}

std::vector<FamilyComponent> h3_fasth3_component_list() {
  std::vector<FamilyComponent> out;
  for (const h3::ComponentSpec& c : h3::fasth3_components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

FileList ph3_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::ph3_files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* ph3_rule(std::string_view id) {
  const h3::ComponentSpec* c = h3::find_ph3_component(id);
  return c != nullptr && c->shipped ? &h3::rule_for(c->component) : nullptr;
}

std::vector<FamilyComponent> ph3_component_list() {
  std::vector<FamilyComponent> out;
  for (const h3::ComponentSpec& c : h3::ph3_components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

FileList minimax_h3_image_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::minimax_h3_image_files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* minimax_h3_image_rule(std::string_view id) {
  const h3::ComponentSpec* c = h3::find_minimax_h3_image_component(id);
  if (c == nullptr || !c->shipped) return nullptr;
  return &h3::minimax_h3_image_rule_for(c->component);
}

std::vector<FamilyComponent> minimax_h3_image_component_list() {
  std::vector<FamilyComponent> out;
  for (const h3::ComponentSpec& c : h3::minimax_h3_image_components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

FileList minimax_h3_image_hybrid_file_list() {
  FileList out;
  for (const h3::FileSpec& f : h3::minimax_h3_image_hybrid_files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* minimax_h3_image_hybrid_rule(std::string_view id) {
  const h3::ComponentSpec* c = h3::find_minimax_h3_image_hybrid_component(id);
  if (c == nullptr || !c->shipped) return nullptr;
  return &h3::minimax_h3_image_hybrid_rule_for(c->component);
}

std::vector<FamilyComponent> minimax_h3_image_hybrid_component_list() {
  std::vector<FamilyComponent> out;
  for (const h3::ComponentSpec& c : h3::minimax_h3_image_hybrid_components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

FileList wan22_file_list() {
  FileList out;
  for (const wan22::FileSpec& f : wan22::files()) out.emplace_back(f.id, f.path);
  return out;
}

const KeyRule* wan22_rule(std::string_view id) {
  const wan22::ComponentSpec* c = wan22::find_component(id);
  return c != nullptr ? &wan22::rule_for(c->component) : nullptr;
}

std::vector<FamilyComponent> wan22_component_list() {
  std::vector<FamilyComponent> out;
  for (const wan22::ComponentSpec& c : wan22::components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

std::vector<FamilyComponent> ltx23_component_list() {
  std::vector<FamilyComponent> out;
  for (const ltx25::ComponentSpec& c : ltx25::ltx23_components()) out.push_back({c.id, c.rule, c.shipped});
  return out;
}

std::vector<FamilyComponent> ltx23_uncensored_component_list() {
  std::vector<FamilyComponent> out = ltx23_component_list();
  for (FamilyComponent& c : out) {
    if (c.id == "transformer") c.rule = "GGUF identity (names are the model's own; the embedded connectors are not bound)";
  }
  return out;
}

FileList ltx23_distilled_file_list() {
  FileList out;
  for (const ltx25::FileSpec& f : ltx25::ltx23_distilled_files()) out.emplace_back(f.id, f.path);
  return out;
}

FileList ltx23_uncensored_file_list() {
  FileList out;
  for (const ltx25::FileSpec& f : ltx25::ltx23_uncensored_files()) out.emplace_back(f.id, f.path);
  return out;
}

FileList sulphur_file_list() {
  FileList out;
  for (const ltx25::FileSpec& f : ltx25::sulphur_files()) out.emplace_back(f.id, f.path);
  return out;
}

std::vector<FamilyComponent> dit2d_component_list() {
  return {
      {"transformer", "identity", true},
      {"text_encoder", "identity", true},
  };
}

static const KeyRule kDit2dIdentityRule = KeyRule::identity("identity");
const KeyRule* dit2d_rule(std::string_view id) {
  if (id == "transformer" || id == "text_encoder") return &kDit2dIdentityRule;
  return nullptr;
}

FileList qwen21_base_file_list() {
  return {{"transformer", "qwen_image_21_7B_int8_convrot.safetensors"},
          {"text_encoder", "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_bf16.safetensors"}};
}

FileList qwen21_turbo_file_list() {
  return {{"transformer", "qwen-image-2.1-turbo-int8-convrot.safetensors"},
          {"text_encoder", "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_bf16.safetensors"}};
}

FileList qwen21_noctq_file_list() {
  return {{"transformer", "NoctQ_V4_int8_convrot.safetensors"},
          {"text_encoder", "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_bf16.safetensors"}};
}

FileList krea_noct_file_list() {
  return {{"transformer", "KreaNoct_V4_int8_convrot.safetensors"},
          {"text_encoder", "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_quanto_bf16_int8.safetensors"}};
}

FileList krea2_turbo_file_list() {
  return {{"transformer", "Krea2Turbo_quanto_bf16_int8.safetensors"},
          {"text_encoder", "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_quanto_bf16_int8.safetensors"}};
}

FileList krea2_raw_file_list() {
  return {{"transformer", "Krea2Raw_quanto_bf16_int8.safetensors"},
          {"text_encoder", "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_quanto_bf16_int8.safetensors"}};
}

constexpr std::array<std::string_view, 21> kKnownFamilies = {
    "ltx25_distilled", "h3_fl2va", "h3_fasth3_omni", "ltx25_uncensored",
    "wan22", "h3_eros", "ltx23_distilled", "ltx23_uncensored", "sulphur",
    "qwen21_base", "qwen21_turbo", "qwen21_noctq",
    "krea_noct", "krea2_turbo", "krea2_raw", "h3_fasth3_omni_w4a8", "ph3_image", "minimax_h3_image",
    "minimax_h3_image_hybrid", "h3_fl2va_w4a8", "h3_ref2va_w4a8"};

const FamilyKit* kit_for(std::string_view family) {
  static const std::array<FamilyKit, 21> kits{{
      {kKnownFamilies[0], &ltx25_distilled_family_fields, &ltx25_file_list, &ltx25_rule, &ltx25_component_list},
      {kKnownFamilies[1], &h3_fl2va_family_fields, &h3_file_list, &h3_rule, &h3_component_list},
      {kKnownFamilies[2], &h3_fasth3_omni_family_fields, &h3_fasth3_file_list, &h3_fasth3_rule, &h3_fasth3_component_list},
      {kKnownFamilies[3], &ltx25_uncensored_family_fields, &ltx25_uncensored_file_list, &ltx25_uncensored_rule,
       &ltx25_uncensored_component_list},
      {kKnownFamilies[4], &wan22_family_fields, &wan22_file_list, &wan22_rule, &wan22_component_list},
      {kKnownFamilies[5], &h3_eros_family_fields, &h3_eros_file_list, &h3_rule, &h3_component_list},
      {kKnownFamilies[6], &ltx23_distilled_family_fields, &ltx23_distilled_file_list, &ltx25_rule, &ltx23_component_list},
      {kKnownFamilies[7], &ltx23_uncensored_family_fields, &ltx23_uncensored_file_list, &ltx25_uncensored_rule,
       &ltx23_uncensored_component_list},
      {kKnownFamilies[8], &sulphur_family_fields, &sulphur_file_list, &ltx25_rule, &ltx23_component_list},
      {kKnownFamilies[9], &qwen21_base_family_fields, &qwen21_base_file_list, &dit2d_rule, &dit2d_component_list},
      {kKnownFamilies[10], &qwen21_turbo_family_fields, &qwen21_turbo_file_list, &dit2d_rule, &dit2d_component_list},
      {kKnownFamilies[11], &qwen21_noctq_family_fields, &qwen21_noctq_file_list, &dit2d_rule, &dit2d_component_list},
      {kKnownFamilies[12], &krea_noct_family_fields, &krea_noct_file_list, &dit2d_rule, &dit2d_component_list},
      {kKnownFamilies[13], &krea2_turbo_family_fields, &krea2_turbo_file_list, &dit2d_rule, &dit2d_component_list},
      {kKnownFamilies[14], &krea2_raw_family_fields, &krea2_raw_file_list, &dit2d_rule, &dit2d_component_list},
      {kKnownFamilies[15], &h3_fasth3_omni_w4a8_family_fields, &h3_fasth3_w4a8_file_list, &h3_fasth3_rule,
       &h3_fasth3_component_list},
      {kKnownFamilies[16], &ph3_image_family_fields, &ph3_file_list, &ph3_rule, &ph3_component_list},
      {kKnownFamilies[17], &minimax_h3_image_family_fields, &minimax_h3_image_file_list, &minimax_h3_image_rule,
       &minimax_h3_image_component_list},
      {kKnownFamilies[18], &minimax_h3_image_hybrid_family_fields, &minimax_h3_image_hybrid_file_list,
       &minimax_h3_image_hybrid_rule, &minimax_h3_image_hybrid_component_list},
      {kKnownFamilies[19], &h3_fl2va_w4a8_family_fields, &h3_fl2va_w4a8_file_list, &h3_rule, &h3_component_list},
      {kKnownFamilies[20], &h3_ref2va_w4a8_family_fields, &h3_ref2va_w4a8_file_list, &h3_ref2va_rule,
       &h3_ref2va_component_list},
  }};
  const std::string_view key = canonical_family(family);
  for (const FamilyKit& kit : kits) {
    if (kit.key == key) return &kit;
  }
  return nullptr;
}

std::string known_family_list() {
  std::string out;
  for (const std::string_view key : kKnownFamilies) out += (out.empty() ? "" : ", ") + std::string(key);
  return out;
}

}  // namespace

std::span<const std::string_view> known_families() noexcept { return kKnownFamilies; }

std::vector<FamilyComponent> family_components(std::string_view family) {
  const FamilyKit* kit = kit_for(family);
  return kit != nullptr ? kit->components() : std::vector<FamilyComponent>{};
}

std::string_view family_component_path(std::string_view family, std::string_view component_id) {
  const FamilyKit* kit = kit_for(family);
  if (kit == nullptr) return {};
  for (const auto& [id, path] : kit->files()) {
    if (id == component_id) return path;
  }
  return {};
}

const KeyRule* component_rule(std::string_view family, std::string_view component_id) {
  const FamilyKit* kit = kit_for(family);
  return kit != nullptr ? kit->rule(component_id) : nullptr;
}

Result<Manifest> seed_manifest(std::string_view family, const fs::path& root, bool with_file_digest,
                               const ProgressFn& progress) {
  const FamilyKit* kit = kit_for(family);
  if (kit == nullptr) {
    return make_error(Errc::InvalidArgument,
                      "no family '" + std::string(family) + "' is known (known: " + known_family_list() + ")");
  }
  Manifest m;
  m.family = std::string(kit->key);
  m.family_fields = kit->fields();
  m.note =
      "Measured from the files present when the manifest was generated. It records structure (names, types, "
      "shapes, sizes), the key binding the loader applies, and the embedded config; it is not a licence or a "
      "provenance statement.";
  for (const auto& [id, path] : kit->files()) {
    const KeyRule* rule = kit->rule(id);
    if (rule == nullptr) {
      return make_error(Errc::Internal, "no key rule is defined for component '" + std::string(id) + "'");
    }
    const std::optional<fs::path> file = locate_checkpoint(root, path);
    if (!file) {
      return make_error(Errc::NotFound, "cannot find '" + std::string(path) + "' under '" + path_to_utf8(root) + "'");
    }
    Result<ManifestComponent> c = measure_component(id, path, *file, *rule, with_file_digest, progress);
    if (!c) return std::move(c).take_error();
    m.components.push_back(std::move(c).value());
  }
  return m;
}

Result<Manifest> seed_ltx25_distilled(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("ltx25_distilled", root, with_file_digest, progress);
}

Result<Manifest> seed_ltx25_uncensored(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("ltx25_uncensored", root, with_file_digest, progress);
}

Result<Manifest> seed_h3_fl2va(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("h3_fl2va", root, with_file_digest, progress);
}

Result<Manifest> seed_h3_fasth3_omni(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("h3_fasth3_omni", root, with_file_digest, progress);
}

Result<Manifest> seed_h3_eros(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("h3_eros", root, with_file_digest, progress);
}

Result<Manifest> seed_h3_fl2va_w4a8(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("h3_fl2va_w4a8", root, with_file_digest, progress);
}

Result<Manifest> seed_h3_fasth3_omni_w4a8(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("h3_fasth3_omni_w4a8", root, with_file_digest, progress);
}

Result<Manifest> seed_wan22(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("wan22", root, with_file_digest, progress);
}

Result<Manifest> seed_ltx23_distilled(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("ltx23_distilled", root, with_file_digest, progress);
}

Result<Manifest> seed_ltx23_uncensored(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("ltx23_uncensored", root, with_file_digest, progress);
}

Result<Manifest> seed_sulphur(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("sulphur", root, with_file_digest, progress);
}

Result<Manifest> seed_qwen21_base(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("qwen21_base", root, with_file_digest, progress);
}

Result<Manifest> seed_qwen21_turbo(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("qwen21_turbo", root, with_file_digest, progress);
}

Result<Manifest> seed_qwen21_noctq(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("qwen21_noctq", root, with_file_digest, progress);
}

Result<Manifest> seed_krea_noct(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("krea_noct", root, with_file_digest, progress);
}

Result<Manifest> seed_krea2_turbo(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("krea2_turbo", root, with_file_digest, progress);
}

Result<Manifest> seed_krea2_raw(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("krea2_raw", root, with_file_digest, progress);
}

Result<Manifest> seed_h3_ref2va_w4a8(const fs::path& root, bool with_file_digest, const ProgressFn& progress) {
  return seed_manifest("h3_ref2va_w4a8", root, with_file_digest, progress);
}

std::vector<ComponentVerdict> verify_manifest(const Manifest& manifest, const fs::path& root, bool with_file_digest,
                                              const ProgressFn& progress) {
  const FamilyKit* kit = kit_for(manifest.family);
  std::vector<ComponentVerdict> out;
  for (const ManifestComponent& want : manifest.components) {
    ComponentVerdict v;
    v.id = want.id;

    if (kit == nullptr) {
      v.verdict = Verdict::Failed;
      v.problems.push_back("no key rules are defined for the family '" + manifest.family + "' (known: " +
                           known_family_list() + ")");
      out.push_back(std::move(v));
      continue;
    }
    const KeyRule* rule = kit->rule(want.id);
    if (rule == nullptr) {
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

    Result<ManifestComponent> got =
        measure_component(want.id, want.path, *file, *rule, with_file_digest && !want.file_sha256.empty(), progress);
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
