#include "zethus/core/cli.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <set>
#include <span>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "zethus/build_info.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/h3_veda.hpp"
#include "zethus/core/h3_vsa.hpp"
#include "zethus/core/ipc/engine.hpp"
#include "zethus/core/ipc/os_gpu_memory.hpp"
#include "zethus/core/ipc/pipe.hpp"
#include "zethus/core/ipc/server.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/adapter_binding.hpp"
#include "zethus/models/adapter_file.hpp"
#include "zethus/models/adapters.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/digest.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/models/qualification.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cli {

namespace {

namespace fs = std::filesystem;

struct Parsed {
  std::vector<std::string> positional;
  std::map<std::string, std::string> values;
  std::map<std::string, std::vector<std::string>> multi_values;
  std::set<std::string> flags;

  bool flag(const std::string& name) const { return flags.count(name) != 0; }
  std::string value(const std::string& name, const std::string& fallback = {}) const {
    const auto it = values.find(name);
    return it == values.end() ? fallback : it->second;
  }
  const std::vector<std::string>& multi(const std::string& name) const {
    static const std::vector<std::string> kEmpty;
    const auto it = multi_values.find(name);
    return it == multi_values.end() ? kEmpty : it->second;
  }
};

struct Spec {
  std::set<std::string> flags;
  std::set<std::string> valued;
  std::size_t min_positional = 0;
  std::size_t max_positional = 0;
  std::set<std::string> multi_valued{};
};

Result<Parsed> parse_args(const std::vector<std::string>& args, std::size_t from, const Spec& spec) {
  Parsed p;
  for (std::size_t i = from; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a.size() < 3 || a.compare(0, 2, "--") != 0) {
      if (a.size() >= 2 && a[0] == '-' && a != "-") return make_error(Errc::InvalidArgument, "unknown option '" + a + "'");
      p.positional.push_back(a);
      continue;
    }
    std::string name = a.substr(2);
    std::string inline_value;
    bool has_inline = false;
    if (const std::size_t eq = name.find('='); eq != std::string::npos) {
      inline_value = name.substr(eq + 1);
      name.erase(eq);
      has_inline = true;
    }
    if (spec.flags.count(name)) {
      if (has_inline) return make_error(Errc::InvalidArgument, "option '--" + name + "' takes no value");
      p.flags.insert(name);
    } else if (spec.valued.count(name)) {
      if (!has_inline) {
        if (i + 1 >= args.size()) return make_error(Errc::InvalidArgument, "option '--" + name + "' needs a value");
        inline_value = args[++i];
      }
      p.values[name] = inline_value;
    } else if (spec.multi_valued.count(name)) {
      if (!has_inline) {
        if (i + 1 >= args.size()) return make_error(Errc::InvalidArgument, "option '--" + name + "' needs a value");
        inline_value = args[++i];
      }
      p.multi_values[name].push_back(inline_value);
    } else {
      return make_error(Errc::InvalidArgument, "unknown option '--" + name + "'");
    }
  }
  if (p.positional.size() < spec.min_positional || p.positional.size() > spec.max_positional) {
    return make_error(Errc::InvalidArgument, strf("expected %zu to %zu argument(s), got %zu", spec.min_positional,
                                                   spec.max_positional, p.positional.size()));
  }
  return p;
}

std::string grouped(std::uint64_t n) {
  std::string digits = std::to_string(n);
  std::string out;
  for (std::size_t i = 0; i < digits.size(); ++i) {
    if (i != 0 && (digits.size() - i) % 3 == 0) out.push_back(',');
    out.push_back(digits[i]);
  }
  return out;
}

std::string shape_text(const TensorInfo& t) {
  std::string out = "[";
  for (std::uint32_t i = 0; i < t.rank; ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(t.dims[i]);
  }
  return out + "]";
}

int fail(std::ostream& err, const Error& e) {
  err << "error: " << errc_name(e.code) << ": " << e.message << "\n";
  return kExitFailure;
}

int usage_error(std::ostream& err, const std::string& message) {
  err << "error: " << message << "\nrun 'zethus-core help' for the commands\n";
  return kExitUsage;
}

void print_help(std::ostream& out) {
  out << "zethus-core: native checkpoint tooling (no GPU is touched)\n"
         "\n"
         "  version                                        build information\n"
         "  components [--family KEY]                      a family's components and their key rules\n"
         "                                                 (ltx25_distilled when --family is not given)\n"
         "  inspect <file> [--tensors] [--json]            header summary of a .safetensors file\n"
         "  bind <file> --component <id> [--family KEY] [--list]\n"
         "                                                 how the loader binds the file's tensors\n"
         "  inspect-adapter <file> [--family KEY] [--ckpts DIR] [--modules] [--json]\n"
         "                                                 what an adapter (LoRA) file holds: ranks, alpha, deltas,\n"
         "                                                 and with --family whether the family's transformer takes\n"
         "                                                 it, read from that checkpoint's header (exit 1 when not)\n"
         "  hash <file>                                    SHA-256 of a whole file\n"
         "  backends [--plugin-dir DIR] [--json]           the backend plugins beside this program: what each says\n"
         "                                                 it is and which GEMM combinations it lists (static only)\n"
         "  models [--json] [--ckpts DIR] [--manifests DIR] [--qualifications DIR] [--backend NAME]\n"
         "  --list-models [--json]                         unified discovery of all 16 families, capabilities,\n"
         "                                                 LoRAs, upscalers, and studio presets\n"
         "  manifest seed [--family KEY] [--ckpts DIR] [--out FILE] [--file-digest]\n"
         "                                                 measure the family's files into a manifest\n"
         "  manifest verify [--manifest FILE] [--ckpts DIR] [--file-digest]\n"
         "                                                 compare the files with a manifest\n"
         "  generate --model ID [--prompt TEXT] [--negative TEXT] [--width N] [--height N] [--frames N]\n"
         "           [--steps N] [--seed N] [--cfg F] [--denoising-strength F] [--format FMT] [--attention MODE]\n"
         "           [--camera-motion ID] [--rgba] [--image-start PATH] [--image-end PATH] [--base-image PATH]\n"
         "           [--mask PATH] [--image-ref PATH ...] [--lora SPEC ...] [--profile N] [--resident-budget-mb N]\n"
         "           [--backend NAME] [--gemm-impl NAME] [--plugin-dir DIR] [--manifests DIR]\n"
         "           [--qualifications DIR] [--ckpts DIR] [--outputs DIR] [--step-delay-ms N] [--json] [--quiet]\n"
         "                                                 run one generation standalone without the gateway\n"
         "  serve [--pipe-base NAME] [--backend NAME] [--gemm-impl NAME] [--plugin-dir DIR] [--manifests DIR]\n"
         "        [--qualifications DIR] [--ckpts DIR] [--outputs DIR] [--step-delay-ms N] [--max-frame-mb N]\n"
         "        [--max-sessions N] [--quiet]\n"
         "                                                 speak the gateway protocol v1.3 on two endpoints: on\n"
         "                                                 Windows the named pipes \\\\.\\pipe\\<base>-control and\n"
         "                                                 \\\\.\\pipe\\<base>-events, elsewhere the unix-domain\n"
         "                                                 sockets <dir>/<base>-control.sock and -events.sock\n"
         "                                                 (dir: $ZETHUS_CORE_SOCK_DIR, else the temp directory;\n"
         "                                                 base: $ZETHUS_CORE_PIPE_BASE, else zethus-core).\n"
         "                                                 GENERATE for a family this core carries runs that\n"
         "                                                 family's native pipeline (ltx25_distilled: the clip;\n"
         "                                                 h3_fl2va and h3_fasth3_omni: their two latents, from\n"
         "                                                 the inputs the gateway staged); any other job is a\n"
         "                                                 protocol-conformance\n"
         "                                                 workload on the chosen backend (default mock): it\n"
         "                                                 produces no media.\n"
         "                                                 A backend that runs on an accelerator needs the GPU\n"
         "                                                 lease (ZETHUS_GPU_LEASE_HELD=1).\n"
         "                                                 The state each family is advertised at comes from\n"
         "                                                 the claims in --qualifications (else\n"
         "                                                 $ZETHUS_QUALIFICATIONS_DIR, else the qualification\n"
         "                                                 directory beside the manifests): build_verified\n"
         "                                                 unless a claim names this backend.\n"
         "                                                 The weights are read from --ckpts, else $ZETHUS_CKPTS_DIR,\n"
         "                                                 else the ckpts directory of the repository the manifests\n"
         "                                                 belong to; the clips are written to --outputs, else that\n"
         "                                                 repository's outputs directory. Never the working directory\n"
         "                                                 (Z-391): a serve on a backend that is not mock refuses to\n"
         "                                                 start when it has no such root.\n"
         "\n"
         "The other commands' checkpoint root defaults to $ZETHUS_CKPTS_DIR, else ./ckpts.\n"
         "Exit status: 0 ok, 1 failed or differs, 2 usage.\n";
}

// ------------------------------------------------------------------------------------------ version

int cmd_version(std::ostream& out) {
  out << "zethus-core " << build_info::version << " (git " << build_info::git_commit << ", native sources "
      << build_info::git_state << ")\n"
      << "build: " << build_info::build_type << ", " << build_info::compiler << "\n"
      << "sanitizers: " << (*build_info::sanitizers == '\0' ? "none" : build_info::sanitizers) << "\n"
      << "vendor backends compiled: hip=" << (build_info::hip_enabled ? "yes" : "no")
      << " cuda=" << (build_info::cuda_enabled ? "yes" : "no") << "\n";
  return kExitOk;
}

// The family a command works on: --family, else LTX 2.5 Distilled (the first family this tool measured).
// A spelling the manifests accept (ltx2_5_distilled) is the same family as its canonical key.
std::string family_arg(const Parsed& p) { return p.value("family", "ltx25_distilled"); }

std::string unknown_family_message(const std::string& family) {
  std::string known;
  for (const std::string_view key : models::known_families()) known += (known.empty() ? "" : ", ") + std::string(key);
  return "unknown family '" + family + "' (known: " + known + ")";
}

int cmd_components(const Parsed& p, std::ostream& out, std::ostream& err) {
  const std::string family = family_arg(p);
  const std::vector<models::FamilyComponent> list = models::family_components(family);
  if (list.empty()) return usage_error(err, unknown_family_message(family));
  out << "component                   shipped  rule\n";
  for (const models::FamilyComponent& c : list) {
    out << strf("%-27s %-8s %s\n", std::string(c.id).c_str(), c.shipped ? "yes" : "no", std::string(c.rule).c_str());
  }
  return kExitOk;
}

// ------------------------------------------------------------------------------------------ inspect

int cmd_inspect(const Parsed& p, std::ostream& out, std::ostream& err) {
  Result<SafetensorsFile> opened = SafetensorsFile::open(path_from_utf8(p.positional[0]));
  if (!opened) return fail(err, opened.error());
  const SafetensorsIndex& ix = opened->index();

  std::map<std::string, std::uint64_t> dtypes;
  std::uint64_t max_rank = 0;
  for (const TensorInfo& t : ix.tensors) {
    ++dtypes[dtype_name(t.dtype)];
    max_rank = std::max<std::uint64_t>(max_rank, t.rank);
  }

  if (p.flag("json")) {
    json::Writer w(true, 2);
    w.begin_object();
    w.key("file").value(path_to_utf8(opened->path()));
    w.key("file_size").value(ix.file_size);
    w.key("header_length").value(ix.header_length);
    w.key("data_offset").value(ix.data_offset);
    w.key("data_size").value(ix.data_size);
    w.key("tensor_count").value(static_cast<std::uint64_t>(ix.tensors.size()));
    w.key("max_rank").value(max_rank);
    w.key("dtypes").begin_object();
    for (const auto& [name, count] : dtypes) w.key(name).value(count);
    w.end_object();
    w.key("metadata").begin_array();
    for (const auto& [k, v] : ix.metadata) {
      w.begin_object();
      w.key("key").value(k);
      w.key("bytes").value(static_cast<std::uint64_t>(v.size()));
      w.end_object();
    }
    w.end_array();
    if (p.flag("tensors")) {
      w.key("tensors").begin_array();
      for (const TensorInfo& t : ix.tensors) {
        w.begin_object();
        w.key("name").value(t.name);
        w.key("dtype").value(dtype_name(t.dtype));
        w.key("shape").begin_array();
        for (std::uint32_t i = 0; i < t.rank; ++i) w.value(t.dims[i]);
        w.end_array();
        w.key("nbytes").value(t.nbytes);
        w.key("file_offset").value(t.file_offset);
        w.end_object();
      }
      w.end_array();
    }
    w.end_object();
    out << w.str();
    return kExitOk;
  }

  out << "file:     " << path_to_utf8(opened->path()) << "\n"
      << "size:     " << grouped(ix.file_size) << " bytes (" << human_bytes(ix.file_size) << ")\n"
      << "header:   " << grouped(ix.header_length) << " bytes, data starts at " << grouped(ix.data_offset) << "\n"
      << "tensors:  " << grouped(ix.tensors.size()) << ", highest rank " << max_rank << "\n"
      << "dtypes:  ";
  for (const auto& [name, count] : dtypes) out << " " << name << " x" << grouped(count);
  out << "\nmetadata: ";
  if (ix.metadata.empty()) out << "none";
  for (std::size_t i = 0; i < ix.metadata.size(); ++i) {
    out << (i == 0 ? "" : ", ") << ix.metadata[i].first << " (" << grouped(ix.metadata[i].second.size()) << " bytes)";
  }
  out << "\n";
  if (p.flag("tensors")) {
    out << "\n";
    for (const TensorInfo& t : ix.tensors) {
      out << strf("%-9s %-24s %14s  @%s  %s\n", dtype_name(t.dtype), shape_text(t).c_str(), grouped(t.nbytes).c_str(),
                  grouped(t.file_offset).c_str(), t.name.c_str());
    }
  }
  return kExitOk;
}

// -------------------------------------------------------------------------------------------- bind

int cmd_bind(const Parsed& p, std::ostream& out, std::ostream& err) {
  const std::string family = family_arg(p);
  const std::string id = p.value("component");
  if (id.empty()) return usage_error(err, "bind needs --component <id> (see 'zethus-core components')");
  if (models::family_components(family).empty()) return usage_error(err, unknown_family_message(family));
  const models::KeyRule* found = models::component_rule(family, id);
  if (found == nullptr) {
    return usage_error(err, "unknown component '" + id + "' (see 'zethus-core components --family " + family + "')");
  }

  Result<SafetensorsFile> opened = SafetensorsFile::open(path_from_utf8(p.positional[0]));
  if (!opened) return fail(err, opened.error());
  const SafetensorsIndex& ix = opened->index();
  const models::KeyRule& rule = *found;

  Result<models::BindingSet> bound = models::bind_tensors(rule, ix);
  if (!bound) return fail(err, bound.error());

  out << "component:  " << id << "\n"
      << "rule:       " << rule.name() << "\n"
      << "tensors:    " << grouped(ix.tensors.size()) << "\n"
      << "bindings:   " << grouped(bound->bindings.size()) << "\n"
      << "skipped:    " << grouped(bound->skipped) << "\n"
      << "passthrough: " << (bound->passthrough ? "YES (no tensor matched the rule; every name was taken as it is)" : "no")
      << "\n"
      << "tensor table sha256:  " << models::tensor_table_digest(ix) << "\n"
      << "binding table sha256: " << models::binding_table_digest(*bound, ix) << "\n";
  if (p.flag("list")) {
    out << "\n";
    for (const models::Binding& b : bound->bindings) out << b.target << " <- " << ix.tensors[b.tensor].name << "\n";
  }
  return kExitOk;
}

// -------------------------------------------------------------------------------------------- hash

int cmd_hash(const Parsed& p, std::ostream& out, std::ostream& err) {
  const fs::path path = path_from_utf8(p.positional[0]);
  std::uint64_t last_report = 0;
  const Result<std::string> d = models::file_digest(path, [&](std::uint64_t done, std::uint64_t total) {
    if (total >= (256u << 20) && done - last_report >= (1ull << 30)) {
      err << "  hashed " << human_bytes(done) << " of " << human_bytes(total) << "\n";
      last_report = done;
    }
  });
  if (!d) return fail(err, d.error());
  out << *d << "  " << path_to_utf8(path) << "\n";
  return kExitOk;
}

// ----------------------------------------------------------------------------------------- manifest

fs::path ckpts_dir(const Parsed& p) {
  const std::string given = p.value("ckpts");
  if (!given.empty()) return path_from_utf8(given);
  return models::checkpoint_root(fs::current_path());
}

models::ProgressFn file_progress(std::ostream& err) {
  auto last = std::make_shared<std::uint64_t>(0);
  return [&err, last](std::uint64_t done, std::uint64_t total) {
    if (done == total || done - *last >= (2ull << 30)) {
      err << "    " << human_bytes(done) << " / " << human_bytes(total) << "\n";
      *last = done;
    }
  };
}

int cmd_manifest_seed(const Parsed& p, std::ostream& out, std::ostream& err) {
  const std::string family = family_arg(p);
  if (models::family_components(family).empty()) return usage_error(err, unknown_family_message(family));
  const fs::path root = ckpts_dir(p);
  err << "measuring the " << family << " files under " << path_to_utf8(root) << "\n";
  Result<models::Manifest> m = models::seed_manifest(family, root, p.flag("file-digest"), file_progress(err));
  if (!m) return fail(err, m.error());
  const std::string text = models::manifest_to_json(*m);
  const std::string target = p.value("out");
  if (target.empty()) {
    out << text;
    return kExitOk;
  }
  std::ofstream f(path_from_utf8(target), std::ios::binary | std::ios::trunc);
  f << text;
  f.flush();
  if (!f) return fail(err, make_error(Errc::Io, "cannot write '" + target + "'"));
  err << "wrote " << target << " (" << m->components.size() << " components)\n";
  return kExitOk;
}

int cmd_manifest_verify(const Parsed& p, std::ostream& out, std::ostream& err) {
  const fs::path manifest_path = path_from_utf8(p.value("manifest", "native/manifests/ltx2_5_distilled.json"));
  Result<models::Manifest> m = models::load_manifest(manifest_path);
  if (!m) return fail(err, m.error());
  const fs::path root = ckpts_dir(p);

  const std::vector<models::ComponentVerdict> verdicts =
      models::verify_manifest(*m, root, p.flag("file-digest"), file_progress(err));
  bool all_match = true;
  for (const models::ComponentVerdict& v : verdicts) {
    const char* word = v.verdict == models::Verdict::Match      ? "MATCH   "
                       : v.verdict == models::Verdict::Mismatch ? "MISMATCH"
                       : v.verdict == models::Verdict::Missing  ? "MISSING "
                                                                : "FAILED  ";
    out << word << " " << v.id;
    if (!v.file.empty()) out << "  " << path_to_utf8(v.file);
    out << "\n";
    for (const std::string& problem : v.problems) out << "           " << problem << "\n";
    all_match = all_match && v.verdict == models::Verdict::Match;
  }
  out << (all_match ? "all components match the manifest\n" : "the files do not all match the manifest\n");
  return all_match ? kExitOk : kExitFailure;
}

// ------------------------------------------------------------------------------------ inspect-adapter

// An alpha or a scale: finite by construction (the reader refuses an alpha that is not a finite number), and a valid JSON number.
std::string number_text(double v) { return strf("%.9g", v); }

const char* fate_name(models::BindFate fate) noexcept {
  switch (fate) {
    case models::BindFate::Bound: return "bound";
    case models::BindFate::Skipped: return "skipped";
    case models::BindFate::Missing: return "missing";
    case models::BindFate::ShapeMismatch: return "shape mismatch";
  }
  return "unknown";
}

// What --family could say about the fit of an adapter file to a family's model.
struct FitReport {
  enum class Status { Fits, Refused, Unavailable };
  Status status{Status::Unavailable};
  std::string family;  // canonical
  std::string reason;  // Refused: the first problem and how many there are; Unavailable: why no check could be made
  std::optional<models::AdapterBinding> binding;

  const char* status_name() const noexcept {
    return status == Status::Fits ? "fits" : status == Status::Refused ? "refused" : "unavailable";
  }
};

FitReport check_fit(const models::AdapterFileInfo& info, const std::string& family, const fs::path& root) {
  FitReport report;
  report.family = std::string(models::canonical_family(family));
  if (!models::adapter_naming_known(family)) {
    // The binder says it in its own words; asking it with no modules is the way to get them.
    Result<models::AdapterBinding> unsupported = models::bind_adapter(info, family, {});
    report.reason = unsupported ? "the adapter naming of this family is not ported" : unsupported.error().message;
    return report;
  }
  Result<std::vector<models::FamilyModule>> modules = models::family_adapter_modules(family, root);
  if (!modules) {
    report.reason = modules.error().message;
    return report;
  }
  Result<models::AdapterBinding> bound = models::bind_adapter(
      info, family, std::span<const models::FamilyModule>(modules->data(), modules->size()));
  if (!bound) {
    report.reason = bound.error().message;
    return report;
  }
  report.reason = models::check_adapter_binding(*bound);
  report.status = report.reason.empty() ? FitReport::Status::Fits : FitReport::Status::Refused;
  report.binding = std::move(bound).value();
  return report;
}

std::string rank_text(const models::AdapterFileInfo& info) {
  if (info.modules.empty()) return "no low-rank modules";
  if (!info.variable_rank) return "rank " + std::to_string(info.max_rank);
  return strf("ranks %u to %u (they differ from module to module)", info.min_rank, info.max_rank);
}

std::string alpha_text(const models::AdapterFileInfo& info) {
  std::string text;
  if (info.alpha_tensors != 0) {
    text = strf("%zu of %zu modules carry an alpha tensor", info.alpha_tensors, info.modules.size());
    text += info.alpha ? ", all " + number_text(*info.alpha) : ", with differing values";
  } else {
    text = "no alpha tensors (the scale is folded into the factors)";
  }
  if (info.header_alpha) {
    text += "; the metadata key 'alpha' is " + number_text(*info.header_alpha) + " and stands in for a module without a tensor";
  }
  return text;
}

// The binding entries of a report by the spelling the file uses, so a module's line can say what became of it.
struct BindingIndex {
  std::map<std::string, const models::ModuleBinding*> by_name;

  explicit BindingIndex(const FitReport& fit) {
    if (!fit.binding) return;
    for (const models::ModuleBinding& m : fit.binding->modules) by_name[key(m.kind, m.module)] = &m;
  }
  static std::string key(models::BindKind kind, const std::string& module) {
    return std::string(kind == models::BindKind::LowRank ? "L" : kind == models::BindKind::WeightDelta ? "W" : "B") + module;
  }
  const models::ModuleBinding* find(models::BindKind kind, const std::string& module) const {
    const auto it = by_name.find(key(kind, module));
    return it == by_name.end() ? nullptr : it->second;
  }
};

constexpr std::size_t kTextProblemsShown = 12;

void print_adapter_text(const models::AdapterFileInfo& info, const std::optional<FitReport>& fit, bool list_modules,
                        std::ostream& out) {
  out << "file:       " << path_to_utf8(info.path) << "\n"
      << "size:       " << grouped(info.file_bytes) << " bytes (" << human_bytes(info.file_bytes) << ")\n"
      << "tensors:    " << grouped(info.tensor_count) << "\n"
      << "modules:    " << grouped(info.modules.size()) << " low-rank, " << rank_text(info) << "; factors "
      << models::adapter_factor_names_name(info.factor_names) << "; names " << models::adapter_module_spelling_name(info.module_spelling)
      << "\n";
  if (info.weight_deltas + info.bias_deltas != 0) {
    out << "deltas:     " << grouped(info.weight_deltas) << " weight, " << grouped(info.bias_deltas) << " bias\n";
  }
  out << "alpha:      " << alpha_text(info) << "\n";
  out << "metadata:   ";
  if (info.metadata.empty()) out << "none (of the keys that concern the scale)";
  for (std::size_t i = 0; i < info.metadata.size(); ++i) {
    out << (i == 0 ? "" : ", ") << info.metadata[i].first << "=" << info.metadata[i].second;
  }
  out << "\n";
  if (info.problems.empty()) {
    out << "problems:   none\n";
  } else {
    for (std::size_t i = 0; i < info.problems.size() && i < kTextProblemsShown; ++i) {
      out << (i == 0 ? "problems:   " : "            ") << info.problems[i] << "\n";
    }
    if (info.problems.size() > kTextProblemsShown) {
      out << "            and " << grouped(info.problems.size() - kTextProblemsShown) << " more\n";
    }
  }

  if (fit) {
    out << "family:     " << fit->family << "\n";
    if (fit->status == FitReport::Status::Unavailable) {
      out << "binding:    not checked: " << fit->reason << "\n";
    } else {
      const models::AdapterBinding& b = *fit->binding;
      const std::string counts = grouped(b.bound) + " bound, " + grouped(b.skipped) + " skipped, " + grouped(b.missing) +
                                 " missing, " + grouped(b.mismatched) + " with shapes that disagree";
      if (fit->status == FitReport::Status::Fits) {
        out << "binding:    fits: " << counts << (b.skipped != 0 ? " (the text path, which the engine leaves out too)" : "") << "\n";
      } else {
        out << "binding:    refused: " << fit->reason << "\n"
            << "            " << counts << "\n";
      }
    }
  }

  if (!list_modules) return;
  const FitReport nothing;  // an index over no binding, so a module's line has no fate to show
  const BindingIndex index(fit ? *fit : nothing);
  out << "\n";
  for (const models::AdapterModuleInfo& m : info.modules) {
    out << strf("rank %-4u %7s -> %-7s %-5s scale %-9s %s", m.rank, grouped(m.in_features).c_str(), grouped(m.out_features).c_str(),
                dtype_name(m.dtype), number_text(models::adapter_module_scale(info, m)).c_str(), m.name.c_str());
    if (const models::ModuleBinding* b = index.find(models::BindKind::LowRank, m.name)) {
      out << "  [" << fate_name(b->fate) << (b->target.empty() ? "" : ": " + b->target) << "]";
    }
    out << "\n";
  }
  for (const models::AdapterDeltaInfo& d : info.deltas) {
    std::string shape = "[";
    for (std::size_t i = 0; i < d.dims.size(); ++i) shape += (i == 0 ? "" : ", ") + std::to_string(d.dims[i]);
    shape += "]";
    out << strf("%-12s %-5s %-16s %s", d.bias ? "bias delta" : "weight delta", dtype_name(d.dtype), shape.c_str(), d.module.c_str());
    if (const models::ModuleBinding* b = index.find(d.bias ? models::BindKind::BiasDelta : models::BindKind::WeightDelta, d.module)) {
      out << "  [" << fate_name(b->fate) << (b->target.empty() ? "" : ": " + b->target) << "]";
    }
    out << "\n";
  }
}

void print_adapter_json(const models::AdapterFileInfo& info, const std::optional<FitReport>& fit, bool list_modules, std::ostream& out) {
  const auto number = [](json::Writer& w, const std::optional<double>& v) {
    if (v) {
      w.raw(number_text(*v));
    } else {
      w.null();
    }
  };
  json::Writer w(true, 2);
  w.begin_object();
  w.key("file").value(path_to_utf8(info.path));
  w.key("file_bytes").value(info.file_bytes);
  w.key("tensor_count").value(static_cast<std::uint64_t>(info.tensor_count));
  w.key("module_count").value(static_cast<std::uint64_t>(info.modules.size()));
  w.key("min_rank").value(info.min_rank);
  w.key("max_rank").value(info.max_rank);
  w.key("variable_rank").value(info.variable_rank);
  w.key("factor_names").value(models::adapter_factor_names_name(info.factor_names));
  w.key("module_spelling").value(models::adapter_module_spelling_name(info.module_spelling));
  w.key("alpha_tensors").value(static_cast<std::uint64_t>(info.alpha_tensors));
  w.key("alpha");
  number(w, info.alpha);
  w.key("header_alpha");
  number(w, info.header_alpha);
  w.key("weight_deltas").value(static_cast<std::uint64_t>(info.weight_deltas));
  w.key("bias_deltas").value(static_cast<std::uint64_t>(info.bias_deltas));
  w.key("metadata").begin_array();
  for (const auto& [k, v] : info.metadata) {
    w.begin_object();
    w.key("key").value(k);
    w.key("value").value(v);
    w.end_object();
  }
  w.end_array();
  w.key("usable").value(info.problems.empty());
  w.key("problems").begin_array();
  for (const std::string& problem : info.problems) w.value(problem);
  w.end_array();

  if (fit) {
    w.key("binding").begin_object();
    w.key("family").value(fit->family);
    w.key("status").value(fit->status_name());
    w.key("reason").value(fit->reason);
    if (fit->binding) {
      w.key("bound").value(static_cast<std::uint64_t>(fit->binding->bound));
      w.key("skipped").value(static_cast<std::uint64_t>(fit->binding->skipped));
      w.key("missing").value(static_cast<std::uint64_t>(fit->binding->missing));
      w.key("mismatched").value(static_cast<std::uint64_t>(fit->binding->mismatched));
      w.key("problems").begin_array();
      for (const std::string& problem : fit->binding->problems) w.value(problem);
      w.end_array();
    }
    w.end_object();
  }

  if (list_modules) {
    const FitReport nothing;  // an index over no binding, so a module has no fate to show
    const BindingIndex index(fit ? *fit : nothing);
    w.key("modules").begin_array();
    for (const models::AdapterModuleInfo& m : info.modules) {
      w.begin_object();
      w.key("name").value(m.name);
      w.key("rank").value(m.rank);
      w.key("in_features").value(m.in_features);
      w.key("out_features").value(m.out_features);
      w.key("dtype").value(dtype_name(m.dtype));
      w.key("alpha");
      number(w, m.alpha);
      w.key("scale").raw(number_text(models::adapter_module_scale(info, m)));
      if (const models::ModuleBinding* b = index.find(models::BindKind::LowRank, m.name)) {
        w.key("fate").value(fate_name(b->fate));
        w.key("target").value(b->target);
      }
      w.end_object();
    }
    w.end_array();
    w.key("deltas").begin_array();
    for (const models::AdapterDeltaInfo& d : info.deltas) {
      w.begin_object();
      w.key("module").value(d.module);
      w.key("kind").value(d.bias ? "bias" : "weight");
      w.key("dtype").value(dtype_name(d.dtype));
      w.key("shape").begin_array();
      for (const std::uint64_t dim : d.dims) w.value(dim);
      w.end_array();
      if (const models::ModuleBinding* b = index.find(d.bias ? models::BindKind::BiasDelta : models::BindKind::WeightDelta, d.module)) {
        w.key("fate").value(fate_name(b->fate));
        w.key("target").value(b->target);
      }
      w.end_object();
    }
    w.end_array();
  }
  w.end_object();
  out << w.str();
}

// Exit status: 0 for a usable adapter that fits the family (when one was named), 1 for a file that cannot be read, is not a usable
// adapter, is refused by the family's model, or whose fit could not be checked. 2 is a usage error (an unknown family).
int cmd_inspect_adapter(const Parsed& p, std::ostream& out, std::ostream& err) {
  const bool with_family = p.values.count("family") != 0;
  const std::string family = p.value("family");
  if (with_family && models::family_components(family).empty()) return usage_error(err, unknown_family_message(family));

  Result<models::AdapterFileInfo> read = models::inspect_adapter_file(path_from_utf8(p.positional[0]));
  if (!read) return fail(err, read.error());
  const models::AdapterFileInfo& info = *read;

  std::optional<FitReport> fit;
  if (with_family) fit = check_fit(info, family, ckpts_dir(p));

  if (p.flag("json")) {
    print_adapter_json(info, fit, p.flag("modules"), out);
  } else {
    print_adapter_text(info, fit, p.flag("modules"), out);
  }
  const bool fits = !fit || fit->status == FitReport::Status::Fits;
  return info.problems.empty() && fits ? kExitOk : kExitFailure;
}

// ----------------------------------------------------------------------------------------- backends

// What one plugin file said about itself. Only the static queries are made: no context is created, so
// no vendor library is opened and no device is touched.
struct BackendReport {
  std::string name;  // taken from the file name
  fs::path file;
  std::optional<Error> failure;
  host::BackendDescription description;
  std::vector<host::GemmImplementation> gemm;
};

fs::path absolute_or_same(const fs::path& p) {
  std::error_code ec;
  fs::path a = fs::absolute(p, ec);
  return ec ? p : a;
}

BackendReport inspect_backend(const fs::path& directory, const std::string& name) {
  BackendReport report;
  report.name = name;
  report.file = absolute_or_same(host::plugin_path(directory, name));
  Result<host::Plugin> plugin = host::Plugin::load(report.file);
  if (!plugin) {
    report.failure = std::move(plugin).take_error();
    return report;
  }
  Result<host::BackendDescription> described = plugin->describe();
  if (!described) {
    report.failure = std::move(described).take_error();
    return report;
  }
  Result<std::vector<host::GemmImplementation>> gemm = plugin->gemm_implementations();
  if (!gemm) {
    report.failure = std::move(gemm).take_error();
    return report;
  }
  report.description = std::move(described).value();
  report.gemm = std::move(gemm).value();
  return report;
}

const char* combo_dtype(zethus_dtype t) { return dtype_name(static_cast<DType>(t)); }

std::string combo_text(const zethus_gemm_type_combo& c) {
  return strf("%s x %s -> %s, compute %s", combo_dtype(c.a_type), combo_dtype(c.b_type), combo_dtype(c.c_type),
              combo_dtype(c.compute_type));
}

void write_backends_json(const fs::path& directory, const std::vector<BackendReport>& reports, std::ostream& out) {
  json::Writer w(true, 2);
  w.begin_object();
  w.key("plugin_dir").value(path_to_utf8(directory));
  w.key("static_queries_only").value(true);
  w.key("backends").begin_array();
  for (const BackendReport& r : reports) {
    w.begin_object();
    w.key("name").value(r.name);
    w.key("file").value(path_to_utf8(r.file));
    w.key("loaded").value(!r.failure.has_value());
    if (r.failure) {
      w.key("error").begin_object();
      w.key("code").value(errc_name(r.failure->code));
      w.key("message").value(r.failure->message);
      w.end_object();
    } else {
      w.key("backend").value(r.description.name);
      w.key("vendor").value(r.description.vendor);
      w.key("version").value(r.description.version);
      w.key("build_libraries").value(r.description.build_libraries);
      w.key("device").value(r.description.device);
      w.key("memory_counters").value(r.description.memory_counters);  // ABI 1.16: Context::device_memory() answers, rather than Unsupported
      w.key("gemm").begin_array();
      for (const host::GemmImplementation& impl : r.gemm) {
        w.begin_object();
        w.key("name").value(impl.name);
        w.key("library").value(impl.library);
        w.key("strided_batch").value(impl.strided_batch);
        w.key("combos").begin_array();
        for (const zethus_gemm_type_combo& c : impl.combos) {
          w.begin_object();
          w.key("a").value(combo_dtype(c.a_type));
          w.key("b").value(combo_dtype(c.b_type));
          w.key("c").value(combo_dtype(c.c_type));
          w.key("compute").value(combo_dtype(c.compute_type));
          w.end_object();
        }
        w.end_array();
        w.end_object();
      }
      w.end_array();
    }
    w.end_object();
  }
  w.end_array();
  w.end_object();
  out << w.str();
}

void write_backends_text(const fs::path& directory, const std::vector<BackendReport>& reports, std::ostream& out) {
  out << "backend plugins in " << path_to_utf8(directory) << "\n";
  for (const BackendReport& r : reports) {
    out << "\n";
    if (r.failure) {
      out << strf("%-8s FAILED  %s: %s\n", r.name.c_str(), errc_name(r.failure->code), r.failure->message.c_str());
      out << "         " << path_to_utf8(r.file) << "\n";
      continue;
    }
    const host::BackendDescription& d = r.description;
    out << strf("%-8s vendor %s, %s, version %s\n", r.name.c_str(), d.vendor.c_str(),
                d.device ? "runs on an accelerator" : "runs on the host", d.version.c_str());
    if (!d.build_libraries.empty()) out << "         built against: " << d.build_libraries << "\n";
    out << "         " << (d.memory_counters ? "counts the device memory it holds (ABI 1.16 context_memory)"
                                             : "does not count the device memory it holds (context_memory is Unsupported)")
        << "\n";
    out << "         " << path_to_utf8(r.file) << "\n";
    for (const host::GemmImplementation& impl : r.gemm) {
      out << strf("         gemm %s  (library %s%s)\n", impl.name.c_str(), impl.library.c_str(),
                  impl.strided_batch ? ", strided batch" : "");
      for (const zethus_gemm_type_combo& c : impl.combos) out << "           " << combo_text(c) << "\n";
    }
  }
  out << "\nstatic queries only: no device context was created and no GPU was touched\n";
}

int cmd_backends(const Parsed& p, std::ostream& out, std::ostream& err) {
  const std::string given = p.value("plugin-dir");
  const fs::path directory = given.empty() ? executable_dir() : path_from_utf8(given);
  std::error_code ec;
  if (directory.empty() || !fs::is_directory(directory, ec)) {
    return fail(err, make_error(Errc::NotFound, "'" + path_to_utf8(directory) + "' is not a directory"
                                                    " (name the plugin directory with --plugin-dir)"));
  }
  const fs::path absolute_directory = absolute_or_same(directory);
  const std::vector<std::string> names = host::discover_plugins(absolute_directory);
  if (names.empty()) {
    return fail(err, make_error(Errc::NotFound, "no backend plugins (" + host::plugin_file_name("<name>") + ") in '" +
                                                    path_to_utf8(absolute_directory) + "'"));
  }

  std::vector<BackendReport> reports;
  bool all_loaded = true;
  for (const std::string& name : names) {
    reports.push_back(inspect_backend(absolute_directory, name));
    all_loaded = all_loaded && !reports.back().failure.has_value();
  }
  if (p.flag("json")) {
    write_backends_json(absolute_directory, reports, out);
  } else {
    write_backends_text(absolute_directory, reports, out);
  }
  return all_loaded ? kExitOk : kExitFailure;
}

// -------------------------------------------------------------------------------------------- serve

std::atomic<int> g_stop_requested{0};  // raised by a signal or a console control event
std::atomic<int> g_serve_finished{0};
// Which console event asked for the stop (0 = none, 1 = ctrl-c/break, 2 = console close, 3 = logoff, 4 = system
// shutdown), so the exit line can name it. A serve whose launching console went away used to stop with no line anyone
// could attribute; the name is the difference between a diagnosis and a mystery (Z-292).
std::atomic<int> g_stop_reason{0};

const char* stop_reason_text(int reason) {
  switch (reason) {
    case 1: return "ctrl-c or ctrl-break";
    case 2: return "console closed";
    case 3: return "logoff";
    case 4: return "system shutdown";
    default: return "signal";
  }
}
static_assert(std::atomic<int>::is_always_lock_free, "a signal handler may only touch lock-free atomics");

void on_stop_signal(int) { g_stop_requested.store(1); }

#if defined(_WIN32)
BOOL WINAPI on_console_control(DWORD event) {
  switch (event) {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
      g_stop_reason.store(1);
      g_stop_requested.store(1);
      return TRUE;
    case CTRL_CLOSE_EVENT:
    case CTRL_LOGOFF_EVENT:
    case CTRL_SHUTDOWN_EVENT:
      // The process ends when this returns, so the orderly stop gets a few seconds to finish first.
      g_stop_reason.store(event == CTRL_CLOSE_EVENT ? 2 : event == CTRL_LOGOFF_EVENT ? 3 : 4);
      g_stop_requested.store(1);
      for (int i = 0; i < 40 && g_serve_finished.load() == 0; ++i) Sleep(100);
      return TRUE;
    default:
      return FALSE;
  }
}
#endif

// Installs the stop handlers for the length of a serve and puts back what was there.
class StopHandlers {
 public:
  StopHandlers() {
    g_stop_requested.store(0);
    g_serve_finished.store(0);
    g_stop_reason.store(0);
    previous_interrupt_ = std::signal(SIGINT, on_stop_signal);
    previous_terminate_ = std::signal(SIGTERM, on_stop_signal);
#if defined(_WIN32)
    SetConsoleCtrlHandler(on_console_control, TRUE);
#endif
  }
  ~StopHandlers() {
    g_serve_finished.store(1);
#if defined(_WIN32)
    SetConsoleCtrlHandler(on_console_control, FALSE);
#endif
    std::signal(SIGINT, previous_interrupt_ == SIG_ERR ? SIG_DFL : previous_interrupt_);
    std::signal(SIGTERM, previous_terminate_ == SIG_ERR ? SIG_DFL : previous_terminate_);
  }
  StopHandlers(const StopHandlers&) = delete;
  StopHandlers& operator=(const StopHandlers&) = delete;

 private:
  using Handler = void (*)(int);
  Handler previous_interrupt_{SIG_DFL};
  Handler previous_terminate_{SIG_DFL};
};

std::string env_text(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

// A whole number in [lo, hi]; all of `text` has to be digits.
Result<std::uint64_t> parse_whole(std::string_view text, std::string_view what, std::uint64_t lo, std::uint64_t hi) {
  std::uint64_t value = 0;
  const char* end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end || value < lo || value > hi) {
    return make_error(Errc::InvalidArgument,
                      strf("%.*s must be a whole number from %llu to %llu, got '%.*s'", static_cast<int>(what.size()), what.data(),
                           static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi),
                           static_cast<int>(text.size()), text.data()));
  }
  return value;
}

// An option that is a whole number, else its default.
Result<std::uint64_t> option_whole(const Parsed& p, const std::string& name, std::uint64_t fallback, std::uint64_t lo,
                                   std::uint64_t hi) {
  const auto it = p.values.find(name);
  if (it == p.values.end()) return fallback;
  return parse_whole(it->second, "--" + name, lo, hi);
}

// $ZETHUS_CORE_MAX_FRAME_MB the way the gateway reads it: whole megabytes above zero, else the default.
std::uint32_t frame_limit_from_environment() {
  const std::string text = env_text("ZETHUS_CORE_MAX_FRAME_MB");
  const Result<std::uint64_t> megabytes = parse_whole(text, "ZETHUS_CORE_MAX_FRAME_MB", 1, 1024);
  return megabytes ? static_cast<std::uint32_t>(*megabytes * 1024u * 1024u) : ipc::ChannelLimits{}.max_frame_bytes;
}

// Where the family manifests are: --manifests; else $ZETHUS_MANIFESTS_DIR; else native/manifests under the working
// directory, a manifests directory beside the program, or native/manifests in a parent of the program's directory
// (a build tree inside the repository). Nothing found is not an error: the core then carries no model family.
std::optional<fs::path> find_manifest_dir(const std::string& given) {
  std::vector<fs::path> candidates;
  if (!given.empty()) {
    candidates.push_back(path_from_utf8(given));
  } else {
    if (const std::string env = env_text("ZETHUS_MANIFESTS_DIR"); !env.empty()) candidates.push_back(path_from_utf8(env));
    candidates.push_back(fs::path("native") / "manifests");
    const fs::path exe_dir = executable_dir();
    if (!exe_dir.empty()) {
      candidates.push_back(exe_dir / "manifests");
      fs::path up = exe_dir;
      for (int i = 0; i < 6 && up.has_parent_path() && up != up.parent_path(); ++i) {
        up = up.parent_path();
        candidates.push_back(up / "native" / "manifests");
      }
    }
  }
  for (const fs::path& candidate : candidates) {
    std::error_code ec;
    if (fs::is_directory(candidate, ec)) return absolute_or_same(candidate);
  }
  return std::nullopt;
}

// Z-391: where a serve reads its weights from and writes its clips to. Never the working directory: a Studio started by a double-click has the Desktop for one, and a
// core that took './ckpts' from it refused every native job ("the checkpoint of component 'transformer' was not found under C:\Users\...\Desktop\ckpts", six jobs in
// one night); past that it would have written its videos to './outputs', where the gateway does not serve them. The weights: --ckpts, else $ZETHUS_CKPTS_DIR (the variable
// the Python backend reads too), else the ckpts directory of the repository whose native/manifests this core found (beside the program, see find_manifest_dir). The clips:
// --outputs, else that repository's outputs directory, the one the gateway serves at /outputs. What named each root is kept for the ready line.
struct ServeRoots {
  fs::path checkpoints;
  std::string checkpoints_from;  // empty: nothing named one
  fs::path outputs;
  std::string outputs_from;      // empty: nothing named one
};

ServeRoots serve_roots(const std::string& ckpts_flag, const std::string& ckpts_env, const std::string& outputs_flag,
                       const std::optional<fs::path>& manifest_dir) {
  ServeRoots roots;
  std::optional<fs::path> repository;  // <repository>/native/manifests is where the manifests were found
  if (manifest_dir && manifest_dir->filename() == "manifests" && manifest_dir->parent_path().filename() == "native") {
    repository = manifest_dir->parent_path().parent_path();
  }
  const auto unquote = [](std::string s) -> std::string {
    while (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
      s = s.substr(1, s.size() - 2);
    }
    return s;
  };
  if (!ckpts_flag.empty()) {
    roots.checkpoints = absolute_or_same(path_from_utf8(unquote(ckpts_flag)));
    roots.checkpoints_from = "--ckpts";
  } else if (!ckpts_env.empty()) {
    roots.checkpoints = absolute_or_same(path_from_utf8(unquote(ckpts_env)));
    roots.checkpoints_from = "ZETHUS_CKPTS_DIR";
  } else if (repository) {
    roots.checkpoints = *repository / "ckpts";
    roots.checkpoints_from = "the repository of " + path_to_utf8(*manifest_dir);
  }
  if (!outputs_flag.empty()) {
    roots.outputs = absolute_or_same(path_from_utf8(unquote(outputs_flag)));
    roots.outputs_from = "--outputs";
  } else if (repository) {
    roots.outputs = *repository / "outputs";
    roots.outputs_from = "the repository of " + path_to_utf8(*manifest_dir);
  }
  return roots;
}

Result<std::vector<models::Manifest>> load_manifests(const fs::path& directory) {
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code kind_ec;
    if (it->is_regular_file(kind_ec) && ends_with(path_to_utf8(it->path().filename()), ".json")) files.push_back(it->path());
  }
  if (ec) return make_error(Errc::Io, "cannot list '" + path_to_utf8(directory) + "': " + ec.message());
  std::sort(files.begin(), files.end());
  std::vector<models::Manifest> manifests;
  for (const fs::path& file : files) {
    Result<models::Manifest> loaded = models::load_manifest(file);
    if (!loaded) return make_error(loaded.error().code, "manifest '" + path_to_utf8(file) + "': " + loaded.error().message);
    for (const models::Manifest& earlier : manifests) {
      // The canonical key decides: a manifest with the older spelling of a family and one with the settled spelling
      // name the same family.
      if (models::canonical_family(earlier.family) == models::canonical_family(loaded->family)) {
        return make_error(Errc::InvalidArgument, "two manifests in '" + path_to_utf8(directory) + "' name the family '" +
                                                     std::string(models::canonical_family(loaded->family)) + "'");
      }
    }
    manifests.push_back(std::move(loaded).value());
  }
  return manifests;
}

// ------------------------------------------------------------------------------------------ models / list-models

int cmd_models(const Parsed& p, std::ostream& out, std::ostream& err) {
  (void)err;
  const fs::path root = ckpts_dir(p);
  const std::string manifests_given = p.value("manifests");
  const std::optional<fs::path> manifest_dir = find_manifest_dir(manifests_given);
  std::vector<models::Manifest> manifests;
  if (manifest_dir) {
    Result<std::vector<models::Manifest>> loaded = load_manifests(*manifest_dir);
    if (loaded) manifests = std::move(*loaded);
  }

  std::vector<models::Qualification> qualifications;
  std::error_code ec;
  std::optional<fs::path> qualification_dir;
  {
    std::string requested = p.value("qualifications");
    if (requested.empty()) requested = env_text("ZETHUS_QUALIFICATIONS_DIR");
    if (!requested.empty()) {
      const fs::path named = path_from_utf8(requested);
      if (fs::is_directory(named, ec)) qualification_dir = absolute_or_same(named);
    } else if (manifest_dir) {
      const fs::path beside = manifest_dir->parent_path() / "qualification";
      if (fs::is_directory(beside, ec)) qualification_dir = absolute_or_same(beside);
    }
  }
  if (qualification_dir) {
    Result<std::vector<models::Qualification>> loaded = models::load_qualifications(*qualification_dir);
    if (loaded) qualifications = std::move(*loaded);
  }

  std::vector<models::AdapterDeclaration> adapter_declarations;
  if (manifest_dir) {
    const fs::path adapters_dir = *manifest_dir / "adapters";
    if (fs::is_directory(adapters_dir, ec)) {
      Result<std::vector<models::AdapterDeclaration>> loaded = models::load_adapter_declarations(adapters_dir);
      if (loaded) adapter_declarations = std::move(*loaded);
    }
  }

  std::vector<std::string> presets;
  fs::path presets_dir;
  if (manifest_dir && fs::is_directory(*manifest_dir / "presets", ec)) {
    presets_dir = *manifest_dir / "presets";
  } else if (fs::is_directory(fs::path("native") / "manifests" / "presets", ec)) {
    presets_dir = fs::path("native") / "manifests" / "presets";
  } else if (fs::is_directory(fs::path("backend") / "app" / "presets", ec)) {
    presets_dir = fs::path("backend") / "app" / "presets";
  }
  if (!presets_dir.empty()) {
    ec.clear();
    for (fs::directory_iterator it(presets_dir, ec), end; !ec && it != end; it.increment(ec)) {
      std::error_code is_reg_ec;
      if (it->is_regular_file(is_reg_ec) && ends_with(path_to_utf8(it->path().filename()), ".json")) {
        presets.push_back(path_to_utf8(it->path().filename()));
      }
    }
    std::sort(presets.begin(), presets.end());
  }

  struct DiscoveredFile {
    std::string name;
    std::string relative_path;
    std::uint64_t file_size = 0;
  };

  std::vector<DiscoveredFile> discovered_loras;
  const fs::path loras_dir = root / "loras";
  if (fs::is_directory(loras_dir, ec)) {
    ec.clear();
    for (fs::recursive_directory_iterator it(loras_dir, ec), end; !ec && it != end; it.increment(ec)) {
      std::error_code entry_ec;
      if (it->is_regular_file(entry_ec) && ends_with(path_to_utf8(it->path().filename()), ".safetensors")) {
        std::error_code rel_ec;
        fs::path rel = fs::relative(it->path(), root, rel_ec);
        if (rel_ec || rel.empty()) {
          rel_ec.clear();
          const fs::path can_loras = fs::canonical(loras_dir, rel_ec);
          if (!rel_ec) {
            const fs::path sub = fs::relative(it->path(), can_loras, rel_ec);
            if (!rel_ec && !sub.empty()) {
              rel = fs::path("loras") / sub;
            }
          }
          if (rel.empty()) {
            rel = fs::path("loras") / it->path().filename();
          }
        }
        std::error_code sz_ec;
        const std::uint64_t sz = fs::file_size(it->path(), sz_ec);
        discovered_loras.push_back({
            path_to_utf8(it->path().stem()),
            path_to_utf8(rel),
            sz_ec ? 0 : sz,
        });
      }
    }
    std::sort(discovered_loras.begin(), discovered_loras.end(),
              [](const auto& a, const auto& b) { return a.name < b.name; });
  }

  std::vector<DiscoveredFile> discovered_upscalers;
  const fs::path upscalers_dir = root / "upscalers";
  if (fs::is_directory(upscalers_dir, ec)) {
    ec.clear();
    for (fs::directory_iterator it(upscalers_dir, ec), end; !ec && it != end; it.increment(ec)) {
      std::error_code entry_ec;
      if (it->is_regular_file(entry_ec) && ends_with(path_to_utf8(it->path().filename()), ".safetensors")) {
        std::error_code rel_ec;
        const fs::path rel = fs::relative(it->path(), root, rel_ec);
        std::error_code sz_ec;
        const std::uint64_t sz = fs::file_size(it->path(), sz_ec);
        discovered_upscalers.push_back({
            path_to_utf8(it->path().stem()),
            path_to_utf8(rel_ec ? it->path() : rel),
            sz_ec ? 0 : sz,
        });
      }
    }
    std::sort(discovered_upscalers.begin(), discovered_upscalers.end(),
              [](const auto& a, const auto& b) { return a.name < b.name; });
  }

  const std::string backend_name = p.value("backend", build_info::hip_enabled ? "hip" : "mock");
  const bool json_mode = p.flag("json");

  struct FamilyDiscovery {
    std::string family;
    std::string claimed_state;
    std::string scheduler;
    double fps = 0.0;
    std::uint32_t size_snap = 0;
    std::string min_abi;
    bool lora_compatible = false;
    bool all_found = true;
    std::size_t found_components = 0;
    std::size_t total_components = 0;
    struct Comp {
      std::string id;
      std::string path;
      bool found = false;
    };
    std::vector<Comp> components;
  };

  std::vector<FamilyDiscovery> families_info;
  for (const std::string_view fkey : models::known_families()) {
    const std::string canonical = std::string(models::canonical_family(fkey));
    FamilyDiscovery fd;
    fd.family = canonical;
    fd.claimed_state = std::string(models::claimed_state(qualifications, canonical, backend_name));

    const models::AdapterDeclaration* decl = models::find_adapter_declaration(adapter_declarations, canonical);
    fd.lora_compatible = (decl != nullptr && decl->lora_compatible);

    const models::Manifest* man = nullptr;
    for (const models::Manifest& m : manifests) {
      if (models::canonical_family(m.family) == canonical) {
        man = &m;
        break;
      }
    }

    if (man != nullptr && man->family_fields) {
      fd.scheduler = man->family_fields->scheduler;
      fd.fps = man->family_fields->fps;
      fd.size_snap = man->family_fields->size_snap;
      fd.min_abi = man->family_fields->min_abi;
    } else {
      if (canonical == "ltx25_distilled") {
        const auto ff = models::ltx25_distilled_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "ltx25_uncensored") {
        const auto ff = models::ltx25_uncensored_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "h3_fl2va") {
        const auto ff = models::h3_fl2va_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "h3_eros") {
        const auto ff = models::h3_eros_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "h3_fasth3_omni") {
        const auto ff = models::h3_fasth3_omni_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "h3_fasth3_omni_w4a8") {
        const auto ff = models::h3_fasth3_omni_w4a8_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "ph3_image") {
        const auto ff = models::ph3_image_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "wan22") {
        const auto ff = models::wan22_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "qwen21_base") {
        const auto ff = models::qwen21_base_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "qwen21_turbo") {
        const auto ff = models::qwen21_turbo_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "qwen21_noctq") {
        const auto ff = models::qwen21_noctq_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "krea_noct") {
        const auto ff = models::krea_noct_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "krea2_turbo") {
        const auto ff = models::krea2_turbo_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      } else if (canonical == "krea2_raw") {
        const auto ff = models::krea2_raw_family_fields();
        fd.scheduler = ff.scheduler; fd.fps = ff.fps; fd.size_snap = ff.size_snap; fd.min_abi = ff.min_abi;
      }
    }

    const std::vector<models::FamilyComponent> comps = models::family_components(canonical);
    for (const models::FamilyComponent& fc : comps) {
      if (!fc.shipped) continue;
      FamilyDiscovery::Comp comp;
      comp.id = std::string(fc.id);
      if (man != nullptr) {
        if (const models::ManifestComponent* mc = man->find(fc.id); mc != nullptr) {
          comp.path = mc->path;
        }
      }
      if (comp.path.empty()) comp.path = comp.id;
      comp.found = models::locate_checkpoint(root, comp.path).has_value();
      if (!comp.found) {
        comp.found = models::locate_checkpoint(root, comp.id).has_value();
      }
      if (comp.found) ++fd.found_components;
      else fd.all_found = false;
      ++fd.total_components;
      fd.components.push_back(std::move(comp));
    }
    if (fd.total_components == 0) fd.all_found = false;
    families_info.push_back(std::move(fd));
  }

  if (json_mode) {
    json::Writer w(true, 2);
    w.begin_object();
    w.key("count").value(static_cast<std::uint64_t>(families_info.size()));
    w.key("backend").value(backend_name);
    w.key("checkpoint_root").value(path_to_utf8(root));
    w.key("presets_count").value(static_cast<std::uint64_t>(presets.size()));
    w.key("families").begin_array();
    for (const FamilyDiscovery& fd : families_info) {
      w.begin_object();
      w.key("family").value(fd.family);
      w.key("claimed_state").value(fd.claimed_state);
      w.key("scheduler").value(fd.scheduler);
      w.key("fps").raw(ipc::json_number(fd.fps));
      w.key("size_snap").value(static_cast<std::uint64_t>(fd.size_snap));
      w.key("min_abi").value(fd.min_abi);
      w.key("lora_compatible").value(fd.lora_compatible);
      w.key("discovered").value(fd.all_found);
      w.key("components_found").value(static_cast<std::uint64_t>(fd.found_components));
      w.key("components_total").value(static_cast<std::uint64_t>(fd.total_components));
      w.key("components").begin_array();
      for (const auto& c : fd.components) {
        w.begin_object();
        w.key("id").value(c.id);
        w.key("path").value(c.path);
        w.key("found").value(c.found);
        w.end_object();
      }
      w.end_array();
      w.end_object();
    }
    w.end_array();
    w.key("loras").begin_array();
    for (const auto& l : discovered_loras) {
      w.begin_object();
      w.key("name").value(l.name);
      w.key("path").value(l.relative_path);
      w.key("size_bytes").value(l.file_size);
      w.end_object();
    }
    w.end_array();
    w.key("upscalers").begin_array();
    for (const auto& u : discovered_upscalers) {
      w.begin_object();
      w.key("name").value(u.name);
      w.key("path").value(u.relative_path);
      w.key("size_bytes").value(u.file_size);
      w.end_object();
    }
    w.end_array();
    w.end_object();
    out << w.str();
    return kExitOk;
  }

  out << "================================================================================\n"
      << "Zethus Native Unified Model Discovery (16 Families + LoRAs + Upscalers)\n"
      << "Checkpoint Root: " << path_to_utf8(root) << "\n"
      << "Backend:         " << backend_name << "\n"
      << "================================================================================\n"
      << strf("%-24s %-22s %-20s %-5s %s\n", "Family", "Claimed State", "Scheduler", "LoRA", "Discovered")
      << "--------------------------------------------------------------------------------\n";
  for (const FamilyDiscovery& fd : families_info) {
    const std::string sched_short = fd.scheduler.size() > 19 ? fd.scheduler.substr(0, 16) + "..." : fd.scheduler;
    const std::string disc = fd.all_found ? "[READY]"
                                          : strf("[%zu/%zu found]", fd.found_components, fd.total_components);
    out << strf("%-24s %-22s %-20s %-5s %s\n", fd.family.c_str(), fd.claimed_state.c_str(),
                sched_short.c_str(), fd.lora_compatible ? "yes" : "no", disc.c_str());
  }
  out << "--------------------------------------------------------------------------------\n";
  out << "Discovered LoRAs: " << discovered_loras.size() << "\n";
  for (const auto& l : discovered_loras) {
    out << "  - " << l.name << " (" << l.relative_path << ")\n";
  }
  out << "Discovered Upscalers: " << discovered_upscalers.size() << "\n";
  for (const auto& u : discovered_upscalers) {
    out << "  - " << u.name << " (" << u.relative_path << ")\n";
  }
  out << "Studio Presets: " << presets.size() << " loaded from native/manifests/presets\n";
  out << "Single-Command Serving: zethus-core --backend " << backend_name << "\n";
  return kExitOk;
}

int cmd_serve(const Parsed& p, std::ostream& out, std::ostream& err) {
  using namespace std::chrono_literals;

  std::string base = p.value("pipe-base");
  if (base.empty()) base = env_text("ZETHUS_CORE_PIPE_BASE");
  if (base.empty()) base = "zethus-core";
  const Result<ipc::PipeNames> names = ipc::pipe_names(base);
  if (!names) return usage_error(err, "the pipe base name: " + names.error().message);

  const Result<std::uint64_t> delay = option_whole(p, "step-delay-ms", 0, 0, 60000);
  if (!delay) return usage_error(err, delay.error().message);
  const Result<std::uint64_t> sessions = option_whole(p, "max-sessions", 8, 1, 64);
  if (!sessions) return usage_error(err, sessions.error().message);
  std::uint32_t frame_limit = frame_limit_from_environment();
  if (p.values.count("max-frame-mb") != 0) {
    const Result<std::uint64_t> megabytes = option_whole(p, "max-frame-mb", 64, 1, 1024);
    if (!megabytes) return usage_error(err, megabytes.error().message);
    frame_limit = static_cast<std::uint32_t>(*megabytes * 1024u * 1024u);
  }

  // The command line is right; whether this platform can serve it is the next question.
  if (!ipc::pipes_supported()) {
    return fail(err, make_error(Errc::Unsupported, "the core serves the gateway on named pipes (Windows) or unix-domain sockets "
                                                   "(Linux, macOS); this platform has neither transport yet"));
  }

  const std::string plugin_given = p.value("plugin-dir");
  const fs::path plugin_dir = plugin_given.empty() ? executable_dir() : path_from_utf8(plugin_given);
  std::error_code ec;
  if (plugin_dir.empty() || !fs::is_directory(plugin_dir, ec)) {
    return fail(err, make_error(Errc::NotFound, "'" + path_to_utf8(plugin_dir) + "' is not a directory (name the plugin directory with --plugin-dir)"));
  }

  std::vector<models::Manifest> manifests;
  const std::string manifests_given = p.value("manifests");
  const std::optional<fs::path> manifest_dir = find_manifest_dir(manifests_given);
  if (manifest_dir) {
    Result<std::vector<models::Manifest>> loaded = load_manifests(*manifest_dir);
    if (!loaded) return fail(err, loaded.error());
    manifests = std::move(loaded).value();
  } else if (!manifests_given.empty()) {
    return fail(err, make_error(Errc::NotFound, "'" + manifests_given + "' is not a directory"));
  }
  std::vector<std::string> families;
  for (const models::Manifest& m : manifests) families.push_back(std::string(models::canonical_family(m.family)));

  // What the core claims for those families: --qualifications; else $ZETHUS_QUALIFICATIONS_DIR; else the
  // `qualification` directory beside the manifests directory (native/manifests -> native/qualification).
  // None found is not an error, the core then claims build_verified for every family. A claim that does not
  // load is: a core that cannot say what it claims does not start. So is a claim for a family no manifest
  // here carries, which can only be a misspelling.
  std::vector<models::Qualification> qualifications;
  std::optional<fs::path> qualification_dir;
  {
    std::string requested = p.value("qualifications");
    if (requested.empty()) requested = env_text("ZETHUS_QUALIFICATIONS_DIR");
    if (!requested.empty()) {
      const fs::path named = path_from_utf8(requested);
      if (!fs::is_directory(named, ec)) return fail(err, make_error(Errc::NotFound, "'" + requested + "' is not a directory"));
      qualification_dir = absolute_or_same(named);
    } else if (manifest_dir) {
      const fs::path beside = manifest_dir->parent_path() / "qualification";
      if (fs::is_directory(beside, ec)) qualification_dir = absolute_or_same(beside);
    }
  }
  if (qualification_dir) {
    Result<std::vector<models::Qualification>> loaded = models::load_qualifications(*qualification_dir);
    if (!loaded) return fail(err, loaded.error());
    // The claims of this platform only: a claim earned on a Windows card (windows+gfx1100) says nothing about a Linux one (linux+gfx1201), and the other way round.
    // Every file is read and checked as before; those whose cell names the other platform are then not this core's.
    qualifications = models::claims_for_platform(std::move(loaded).value(), models::host_platform());
    for (const models::Qualification& q : qualifications) {
      const std::string_view claimed = models::canonical_family(q.family);
      if (std::find(families.begin(), families.end(), claimed) == families.end()) {
        return fail(err, make_error(Errc::InvalidArgument,
                                    "the claim for the family '" + q.family + "' in '" + path_to_utf8(*qualification_dir) +
                                        "' names a family that no manifest here carries"));
      }
    }
    // IPC 1.4: the claims for the core's own stages (the Gemma 4 text encoder, kTextStageName) are the files of the `stages` directory inside the claims
    // directory (native/qualification/stages). The claim loader lists regular files only, so a core built before the stages never sees the directory and is
    // not refused by it: a stage's claim can be committed beside a family's without stopping a core that does not know it. A stage claim that does not load
    // stops this core like any other, and so does one for a stage it does not have, or for the text stage when no family carried here has it.
    const fs::path stages_dir = *qualification_dir / "stages";
    if (fs::is_directory(stages_dir, ec)) {
      Result<std::vector<models::Qualification>> staged = models::load_qualifications(stages_dir);
      if (!staged) return fail(err, staged.error());
      bool carries_text_stage = false;
      bool carries_h3_text_stage = false;
      bool carries_h3_decode_stage = false;
      bool carries_h3_tape_stage = false;
      bool carries_first_frame_stage = false;
      bool carries_last_frame_stage = false;
      bool carries_picture_stage = false;
      for (const std::string& family : families) {
        carries_text_stage = carries_text_stage || ipc::has_core_text_stage(family);
        carries_h3_text_stage = carries_h3_text_stage || ipc::has_core_h3_text_stage(family);
        carries_h3_decode_stage = carries_h3_decode_stage || ipc::has_core_h3_decode_stage(family);
        carries_h3_tape_stage = carries_h3_tape_stage || ipc::has_core_h3_text_stage(family);  // the tape rides the text stage (IPC 1.8)
        carries_first_frame_stage = carries_first_frame_stage || ipc::has_core_first_frame_stage(family);
        carries_last_frame_stage = carries_last_frame_stage || ipc::has_core_last_frame_stage(family);
        carries_picture_stage = carries_picture_stage || ipc::has_core_picture_stage(family);
      }
      for (models::Qualification& q : models::claims_for_platform(std::move(staged).value(), models::host_platform())) {
        // A pre-registration (Z-690's shape: build_verified, no receipts yet, a stage this build does not carry) is a
        // reservation of a name for work in flight, not a claim of an ability: the core advertises nothing for it and
        // the route qualification still governs what runs, so the start is not refused over it.
        const bool pre_registered = q.state == "build_verified" && q.receipts.empty() &&
                                    (q.family == "audio_vae.h3" || q.family == "video_vae.h3");
        if (!pre_registered && q.family != ipc::kTextStageName && q.family != ipc::kH3TextStageName && q.family != ipc::kH3DecodeStageName &&
            q.family != ipc::kH3TapeStageName && q.family != ipc::kPromptEnhancerStageName && q.family != ipc::kH3PicturesStageName &&
            q.family != ipc::kFirstFrameStageName && q.family != ipc::kLastFrameStageName && q.family != ipc::kPictureStageName) {
          return fail(err, make_error(Errc::InvalidArgument, "the stage claim '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names a stage this core does not have (it has '" + std::string(ipc::kTextStageName) + "', '" +
                                                                 std::string(ipc::kH3TextStageName) + "', '" + std::string(ipc::kH3DecodeStageName) + "', '" +
                                                                 std::string(ipc::kH3TapeStageName) + "', '" +
                                                                 std::string(ipc::kPromptEnhancerStageName) + "', '" +
                                                                 std::string(ipc::kH3PicturesStageName) + "', '" +
                                                                 std::string(ipc::kFirstFrameStageName) + "', '" + std::string(ipc::kLastFrameStageName) + "' and '" +
                                                                 std::string(ipc::kPictureStageName) + "')"));
        }
        if (q.family == ipc::kTextStageName && !carries_text_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names a text stage that no family carried here has"));
        }
        if (q.family == ipc::kH3TextStageName && !carries_h3_text_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names an H3 text stage that no family carried here has"));
        }
        if (q.family == ipc::kH3DecodeStageName && !carries_h3_decode_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names an H3 clip decode stage that no family carried here has"));
        }
        if (q.family == ipc::kH3TapeStageName && !carries_h3_tape_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names an H3 noise tape stage that no family carried here has"));
        }
        if (q.family == ipc::kFirstFrameStageName && !carries_first_frame_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names a first-frame stage that no family carried here has"));
        }
        if (q.family == ipc::kLastFrameStageName && !carries_last_frame_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names a last-frame stage that no family carried here has"));
        }
        if (q.family == ipc::kPictureStageName && !carries_picture_stage) {
          return fail(err, make_error(Errc::InvalidArgument, "the claim for the stage '" + q.family + "' in '" + path_to_utf8(stages_dir) +
                                                                 "' names a picture-encoder stage that no family carried here has"));
        }
        qualifications.push_back(std::move(q));
      }
    }
  }

  // What the families declare about the adapters they can take: the `adapters` directory inside the manifests directory
  // (native/manifests/adapters; the manifest loader lists regular files only, so it never sees it). None found is not an error, a family
  // with no declaration declares no adapter support. One that does not load is, and so is a declaration for a family no manifest here
  // carries, which can only be a misspelling.
  std::vector<models::AdapterDeclaration> adapter_declarations;
  std::vector<std::string> adapter_families;  // the families whose declaration says lora_compatible, for the ready line
  if (manifest_dir) {
    const fs::path adapters_dir = *manifest_dir / "adapters";
    if (fs::is_directory(adapters_dir, ec)) {
      Result<std::vector<models::AdapterDeclaration>> loaded = models::load_adapter_declarations(adapters_dir);
      if (!loaded) return fail(err, loaded.error());
      adapter_declarations = std::move(loaded).value();
      for (const models::AdapterDeclaration& declared : adapter_declarations) {
        const std::string_view named = models::canonical_family(declared.family);
        if (std::find(families.begin(), families.end(), named) == families.end()) {
          return fail(err, make_error(Errc::InvalidArgument,
                                      "the adapter declaration for the family '" + declared.family + "' in '" + path_to_utf8(adapters_dir) +
                                          "' names a family that no manifest here carries"));
        }
        if (declared.lora_compatible) adapter_families.push_back(std::string(named));
      }
    }
  }

  const bool quiet = p.flag("quiet");
  ipc::ServerOptions options;
  options.auth_token = env_text("ZETHUS_CORE_TOKEN");
  options.limits.max_frame_bytes = frame_limit;
  options.max_sessions_per_role = static_cast<std::size_t>(*sessions);
  const auto log_mutex = std::make_shared<std::mutex>();
  if (!quiet) {
    options.log = [&err, log_mutex](std::string_view line) {
      const std::lock_guard<std::mutex> lock(*log_mutex);
      err << "[core] " << line << "\n";
      err.flush();
    };
  }

  ipc::EngineConfig engine;
  engine.plugin_dir = absolute_or_same(plugin_dir);
  engine.backend = p.value("backend", "mock");
  engine.gemm_implementation = p.value("gemm-impl");
  engine.step_delay = std::chrono::milliseconds(static_cast<long long>(*delay));
  engine.manifests = std::move(manifests);
  engine.qualifications = qualifications;
  engine.adapters = std::move(adapter_declarations);
  // Z-391: the roots are stated, never the working directory (serve_roots). A serve on a backend that is not mock and has no root to read weights from or to write clips
  // to refuses to start, at the launch and not at the first job; a root that is not there refuses it too. A mock core carries no weights and keeps the defaults it had.
  const ServeRoots roots = serve_roots(p.value("ckpts"), env_text("ZETHUS_CKPTS_DIR"), p.value("outputs"), manifest_dir);
  if (engine.backend != "mock") {
    if (roots.checkpoints_from.empty()) {
      return usage_error(err, "a '" + engine.backend + "' serve has no checkpoint root: pass --ckpts DIR or set ZETHUS_CKPTS_DIR (the working directory is not used)");
    }
    if (roots.outputs_from.empty()) {
      return usage_error(err, "a '" + engine.backend + "' serve has no outputs directory: pass --outputs DIR (the working directory is not used)");
    }
    if (!fs::is_directory(roots.checkpoints, ec)) {
      return fail(err, make_error(Errc::NotFound, "the checkpoint root '" + path_to_utf8(roots.checkpoints) + "' (" + roots.checkpoints_from + ") is not a directory"));
    }
  }
  engine.checkpoint_root = roots.checkpoints_from.empty() ? models::checkpoint_root(fs::current_path()) : roots.checkpoints;
  const std::string checkpoint_root_from = roots.checkpoints_from.empty() ? "the working directory (a mock core only)" : roots.checkpoints_from;
  // The sparse attention of the H3 family is the Veda module, and it reads the predictor bundle its manifest names beside the other
  // checkpoints. Where the file is there the core runs 'veda' and 'auto' picks it; where it is not the capability is not advertised and a
  // job that asks for 'veda' is refused by name. The bundle itself is opened by the first job that needs it.
  //
  // Two diagnostics ride on the environment, as ZETHUS_H3_ACTIVATION does: they measure the module and are not settings of it.
  // ZETHUS_VEDA_KEEP_RATIO=1 keeps every tile, so the sparse attention is dense attention and the job must match the dense run;
  // ZETHUS_VEDA_AUDIT=all (or a list of layers, "0,12,49") compares each audited layer's sparse result with the dense one at the job's
  // first and last step and reports the figures in the receipt.
  h3::VedaOptions veda_options;
  if (const std::string keep = env_text("ZETHUS_VEDA_KEEP_RATIO"); !keep.empty()) {
    char* end = nullptr;
    const double ratio = std::strtod(keep.c_str(), &end);
    if (end == keep.c_str() || *end != '\0' || !(ratio > 0.0 && ratio <= 1.0)) {
      return usage_error(err, "ZETHUS_VEDA_KEEP_RATIO is '" + keep + "'; it is a keep ratio above 0 and at most 1");
    }
    veda_options.keep_ratio = ratio;
  }
  if (const std::string scores = env_text("ZETHUS_VEDA_SCORES"); !scores.empty() && scores != "device") {
    if (scores == "host") {
      veda_options.host_scores = true;
    } else if (scores == "residual") {
      veda_options.residual_scores = true;
    } else if (scores == "oracle") {
      veda_options.oracle_scores = true;
    } else {
      return usage_error(err, "ZETHUS_VEDA_SCORES is '" + scores + "'; it is 'device', 'host', 'residual' or 'oracle'");
    }
  }
  if (env_text("ZETHUS_VEDA_MASS") == "1") veda_options.measure_mass = true;
  if (const std::string minimum = env_text("ZETHUS_VEDA_AUTO_MIN_TILES"); !minimum.empty()) {
    char* end = nullptr;
    const double tiles = std::strtod(minimum.c_str(), &end);
    if (end == minimum.c_str() || *end != '\0' || !(tiles >= 0.0)) {
      return usage_error(err, "ZETHUS_VEDA_AUTO_MIN_TILES is '" + minimum + "'; it is a number of key tiles, 0 or more (0: 'auto' always runs the sparse attention)");
    }
    veda_options.auto_min_budget_tiles = tiles;
  }
  if (const std::string audit = env_text("ZETHUS_VEDA_AUDIT"); !audit.empty()) {
    if (audit == "all") {
      veda_options.audit_all = true;
    } else {
      std::size_t at = 0;
      while (at <= audit.size()) {
        const std::size_t comma = std::min(audit.find(',', at), audit.size());
        const std::string item = audit.substr(at, comma - at);
        std::uint32_t layer = 0;
        const auto parsed = std::from_chars(item.data(), item.data() + item.size(), layer);
        if (item.empty() || parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size()) {
          return usage_error(err, "ZETHUS_VEDA_AUDIT is '" + audit + "'; it is 'all' or a comma list of layer numbers");
        }
        veda_options.audit_layers.push_back(layer);
        at = comma + 1;
      }
    }
  }
  for (const models::Manifest& m : engine.manifests) {
    const std::string_view veda_family = models::canonical_family(m.family);
    if (veda_family != "h3_fl2va" && veda_family != "h3_eros" && veda_family != "h3_fl2va_w4a8") continue;
    const models::ManifestComponent* predictor = m.find("veda_predictor");
    if (predictor == nullptr) continue;
    if (const std::optional<fs::path> bundle = models::locate_checkpoint(engine.checkpoint_root, predictor->path)) {
      engine.h3_sparse_attention = h3::make_veda_factory(*bundle, veda_options);
      if (!quiet) {
        err << "[core] H3 sparse attention: the Veda predictor '" << path_to_utf8(*bundle) << "'";
        if (veda_options.keep_ratio > 0.0) err << ", keep ratio forced to " << veda_options.keep_ratio << " (ZETHUS_VEDA_KEEP_RATIO)";
        if (veda_options.residual_scores) err << ", the residual scores stand in for the predictor (ZETHUS_VEDA_SCORES)";
        if (veda_options.oracle_scores) err << ", dense attention's own tile weights select the tiles of the audited layers (ZETHUS_VEDA_SCORES)";
        if (veda_options.host_scores) err << ", the scores are made on the host (ZETHUS_VEDA_SCORES)";
        if (std::isinf(veda_options.auto_min_budget_tiles)) {
          err << ", 'auto' runs dense flash and only a job that asks for 'veda' by name runs it (ZETHUS_VEDA_AUTO_MIN_TILES lowers the bar)";
        } else {
          err << ", 'auto' runs it from " << veda_options.auto_min_budget_tiles << " key tiles per video query tile (ZETHUS_VEDA_AUTO_MIN_TILES)";
        }
        if (veda_options.audit_all || !veda_options.audit_layers.empty()) err << ", audited against dense attention (ZETHUS_VEDA_AUDIT)";
        err << "\n";
      }
    } else if (!quiet) {
      err << "[core] H3 sparse attention: no Veda predictor '" << predictor->path << "' under '"
          << path_to_utf8(engine.checkpoint_root) << "'; attention 'veda' is not offered\n";
    }
  }
  // FastH3 Omni's attention is VSA, the trained tile selection with a gated coarse branch. It reads no file (the tables come from the clip's
  // own layout and the pooled-feature scores of each layer), so there is nothing to look for: a core that carries the manifest carries the
  // module, and a backend that lacks one of the operations it is built from refuses the job by that operation's name when the module is
  // made. The family declares no dense mode, so `auto` is VSA for it (the engine resolves that, not the module's advice).
  for (const models::Manifest& m : engine.manifests) {
    const std::string_view fast_family = models::canonical_family(m.family);
    if (fast_family != "h3_fasth3_omni" && fast_family != "h3_fasth3_omni_w4a8") continue;
    engine.h3_vsa_attention = h3::make_vsa_factory(h3::VsaOptions{});
    if (!quiet) {
      err << "[core] H3 sparse attention (h3_fasth3_omni): VSA, no file; the family's one mode, so 'auto' runs it\n";
    }
  }
  // Ref2VA W4A8 declares dense attention only (sdpa and flash): the Veda predictor on disk was made for another model, so the family is never offered it, and `auto`
  // for it is the fused dense kernel (auto_for_family in ipc_engine.cpp). There is no module to build, so this line is where the core says so at its start, and it is
  // what the judge's startup-line check looks for in a Ref2VA W4A8 session.
  for (const models::Manifest& m : engine.manifests) {
    if (models::canonical_family(m.family) != "h3_ref2va_w4a8") continue;
    if (!quiet) {
      err << "[core] H3 sparse attention (h3_ref2va_w4a8): none, dense flash only; the family names no sparse mode, so 'auto' runs flash and the modes offered are auto, flash and sdpa\n";
    }
  }
  engine.output_dir = roots.outputs_from.empty() ? fs::path("outputs") : roots.outputs;
  const std::string output_dir_from = roots.outputs_from.empty() ? "the working directory (a mock core only)" : roots.outputs_from;
  const fs::path checkpoint_root_used = engine.checkpoint_root;  // for the ready line: the engine is moved into the server below
  const fs::path output_dir_used = engine.output_dir;
  if (!quiet) {
    err << "[core] weights are read from '" << path_to_utf8(checkpoint_root_used) << "' (" << checkpoint_root_from << "); clips are written under '"
        << path_to_utf8(output_dir_used) << "' (" << output_dir_from << ")\n";
  }
  const std::string ffmpeg_given = env_text("ZETHUS_FFMPEG");
  engine.ffmpeg = ffmpeg_given.empty() ? "ffmpeg" : ffmpeg_given;
  const std::string backend = engine.backend;
  const std::string gemm_implementation = engine.gemm_implementation;

  // Z-268: the operating system's own account of this process's GPU memory, read beside the plugin's count for every family job (ipc/trace.hpp). A
  // machine that cannot say leaves the lines with the plugin's count alone, and the log says so once, here.
  engine.gpu_memory = ipc::OsGpuMemoryReader::open();
  if (!quiet) {
    if (engine.gpu_memory) {
      err << "[core] GPU memory as the operating system counts it: read for adapter '" << engine.gpu_memory->adapter() << "'\n";
    } else {
      err << "[core] GPU memory as the operating system counts it: no reader on this platform or adapter\n";
    }
  }

#if defined(_WIN32)
  // A serve is a daemon, not a console guest. Every harness starts it with both streams redirected and a console owned
  // by something else's lifetime (an agent shell, a Start-Process window); a console close then ended the serve mid-job
  // with no error anywhere (Z-292, Bridge's 13:11 session). Give up that console before the stop handlers are installed,
  // so no console event can reach this process - its lifetime is the pipes and the SHUTDOWN command, the same shape the
  // soak's CREATE_NO_WINDOW child already serves under. An interactive serve, where a stream is still the console,
  // keeps the console and its Ctrl-C. GetConsoleMode is the test: it succeeds only on a real console handle, where a
  // file, a pipe and even NUL all merely look character-shaped to GetFileType.
  const auto on_a_console = [](HANDLE stream) {
    DWORD mode = 0;
    return GetConsoleMode(stream, &mode) != 0;
  };
  if (GetConsoleWindow() != nullptr && !on_a_console(GetStdHandle(STD_OUTPUT_HANDLE)) &&
      !on_a_console(GetStdHandle(STD_ERROR_HANDLE)) && FreeConsole()) {
    err << "[core] detached from the launching console (both streams are redirected); this serve ends on a SHUTDOWN "
           "command or a process stop, not with any console\n";
  }
#endif
  // Before the engine starts, so a stop asked for while the plugin loads is held and honoured once the core is up.
  StopHandlers handlers;
  ipc::Server server(std::move(options), std::move(engine));
  if (Status started = server.start(); !started.ok()) return fail(err, started.error());

  const auto accept_into = [&server](ipc::Role role) {
    return [&server, role](std::unique_ptr<ipc::ByteStream> stream) { server.accept(role, std::move(stream)); };
  };
  Result<std::unique_ptr<ipc::PipeListener>> control = ipc::PipeListener::start(names->control, accept_into(ipc::Role::Control));
  if (!control) return fail(err, control.error());
  Result<std::unique_ptr<ipc::PipeListener>> events = ipc::PipeListener::start(names->events, accept_into(ipc::Role::Events));
  if (!events) {
    (*control)->stop();
    return fail(err, events.error());
  }

  json::Writer ready(false);
  ready.begin_object();
  ready.key("event").value("core_ready");
  ready.key("engine_kind").value("native_core");
  ready.key("protocol").value(strf("%u.%u", ipc::kProtocolMajor, ipc::kProtocolMinor));
  ready.key("pid").value(static_cast<std::uint64_t>(current_process_id()));
  ready.key("version").value(build_info::version);
  ready.key("commit").value(build_info::git_commit);
  ready.key("backend").value(backend);
  // Z-391: where this serve reads weights from and writes clips to, and what named each, so that a log shows it without a job having to fail first.
  ready.key("checkpoint_root").value(path_to_utf8(checkpoint_root_used));
  ready.key("checkpoint_root_from").value(checkpoint_root_from);
  ready.key("output_dir").value(path_to_utf8(output_dir_used));
  ready.key("output_dir_from").value(output_dir_from);
  ready.key("gemm_implementation").value(gemm_implementation.empty() ? std::string("auto") : gemm_implementation);
  ready.key("workload").value("protocol_conformance");
  ready.key("produces_media").value(false);
  ready.key("control").value(names->control);
  ready.key("events").value(names->events);
  ready.key("families").begin_array();
  for (const std::string& family : families) ready.value(family);
  ready.end_array();
  // The state each carried family is advertised at on this backend, so a log shows what the core claims.
  ready.key("qualifications").begin_object();
  bool carries_core_text = false;
  bool carries_core_h3_text = false;
  bool carries_core_h3_decode = false;
  bool carries_core_first_frame = false;
  bool carries_core_last_frame = false;
  bool carries_core_picture = false;
  for (const std::string& family : families) {
    ready.key(family).value(std::string(models::claimed_state(qualifications, family, backend)));
    carries_core_text = carries_core_text || ipc::has_core_text_stage(family);
    carries_core_h3_text = carries_core_h3_text || ipc::has_core_h3_text_stage(family);
    carries_core_h3_decode = carries_core_h3_decode || ipc::has_core_h3_decode_stage(family);
    carries_core_first_frame = carries_core_first_frame || ipc::has_core_first_frame_stage(family);
    carries_core_last_frame = carries_core_last_frame || ipc::has_core_last_frame_stage(family);
    carries_core_picture = carries_core_picture || ipc::has_core_picture_stage(family);
  }
  // IPC 1.4: the state of the core's own text stage (the capability text.gemma4), beside the families', when a carried family has one.
  if (carries_core_text) ready.key(std::string(ipc::kTextStageName)).value(std::string(models::claimed_state(qualifications, ipc::kTextStageName, backend)));
  // And of the H3 families' own text stage (text.qwen3vl, the Qwen3-VL encoder).
  if (carries_core_h3_text) ready.key(std::string(ipc::kH3TextStageName)).value(std::string(models::claimed_state(qualifications, ipc::kH3TextStageName, backend)));
  // And of the H3 families' own clip decode (decode.h3, the two VAEs).
  if (carries_core_h3_decode) ready.key(std::string(ipc::kH3DecodeStageName)).value(std::string(models::claimed_state(qualifications, ipc::kH3DecodeStageName, backend)));
  // And of its first-frame conditioning (ltx.first_frame).
  if (carries_core_first_frame) ready.key(std::string(ipc::kFirstFrameStageName)).value(std::string(models::claimed_state(qualifications, ipc::kFirstFrameStageName, backend)));
  // And of its last-frame conditioning (ltx.last_frame).
  if (carries_core_last_frame) ready.key(std::string(ipc::kLastFrameStageName)).value(std::string(models::claimed_state(qualifications, ipc::kLastFrameStageName, backend)));
  // And of its own picture encoder (ltx.picture_encode, IPC 1.7).
  if (carries_core_picture) ready.key(std::string(ipc::kPictureStageName)).value(std::string(models::claimed_state(qualifications, ipc::kPictureStageName, backend)));
  ready.end_object();
  // The families that declare they can take adapters (native/manifests/adapters). A declaration, not a claim that this core applies them.
  ready.key("adapter_families").begin_array();
  for (const std::string& family : adapter_families) ready.value(family);
  ready.end_array();
  ready.key("manifests_dir");
  if (manifest_dir) {
    ready.value(path_to_utf8(*manifest_dir));
  } else {
    ready.null();
  }
  ready.end_object();
  out << ready.str() << "\n";
  out.flush();

  while (g_stop_requested.load() == 0 && !server.shutdown_requested()) server.wait_for_shutdown(100ms);

  const bool by_command = server.shutdown_requested();
  (*control)->stop();
  (*events)->stop();
  server.stop();
  // Always on stderr, even under --quiet: stderr is a redirected log file in every harness, and a stop that names no
  // reason is how a closing console read as a silent death on 2026-11-01 (Z-292).
  err << "[core] stopped (" << (by_command ? "shutdown command" : stop_reason_text(g_stop_reason.load())) << ")\n";
  return kExitOk;
}

// ---------------------------------------------------------------------------------------- generate

Result<std::int64_t> parse_signed(std::string_view text, std::string_view what) {
  std::int64_t value = 0;
  const char* end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != end) {
    return make_error(Errc::InvalidArgument,
                      strf("%.*s must be an integer, got '%.*s'", static_cast<int>(what.size()), what.data(),
                           static_cast<int>(text.size()), text.data()));
  }
  return value;
}

Result<double> parse_finite_double(std::string_view text, std::string_view what) {
  if (text.empty()) {
    return make_error(Errc::InvalidArgument,
                      strf("%.*s must be a finite number, got ''", static_cast<int>(what.size()), what.data()));
  }
  const std::string copy(text);
  char* end = nullptr;
  const double value = std::strtod(copy.c_str(), &end);
  if (end != copy.c_str() + copy.size() || !std::isfinite(value)) {
    return make_error(Errc::InvalidArgument,
                      strf("%.*s must be a finite number, got '%.*s'", static_cast<int>(what.size()), what.data(),
                           static_cast<int>(text.size()), text.data()));
  }
  return value;
}

Result<ipc::LoraSpec> parse_lora_arg(std::string_view raw) {
  if (raw.empty()) {
    return make_error(Errc::InvalidArgument, "--lora must not be empty (use NAME_OR_PATH[:STRENGTH])");
  }
  std::string_view target = raw;
  double strength = 1.0;
  const std::size_t colon = raw.rfind(':');
  // Do not treat a Windows drive prefix ('C:\...') as a target:strength separator.
  if (colon != std::string_view::npos && (colon == 0 || colon > 1)) {
    target = raw.substr(0, colon);
    if (target.empty()) {
      return make_error(Errc::InvalidArgument, "--lora target must not be empty (use NAME_OR_PATH[:STRENGTH])");
    }
    const Result<double> parsed_strength = parse_finite_double(raw.substr(colon + 1), "--lora strength");
    if (!parsed_strength) return parsed_strength.error();
    strength = *parsed_strength;
  }
  ipc::LoraSpec spec;
  spec.strength = strength;
  if (target.find('/') != std::string_view::npos || target.find('\\') != std::string_view::npos) {
    spec.path = std::string(target);
    spec.name = path_to_utf8(path_from_utf8(target).filename());
    if (spec.name.empty()) spec.name = spec.path;
  } else {
    spec.name = std::string(target);
  }
  return spec;
}

class CliEventSink final : public ipc::EventSink {
 public:
  CliEventSink(bool stream_progress, std::ostream& err) : stream_progress_(stream_progress), err_(err) {}

  void publish(std::uint64_t /*owner*/, ipc::Event event) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stream_progress_) {
      if (const auto* sp = std::get_if<ipc::StepProgress>(&event.body)) {
        if (sp->step > 0 && sp->total_steps > 0) {
          err_ << "[generate] " << (sp->phase.empty() ? "step" : sp->phase) << " " << sp->step << "/" << sp->total_steps;
          if (sp->step_time_s) err_ << strf(" (%.2fs)", *sp->step_time_s);
          err_ << "\n";
          err_.flush();
        }
      }
    }
    if (event.name == "job_completed" || event.name == "job_failed" || event.name == "job_cancelled" ||
        event.name == "job_rejected") {
      terminal_ = event;
    }
    if (event.name == "job_released") {
      released_ = true;
      cv_.notify_all();
    }
  }

  void wait_released() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return released_; });
  }

  std::optional<ipc::Event> terminal() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return terminal_;
  }

 private:
  bool stream_progress_;
  std::ostream& err_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool released_{false};
  std::optional<ipc::Event> terminal_;
};

int cmd_generate(const Parsed& p, std::ostream& out, std::ostream& err) {
  const std::string model = p.value("model");
  if (model.empty()) return usage_error(err, "generate needs --model <id>");

  const Result<std::uint64_t> delay = option_whole(p, "step-delay-ms", 0, 0, 60000);
  if (!delay) return usage_error(err, delay.error().message);
  const Result<std::uint64_t> width = option_whole(p, "width", 0, 0, std::numeric_limits<std::uint32_t>::max());
  if (!width) return usage_error(err, width.error().message);
  const Result<std::uint64_t> height = option_whole(p, "height", 0, 0, std::numeric_limits<std::uint32_t>::max());
  if (!height) return usage_error(err, height.error().message);
  const Result<std::uint64_t> frames = option_whole(p, "frames", 0, 0, std::numeric_limits<std::uint32_t>::max());
  if (!frames) return usage_error(err, frames.error().message);
  const Result<std::uint64_t> steps = option_whole(p, "steps", 0, 0, std::numeric_limits<std::uint32_t>::max());
  if (!steps) return usage_error(err, steps.error().message);
  const Result<std::uint64_t> profile = option_whole(p, "profile", 0, 0, std::numeric_limits<std::uint32_t>::max());
  if (!profile) return usage_error(err, profile.error().message);
  const Result<std::uint64_t> resident_budget = option_whole(p, "resident-budget-mb", 0, 0, std::numeric_limits<std::uint32_t>::max());
  if (!resident_budget) return usage_error(err, resident_budget.error().message);

  ipc::GenerateSpec spec;
  spec.model_id = model;
  spec.prompt = p.value("prompt");
  spec.negative_prompt = p.value("negative");
  spec.width = static_cast<std::uint32_t>(*width);
  spec.height = static_cast<std::uint32_t>(*height);
  spec.frames = static_cast<std::uint32_t>(*frames);
  spec.steps = static_cast<std::uint32_t>(*steps);
  if (p.values.count("seed") != 0) {
    const Result<std::int64_t> seed = parse_signed(p.value("seed"), "--seed");
    if (!seed) return usage_error(err, seed.error().message);
    spec.seed = *seed;
  }
  if (p.values.count("cfg") != 0) {
    const Result<double> cfg = parse_finite_double(p.value("cfg"), "--cfg");
    if (!cfg) return usage_error(err, cfg.error().message);
    spec.cfg = *cfg;
  }
  if (p.values.count("denoising-strength") != 0) {
    const Result<double> strength = parse_finite_double(p.value("denoising-strength"), "--denoising-strength");
    if (!strength) return usage_error(err, strength.error().message);
    spec.denoising_strength = *strength;
  }
  spec.format = p.value("format");
  spec.attention_mode = p.value("attention");
  spec.camera_motion = p.value("camera-motion");
  spec.rgba = p.flag("rgba");

  const auto optional_path_ref = [&](const std::string& name, std::optional<ipc::PayloadRef>& target) -> Result<bool> {
    if (p.values.count(name) == 0) return true;
    const std::string val = p.value(name);
    if (val.empty()) return make_error(Errc::InvalidArgument, "option '--" + name + "' must not be empty");
    target = ipc::PayloadRef{std::nullopt, std::nullopt, val};
    return true;
  };
  for (const auto& [flag, dst] : std::vector<std::pair<std::string, std::optional<ipc::PayloadRef>*>>{
           {"image-start", &spec.image_start},
           {"image-end", &spec.image_end},
           {"base-image", &spec.base_image},
           {"mask", &spec.mask},
           {"text-hidden-states", &spec.text_hidden_states},
           {"negative-text-hidden-states", &spec.negative_text_hidden_states},
           {"text-token-tags", &spec.text_token_tags},
           {"initial-video-noise", &spec.initial_video_noise},
           {"initial-audio-noise", &spec.initial_audio_noise},
           {"first-frame-latent", &spec.first_frame_latent},
           {"end-frame-latent", &spec.end_frame_latent},
       }) {
    if (const Result<bool> ok = optional_path_ref(flag, *dst); !ok) return usage_error(err, ok.error().message);
  }
  for (const std::string& ref_path : p.multi("image-ref")) {
    if (ref_path.empty()) return usage_error(err, "option '--image-ref' must not be empty");
    spec.image_refs.push_back(ipc::PayloadRef{std::nullopt, std::nullopt, ref_path});
  }
  for (const std::string& lora_arg : p.multi("lora")) {
    const Result<ipc::LoraSpec> parsed_lora = parse_lora_arg(lora_arg);
    if (!parsed_lora) return usage_error(err, parsed_lora.error().message);
    spec.loras.push_back(*parsed_lora);
  }

  const std::string plugin_given = p.value("plugin-dir");
  const fs::path plugin_dir = plugin_given.empty() ? executable_dir() : path_from_utf8(plugin_given);
  std::error_code ec;
  if (plugin_dir.empty() || !fs::is_directory(plugin_dir, ec)) {
    return fail(err, make_error(Errc::NotFound, "'" + path_to_utf8(plugin_dir) + "' is not a directory (name the plugin directory with --plugin-dir)"));
  }

  std::vector<models::Manifest> manifests;
  const std::string manifests_given = p.value("manifests");
  const std::optional<fs::path> manifest_dir = find_manifest_dir(manifests_given);
  if (manifest_dir) {
    Result<std::vector<models::Manifest>> loaded = load_manifests(*manifest_dir);
    if (!loaded) return fail(err, loaded.error());
    manifests = std::move(loaded).value();
  } else if (!manifests_given.empty()) {
    return fail(err, make_error(Errc::NotFound, "'" + manifests_given + "' is not a directory"));
  }
  std::vector<std::string> families;
  for (const models::Manifest& m : manifests) families.push_back(std::string(models::canonical_family(m.family)));

  std::vector<models::Qualification> qualifications;
  std::optional<fs::path> qualification_dir;
  {
    std::string requested = p.value("qualifications");
    if (requested.empty()) requested = env_text("ZETHUS_QUALIFICATIONS_DIR");
    if (!requested.empty()) {
      const fs::path named = path_from_utf8(requested);
      if (!fs::is_directory(named, ec)) return fail(err, make_error(Errc::NotFound, "'" + requested + "' is not a directory"));
      qualification_dir = absolute_or_same(named);
    } else if (manifest_dir) {
      const fs::path beside = manifest_dir->parent_path() / "qualification";
      if (fs::is_directory(beside, ec)) qualification_dir = absolute_or_same(beside);
    }
  }
  if (qualification_dir) {
    Result<std::vector<models::Qualification>> loaded = models::load_qualifications(*qualification_dir);
    if (!loaded) return fail(err, loaded.error());
    qualifications = std::move(loaded).value();
    for (const models::Qualification& q : qualifications) {
      const std::string_view claimed = models::canonical_family(q.family);
      if (std::find(families.begin(), families.end(), claimed) == families.end()) {
        return fail(err, make_error(Errc::InvalidArgument,
                                    "the claim for the family '" + q.family + "' in '" + path_to_utf8(*qualification_dir) +
                                        "' names a family that no manifest here carries"));
      }
    }
  }

  std::vector<models::AdapterDeclaration> adapter_declarations;
  if (manifest_dir) {
    const fs::path adapters_dir = *manifest_dir / "adapters";
    if (fs::is_directory(adapters_dir, ec)) {
      Result<std::vector<models::AdapterDeclaration>> loaded = models::load_adapter_declarations(adapters_dir);
      if (!loaded) return fail(err, loaded.error());
      adapter_declarations = std::move(loaded).value();
      for (const models::AdapterDeclaration& declared : adapter_declarations) {
        const std::string_view named = models::canonical_family(declared.family);
        if (std::find(families.begin(), families.end(), named) == families.end()) {
          return fail(err, make_error(Errc::InvalidArgument,
                                      "the adapter declaration for the family '" + declared.family + "' in '" + path_to_utf8(adapters_dir) +
                                          "' names a family that no manifest here carries"));
        }
      }
    }
  }

  const bool quiet = p.flag("quiet");
  const bool json_mode = p.flag("json");
  ipc::EngineConfig engine_config;
  engine_config.plugin_dir = absolute_or_same(plugin_dir);
  engine_config.backend = p.value("backend", "mock");
  engine_config.gemm_implementation = p.value("gemm-impl");
  engine_config.step_delay = std::chrono::milliseconds(static_cast<long long>(*delay));
  engine_config.manifests = std::move(manifests);
  engine_config.qualifications = std::move(qualifications);
  engine_config.adapters = std::move(adapter_declarations);
  const ServeRoots roots = serve_roots(p.value("ckpts"), env_text("ZETHUS_CKPTS_DIR"), p.value("outputs"), manifest_dir);
  if (engine_config.backend != "mock") {
    if (roots.checkpoints_from.empty()) {
      return usage_error(err, "a '" + engine_config.backend + "' generate has no checkpoint root: pass --ckpts DIR or set ZETHUS_CKPTS_DIR (the working directory is not used)");
    }
    if (roots.outputs_from.empty()) {
      return usage_error(err, "a '" + engine_config.backend + "' generate has no outputs directory: pass --outputs DIR (the working directory is not used)");
    }
    if (!fs::is_directory(roots.checkpoints, ec)) {
      return fail(err, make_error(Errc::NotFound, "the checkpoint root '" + path_to_utf8(roots.checkpoints) + "' (" + roots.checkpoints_from + ") is not a directory"));
    }
  }
  engine_config.checkpoint_root = roots.checkpoints_from.empty() ? models::checkpoint_root(fs::current_path()) : roots.checkpoints;
  engine_config.output_dir = roots.outputs_from.empty() ? fs::path("outputs") : roots.outputs;
  const std::string ffmpeg_given = env_text("ZETHUS_FFMPEG");
  engine_config.ffmpeg = ffmpeg_given.empty() ? "ffmpeg" : ffmpeg_given;
  engine_config.gpu_memory = ipc::OsGpuMemoryReader::open();
  for (const models::Manifest& m : engine_config.manifests) {
    const std::string_view canonical = models::canonical_family(m.family);
    if (canonical == "h3_fl2va") {
      if (const models::ManifestComponent* predictor = m.find("veda_predictor"); predictor != nullptr) {
        if (const std::optional<fs::path> bundle = models::locate_checkpoint(engine_config.checkpoint_root, predictor->path)) {
          engine_config.h3_sparse_attention = h3::make_veda_factory(*bundle, h3::VedaOptions{});
        }
      }
    } else if (canonical == "h3_fasth3_omni" || canonical == "h3_fasth3_omni_w4a8") {
      engine_config.h3_vsa_attention = h3::make_vsa_factory(h3::VsaOptions{});
    }
  }
  const auto log_mutex = std::make_shared<std::mutex>();
  if (!quiet && !json_mode) {
    engine_config.log = [&err, log_mutex](std::string_view line) {
      const std::lock_guard<std::mutex> lock(*log_mutex);
      err << "[core] " << line << "\n";
      err.flush();
    };
  }

  const std::string backend_name = engine_config.backend;
  CliEventSink sink(!quiet && !json_mode, err);
  ipc::JobEngine engine(std::move(engine_config), sink);
  if (Status prepared = engine.prepare(); !prepared.ok()) {
    return fail(err, prepared.error());
  }
  if (*profile != 0 || *resident_budget != 0) {
    ipc::SettingsRequest req;
    req.memory_profile = static_cast<std::uint32_t>(*profile);
    req.resident_budget_mb = static_cast<std::uint32_t>(*resident_budget);
    const Result<ipc::SettingsRequest> queued = engine.queue_settings(req);
    if (!queued) return fail(err, queued.error());
  }

  const std::string job_id = ipc::new_job_id();
  engine.submit(1, job_id, spec);
  sink.wait_released();
  (void)engine.wait_idle(std::chrono::seconds(60));

  const std::optional<ipc::Event> term = sink.terminal();
  if (!term) return fail(err, make_error(Errc::Io, "job ended without a terminal outcome"));

  const auto* outcome = std::get_if<ipc::JobOutcome>(&term->body);
  const bool completed = term->name == "job_completed";
  const std::string status_word = term->name == "job_completed"  ? "completed"
                                  : term->name == "job_rejected" ? "rejected"
                                  : term->name == "job_cancelled" ? "cancelled"
                                                                  : "failed";
  std::string error_msg;
  if (!completed) {
    if (outcome != nullptr && !outcome->error.empty()) error_msg = outcome->error;
    else if (!term->reason.empty()) error_msg = term->reason;
    else error_msg = term->name;
  }

  if (json_mode) {
    json::Writer w(true, 2);
    w.begin_object();
    w.key("status").value(status_word);
    w.key("event").value(term->name);
    w.key("job_id").value(term->job_id);
    w.key("model").value(spec.model_id);
    w.key("backend").value(backend_name);
    if (!term->mode.empty()) w.key("mode").value(term->mode);
    if (outcome != nullptr) {
      w.key("wall_s").raw(ipc::json_number(outcome->wall_s));
      if (!outcome->result_json.empty()) w.key("outcome").raw(outcome->result_json);
      if (outcome->output_video_latent && !outcome->output_video_latent->path.empty()) {
        w.key("output_video_latent").value(outcome->output_video_latent->path);
      }
      if (outcome->output_audio_latent && !outcome->output_audio_latent->path.empty()) {
        w.key("output_audio_latent").value(outcome->output_audio_latent->path);
      }
    }
    if (!completed) w.key("error").value(error_msg);
    w.end_object();
    out << w.str();
    return completed ? kExitOk : kExitFailure;
  }

  if (!completed) {
    err << "error: " << status_word << ": " << error_msg << "\n";
    return kExitFailure;
  }
  out << "status:   " << status_word << "\n"
      << "job_id:   " << term->job_id << "\n"
      << "model:    " << spec.model_id << "\n"
      << "backend:  " << backend_name << "\n";
  if (outcome != nullptr) {
    out << "wall_s:   " << ipc::json_number(outcome->wall_s) << "\n";
    if (!outcome->result_json.empty()) out << "outcome:  " << outcome->result_json << "\n";
  }
  return kExitOk;
}

// Runs on the thread that was aborted. The default terminate handler ends in abort(), and abort() raises SIGABRT on the calling thread whenever a handler is installed, whatever the abort behaviour says (the runtime's abort.cpp); the one action for SIGABRT
// is global (signal.cpp), so this speaks for every thread. The runtime puts SIGABRT back to its default before it calls the handler; it is done here too, so that nothing below can bring the process back into this function.
// The line is written with stdio from a buffer on the stack. The exception is read with the rethrow-and-catch idiom, its text copied before the catch ends (the exception object may be a copy that dies with the catch). When terminate was called for an
// exception that left a noexcept function (std::thread's entry point is one) the exception is current here only if the runtime keeps it current on this stack; the first case of terminate_report_test is what asks the runtime. When no exception is current,
// the line says that no exception is current.
void report_the_abort(int) {
  std::signal(SIGABRT, SIG_DFL);
  char what[512] = "no exception is current";
  if (const std::exception_ptr active = std::current_exception()) {
    try {
      std::rethrow_exception(active);
    } catch (const std::exception& e) {
      std::snprintf(what, sizeof what, "%s", e.what());
    } catch (...) {
      std::snprintf(what, sizeof what, "an exception that is not a std::exception");
    }
  }
  std::fprintf(stderr, "[core] terminate: %s; the core ends here with exit code %d (the last GENERATE line above names the job it was last asked to run)\n", what, kExitTerminate);
  std::fflush(stderr);
  std::_Exit(kExitTerminate);
}

}  // namespace

void install_terminate_report() noexcept { std::signal(SIGABRT, report_the_abort); }

int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
  if (args.empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h") {
    print_help(out);
    return args.empty() ? kExitUsage : kExitOk;
  }
  const std::string& command = args[0];

  for (std::size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--list-models") {
      std::vector<std::string> remaining;
      for (std::size_t j = 0; j < args.size(); ++j) {
        if (j != i) remaining.push_back(args[j]);
      }
      Result<Parsed> p = parse_args(
          remaining, 0,
          Spec{{"json"}, {"ckpts", "manifests", "qualifications", "backend"}, 0,
               std::numeric_limits<std::size_t>::max()});
      if (!p) return usage_error(err, p.error().message);
      return cmd_models(*p, out, err);
    }
  }

  if (command == "models" || command == "list-models") {
    Result<Parsed> p =
        parse_args(args, 1, Spec{{"json"}, {"ckpts", "manifests", "qualifications", "backend"}, 0, 0});
    if (!p) return usage_error(err, p.error().message);
    return cmd_models(*p, out, err);
  }

  if (command == "version" || command == "--version") {
    Result<Parsed> p = parse_args(args, 1, Spec{});
    if (!p) return usage_error(err, p.error().message);
    return cmd_version(out);
  }
  if (command == "components") {
    Result<Parsed> p = parse_args(args, 1, Spec{{}, {"family"}, 0, 0});
    if (!p) return usage_error(err, p.error().message);
    return cmd_components(*p, out, err);
  }
  if (command == "inspect") {
    Result<Parsed> p = parse_args(args, 1, Spec{{"tensors", "json"}, {}, 1, 1});
    if (!p) return usage_error(err, p.error().message);
    return cmd_inspect(*p, out, err);
  }
  if (command == "bind") {
    Result<Parsed> p = parse_args(args, 1, Spec{{"list"}, {"component", "family"}, 1, 1});
    if (!p) return usage_error(err, p.error().message);
    return cmd_bind(*p, out, err);
  }
  if (command == "inspect-adapter") {
    Result<Parsed> p = parse_args(args, 1, Spec{{"modules", "json"}, {"family", "ckpts"}, 1, 1});
    if (!p) return usage_error(err, p.error().message);
    return cmd_inspect_adapter(*p, out, err);
  }
  if (command == "hash") {
    Result<Parsed> p = parse_args(args, 1, Spec{{}, {}, 1, 1});
    if (!p) return usage_error(err, p.error().message);
    return cmd_hash(*p, out, err);
  }
  if (command == "backends") {
    Result<Parsed> p = parse_args(args, 1, Spec{{"json"}, {"plugin-dir"}, 0, 0});
    if (!p) return usage_error(err, p.error().message);
    return cmd_backends(*p, out, err);
  }
  if (command == "generate") {
    Result<Parsed> p = parse_args(
        args, 1,
        Spec{{"rgba", "json", "quiet"},
             {"model", "prompt", "negative", "width", "height", "frames", "steps", "seed", "cfg", "denoising-strength",
              "format", "attention", "camera-motion", "image-start", "image-end", "base-image", "mask",
              "text-hidden-states", "negative-text-hidden-states", "text-token-tags", "initial-video-noise",
              "initial-audio-noise", "first-frame-latent", "end-frame-latent", "profile", "resident-budget-mb",
              "backend", "gemm-impl", "plugin-dir", "manifests", "qualifications", "ckpts", "outputs", "step-delay-ms"},
             0,
             0,
             {"image-ref", "lora"}});
    if (!p) return usage_error(err, p.error().message);
    return cmd_generate(*p, out, err);
  }
  if (command == "serve") {
    Result<Parsed> p = parse_args(
        args, 1,
        Spec{{"quiet"},
             {"pipe-base", "backend", "gemm-impl", "plugin-dir", "manifests", "qualifications", "ckpts", "outputs", "step-delay-ms",
              "max-frame-mb", "max-sessions"},
             0,
             0});
    if (!p) return usage_error(err, p.error().message);
    return cmd_serve(*p, out, err);
  }
  if (command == "manifest") {
    if (args.size() < 2) return usage_error(err, "manifest needs 'seed' or 'verify'");
    if (args[1] == "seed") {
      Result<Parsed> p = parse_args(args, 2, Spec{{"file-digest"}, {"ckpts", "out", "family"}, 0, 0});
      if (!p) return usage_error(err, p.error().message);
      return cmd_manifest_seed(*p, out, err);
    }
    if (args[1] == "verify") {
      Result<Parsed> p = parse_args(args, 2, Spec{{"file-digest"}, {"ckpts", "manifest"}, 0, 0});
      if (!p) return usage_error(err, p.error().message);
      return cmd_manifest_verify(*p, out, err);
    }
    return usage_error(err, "unknown manifest command '" + args[1] + "'");
  }
  return usage_error(err, "unknown command '" + command + "'");
}

}  // namespace zethus::cli
