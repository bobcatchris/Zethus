#include "zethus/core/cli.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>

#include "zethus/build_info.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/models/digest.hpp"
#include "zethus/models/ltx25.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cli {

namespace {

namespace fs = std::filesystem;

struct Parsed {
  std::vector<std::string> positional;
  std::map<std::string, std::string> values;
  std::set<std::string> flags;

  bool flag(const std::string& name) const { return flags.count(name) != 0; }
  std::string value(const std::string& name, const std::string& fallback = {}) const {
    const auto it = values.find(name);
    return it == values.end() ? fallback : it->second;
  }
};

struct Spec {
  std::set<std::string> flags;
  std::set<std::string> valued;
  std::size_t min_positional = 0;
  std::size_t max_positional = 0;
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
         "  components                                     the LTX 2.5 Distilled components and their key rules\n"
         "  inspect <file> [--tensors] [--json]            header summary of a .safetensors file\n"
         "  bind <file> --component <id> [--list]          how the loader binds the file's tensors\n"
         "  hash <file>                                    SHA-256 of a whole file\n"
         "  backends [--plugin-dir DIR] [--json]           the backend plugins beside this program: what each says\n"
         "                                                 it is and which GEMM combinations it lists (static only)\n"
         "  manifest seed [--ckpts DIR] [--out FILE] [--file-digest]\n"
         "                                                 measure the family's files into a manifest\n"
         "  manifest verify [--manifest FILE] [--ckpts DIR] [--file-digest]\n"
         "                                                 compare the files with a manifest\n"
         "\n"
         "The checkpoint root defaults to $ZETHUS_CKPTS_DIR, else ./ckpts.\n"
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

int cmd_components(std::ostream& out) {
  out << "component                   shipped  rule\n";
  for (const models::ltx25::ComponentSpec& c : models::ltx25::components()) {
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
  const std::string id = p.value("component");
  if (id.empty()) return usage_error(err, "bind needs --component <id> (see 'zethus-core components')");
  const models::ltx25::ComponentSpec* spec = models::ltx25::find_component(id);
  if (spec == nullptr) return usage_error(err, "unknown component '" + id + "' (see 'zethus-core components')");

  Result<SafetensorsFile> opened = SafetensorsFile::open(path_from_utf8(p.positional[0]));
  if (!opened) return fail(err, opened.error());
  const SafetensorsIndex& ix = opened->index();
  const models::KeyRule& rule = models::ltx25::rule_for(spec->component);

  Result<models::BindingSet> bound = models::bind_tensors(rule, ix);
  if (!bound) return fail(err, bound.error());

  out << "component:  " << spec->id << "\n"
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
  const fs::path root = ckpts_dir(p);
  err << "measuring the LTX 2.5 Distilled files under " << path_to_utf8(root) << "\n";
  Result<models::Manifest> m = models::seed_ltx25_distilled(root, p.flag("file-digest"), file_progress(err));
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

}  // namespace

int run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
  if (args.empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h") {
    print_help(out);
    return args.empty() ? kExitUsage : kExitOk;
  }
  const std::string& command = args[0];

  if (command == "version" || command == "--version") {
    Result<Parsed> p = parse_args(args, 1, Spec{});
    if (!p) return usage_error(err, p.error().message);
    return cmd_version(out);
  }
  if (command == "components") {
    Result<Parsed> p = parse_args(args, 1, Spec{});
    if (!p) return usage_error(err, p.error().message);
    return cmd_components(out);
  }
  if (command == "inspect") {
    Result<Parsed> p = parse_args(args, 1, Spec{{"tensors", "json"}, {}, 1, 1});
    if (!p) return usage_error(err, p.error().message);
    return cmd_inspect(*p, out, err);
  }
  if (command == "bind") {
    Result<Parsed> p = parse_args(args, 1, Spec{{"list"}, {"component"}, 1, 1});
    if (!p) return usage_error(err, p.error().message);
    return cmd_bind(*p, out, err);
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
  if (command == "manifest") {
    if (args.size() < 2) return usage_error(err, "manifest needs 'seed' or 'verify'");
    if (args[1] == "seed") {
      Result<Parsed> p = parse_args(args, 2, Spec{{"file-digest"}, {"ckpts", "out"}, 0, 0});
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
