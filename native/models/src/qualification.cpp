#include "zethus/models/qualification.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <system_error>

#include "zethus/formats/json.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"

namespace zethus::models {

namespace fs = std::filesystem;

namespace {

Error bad(const std::string& where, const std::string& what) {
  return make_error(Errc::Corrupt, "qualification: " + where + ": " + what);
}

std::string ladder_text() {
  std::string out;
  for (const std::string_view state : kQualificationStates) {
    if (!out.empty()) out += ", ";
    out += state;
  }
  return out;
}

bool has_suffix(std::string_view text, std::string_view suffix) noexcept {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

}  // namespace

int qualification_rank(std::string_view state) noexcept {
  for (std::size_t i = 0; i < kQualificationStates.size(); ++i) {
    if (kQualificationStates[i] == state) return static_cast<int>(i);
  }
  return -1;
}

bool is_receipt_path(std::string_view path) noexcept {
  constexpr std::string_view kPrefix = "outputs/receipts/";
  constexpr std::string_view kSuffix = ".json";
  // A name of at least one character must sit between the directory and the extension.
  if (path.size() <= kPrefix.size() + kSuffix.size()) return false;
  if (path.substr(0, kPrefix.size()) != kPrefix || !has_suffix(path, kSuffix)) return false;
  const std::string_view name = path.substr(kPrefix.size());
  if (name.front() == '.') return false;
  return name.find_first_of("/\\:") == std::string_view::npos;
}

Result<Qualification> parse_qualification(std::string_view json_text) {
  Result<json::Value> parsed = json::parse(json_text);
  if (!parsed) return std::move(parsed).take_error();
  const json::Value& root = parsed.value();
  if (!root.is_object()) return bad("document", "is not an object");

  static constexpr std::array<std::string_view, 7> kFields = {"schema", "family", "state", "backend",
                                                              "cell",   "receipts", "note"};
  for (const json::Member& m : root.as_object()) {
    if (std::find(kFields.begin(), kFields.end(), std::string_view(m.key)) == kFields.end()) {
      return bad("document", "unknown field '" + m.key + "'");
    }
  }

  const auto text = [&root](std::string_view key, bool required) -> Result<std::string> {
    const json::Value* v = root.find(key);
    if (v == nullptr) {
      if (!required) return std::string();
      return bad("document", "missing field '" + std::string(key) + "'");
    }
    if (!v->is_string()) return bad("document", "field '" + std::string(key) + "' is not a string");
    return v->as_string();
  };

  Result<std::string> schema = text("schema", true);
  if (!schema) return std::move(schema).take_error();
  if (schema.value() != kQualificationSchema) {
    return bad("document", "schema is '" + schema.value() + "' but this reader understands '" +
                               std::string(kQualificationSchema) + "'");
  }

  Qualification q;
  {
    Result<std::string> family = text("family", true);
    if (!family) return std::move(family).take_error();
    q.family = std::move(family).value();
  }
  {
    Result<std::string> state = text("state", true);
    if (!state) return std::move(state).take_error();
    q.state = std::move(state).value();
  }
  {
    Result<std::string> backend = text("backend", true);
    if (!backend) return std::move(backend).take_error();
    q.backend = std::move(backend).value();
  }
  {
    Result<std::string> cell = text("cell", false);
    if (!cell) return std::move(cell).take_error();
    q.cell = std::move(cell).value();
  }
  {
    Result<std::string> note = text("note", false);
    if (!note) return std::move(note).take_error();
    q.note = std::move(note).value();
  }

  if (const json::Value* list = root.find("receipts")) {
    if (!list->is_array()) return bad("document", "field 'receipts' is not an array");
    for (std::size_t i = 0; i < list->as_array().size(); ++i) {
      const json::Value& item = list->as_array()[i];
      const std::string where = "receipts[" + std::to_string(i) + "]";
      if (!item.is_string()) return bad(where, "is not a string");
      const std::string& path = item.as_string();
      if (!is_receipt_path(path)) return bad(where, "'" + path + "' is not of the form outputs/receipts/<name>.json");
      if (std::find(q.receipts.begin(), q.receipts.end(), path) != q.receipts.end()) {
        return bad(where, "'" + path + "' is cited twice");
      }
      q.receipts.push_back(path);
    }
  }

  if (q.family.empty()) return bad("document", "'family' is empty");
  if (q.backend.empty()) return bad("document", "'backend' is empty");
  const int rank = qualification_rank(q.state);
  if (rank < 0) return bad("document", "state '" + q.state + "' is not one of " + ladder_text());
  if (rank > 0) {
    if (q.cell.empty()) {
      return bad("document", "a claim of " + q.state + " must name the capability cell it was earned in ('cell')");
    }
    if (q.receipts.empty()) {
      return bad("document", "a claim of " + q.state + " must cite at least one receipt ('receipts')");
    }
  }
  return q;
}

Result<Qualification> load_qualification(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::error_code ec;
    return make_error(fs::exists(path, ec) ? Errc::Io : Errc::NotFound,
                      "cannot open qualification '" + path_to_utf8(path) + "'");
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<Qualification> q = parse_qualification(text);
  if (!q) {
    Error e = std::move(q).take_error();
    e.message += " (in " + path_to_utf8(path) + ")";
    return e;
  }
  return q;
}

Result<std::vector<Qualification>> load_qualifications(const fs::path& directory) {
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code kind_ec;
    if (it->is_regular_file(kind_ec) && has_suffix(path_to_utf8(it->path().filename()), ".json")) {
      files.push_back(it->path());
    }
  }
  if (ec) return make_error(Errc::Io, "cannot list '" + path_to_utf8(directory) + "': " + ec.message());
  std::sort(files.begin(), files.end());

  std::vector<Qualification> entries;
  std::vector<fs::path> from;  // the file each entry came from, for the message that names a collision
  for (const fs::path& file : files) {
    Result<Qualification> loaded = load_qualification(file);
    if (!loaded) return std::move(loaded).take_error();
    for (std::size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].backend == loaded->backend && cell_platform(entries[i].cell) == cell_platform(loaded->cell) &&
          canonical_family(entries[i].family) == canonical_family(loaded->family)) {
        return make_error(Errc::InvalidArgument,
                          "qualification: '" + path_to_utf8(from[i].filename()) + "' and '" +
                              path_to_utf8(file.filename()) + "' both claim the family '" +
                              std::string(canonical_family(loaded->family)) + "' on the backend '" + loaded->backend + "'");
      }
    }
    from.push_back(file);
    entries.push_back(std::move(loaded).value());
  }
  return entries;
}

std::string_view cell_platform(std::string_view cell) noexcept {
  const std::string_view first = cell.substr(0, cell.find('+'));
  return first == "windows" || first == "linux" ? first : std::string_view();
}

std::string_view host_platform() noexcept {
#if defined(_WIN32)
  return "windows";
#elif defined(__linux__)
  return "linux";
#else
  return std::string_view();
#endif
}

std::vector<Qualification> claims_for_platform(std::vector<Qualification> entries, std::string_view platform) {
  if (platform.empty()) return entries;
  entries.erase(std::remove_if(entries.begin(), entries.end(),
                               [platform](const Qualification& q) {
                                 const std::string_view named = cell_platform(q.cell);
                                 return !named.empty() && named != platform;
                               }),
                entries.end());
  return entries;
}

std::string_view claimed_state(const std::vector<Qualification>& entries, std::string_view family,
                               std::string_view backend) noexcept {
  const std::string_view wanted = canonical_family(family);
  for (const Qualification& q : entries) {
    if (q.backend == backend && canonical_family(q.family) == wanted) return q.state;
  }
  return kBaselineQualification;
}

}  // namespace zethus::models
