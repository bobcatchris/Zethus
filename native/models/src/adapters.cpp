#include "zethus/models/adapters.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <system_error>

#include "zethus/formats/json.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

namespace fs = std::filesystem;

namespace {

// A stack deeper than this is a typo in a declaration, not a statement about a family.
constexpr std::uint64_t kMaxDeclaredStack = 64;

Error bad(const std::string& where, const std::string& what) {
  return make_error(Errc::Corrupt, "adapters: " + where + ": " + what);
}

std::string ranks_text(const std::vector<std::uint32_t>& ranks) {
  std::string out;
  for (const std::uint32_t rank : ranks) {
    if (!out.empty()) out += ", ";
    out += std::to_string(rank);
  }
  return out;
}

// "the family 'x'", or the conformance workload when no family is named.
std::string subject(const AdapterDeclaration& declared) {
  return declared.family.empty() ? std::string("this workload") : "the family '" + declared.family + "'";
}

}  // namespace

AdapterDeclaration conformance_adapter_declaration() {
  AdapterDeclaration declared;
  declared.family = "conformance";
  declared.lora_compatible = true;
  declared.supported_ranks.assign(kDefaultAdapterRanks.begin(), kDefaultAdapterRanks.end());
  declared.note = "the declaration the conformance workload judges adapter descriptors by; it applies none";
  return declared;
}

std::string check_adapter_stack(const AdapterDeclaration& declared, std::size_t count) {
  if (count == 0) return {};
  if (!declared.lora_compatible) return subject(declared) + " does not take adapters";
  if (count > declared.max_stack) {
    return strf("%zu adapters are stacked, and %s takes at most %u", count, subject(declared).c_str(), declared.max_stack);
  }
  return {};
}

std::string check_adapter(const AdapterDeclaration& declared, double strength, std::uint32_t rank, double alpha) {
  if (!declared.lora_compatible) return subject(declared) + " does not take adapters";
  if (!std::isfinite(strength)) return "strength is not a finite number";
  if (strength < declared.strength_min || strength > declared.strength_max) {
    return strf("strength %g is outside %g to %g", strength, declared.strength_min, declared.strength_max);
  }
  if (rank > kAdapterRankMax) return strf("rank %u is above the %u an adapter descriptor may carry", rank, kAdapterRankMax);
  // A family that lists no ranks takes any rank up to the limit; one that lists some takes those.
  if (rank != 0 && !declared.supported_ranks.empty() &&
      std::find(declared.supported_ranks.begin(), declared.supported_ranks.end(), rank) == declared.supported_ranks.end()) {
    return strf("rank %u is not one that %s declares (%s)", rank, subject(declared).c_str(), ranks_text(declared.supported_ranks).c_str());
  }
  if (!std::isfinite(alpha) || alpha < 0.0 || alpha > kAdapterAlphaMax) {
    return strf("alpha must be a finite number from 0 (not declared) to %g", kAdapterAlphaMax);
  }
  return {};
}

Result<AdapterDeclaration> parse_adapter_declaration(std::string_view json_text) {
  Result<json::Value> parsed = json::parse(json_text);
  if (!parsed) return std::move(parsed).take_error();
  const json::Value& root = parsed.value();
  if (!root.is_object()) return bad("document", "is not an object");

  static constexpr std::array<std::string_view, 7> kFields = {"schema",          "family",       "lora_compatible", "supported_ranks",
                                                              "strength_range", "max_stack",    "note"};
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

  {
    Result<std::string> schema = text("schema", true);
    if (!schema) return std::move(schema).take_error();
    if (schema.value() != kAdapterSchema) {
      return bad("document", "schema is '" + schema.value() + "' but this reader understands '" + std::string(kAdapterSchema) + "'");
    }
  }

  AdapterDeclaration declared;
  {
    Result<std::string> family = text("family", true);
    if (!family) return std::move(family).take_error();
    declared.family = std::move(family).value();
  }
  {
    Result<std::string> note = text("note", false);
    if (!note) return std::move(note).take_error();
    declared.note = std::move(note).value();
  }
  {
    const json::Value* compatible = root.find("lora_compatible");
    if (compatible == nullptr) return bad("document", "missing field 'lora_compatible'");
    if (!compatible->is_bool()) return bad("document", "field 'lora_compatible' is not a boolean");
    declared.lora_compatible = compatible->as_bool();
  }

  if (const json::Value* list = root.find("supported_ranks")) {
    if (!list->is_array()) return bad("document", "field 'supported_ranks' is not an array");
    if (list->as_array().empty()) {
      return bad("document", strf("field 'supported_ranks' is empty; list the ranks the family takes, or leave the field out to take any rank "
                                  "from 1 to %u",
                                  kAdapterRankMax));
    }
    for (std::size_t i = 0; i < list->as_array().size(); ++i) {
      const json::Value& item = list->as_array()[i];
      const std::string where = "supported_ranks[" + std::to_string(i) + "]";
      if (!item.is_number() || !item.as_number().fits_u64 || item.as_number().u64 == 0 || item.as_number().u64 > kAdapterRankMax) {
        return bad(where, strf("is not a whole number from 1 to %u", kAdapterRankMax));
      }
      const std::uint32_t rank = static_cast<std::uint32_t>(item.as_number().u64);
      if (!declared.supported_ranks.empty() && rank <= declared.supported_ranks.back()) {
        return bad(where, strf("%u does not ascend (the list is strictly ascending, so a rank appears once)", rank));
      }
      declared.supported_ranks.push_back(rank);
    }
  }

  if (const json::Value* range = root.find("strength_range")) {
    if (!range->is_array() || range->as_array().size() != 2) {
      return bad("document", "field 'strength_range' is not an array of two numbers, [lowest, highest]");
    }
    double ends[2] = {0.0, 0.0};
    for (std::size_t i = 0; i < 2; ++i) {
      const json::Value& item = range->as_array()[i];
      if (!item.is_number() || !std::isfinite(item.as_number().f64)) {
        return bad("document", "field 'strength_range' holds a value that is not a finite number");
      }
      ends[i] = item.as_number().f64;
    }
    if (!(ends[0] < ends[1])) return bad("document", "field 'strength_range' must run from a lower number to a higher one");
    declared.strength_min = ends[0];
    declared.strength_max = ends[1];
  }

  if (const json::Value* stack = root.find("max_stack")) {
    if (!stack->is_number() || !stack->as_number().fits_u64 || stack->as_number().u64 > kMaxDeclaredStack) {
      return bad("document", strf("field 'max_stack' is not a whole number from 0 to %llu", static_cast<unsigned long long>(kMaxDeclaredStack)));
    }
    declared.max_stack = static_cast<std::uint32_t>(stack->as_number().u64);
  }

  if (declared.family.empty()) return bad("document", "'family' is empty");
  if (!declared.lora_compatible && !declared.supported_ranks.empty()) {
    return bad("document", "a family that is not lora_compatible lists 'supported_ranks'; it can take no rank");
  }
  if (declared.lora_compatible && declared.max_stack == 0) {
    return bad("document", "a family that is lora_compatible takes at least one adapter at a time ('max_stack' is 0)");
  }
  return declared;
}

Result<AdapterDeclaration> load_adapter_declaration(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::error_code ec;
    return make_error(fs::exists(path, ec) ? Errc::Io : Errc::NotFound, "cannot open adapter declaration '" + path_to_utf8(path) + "'");
  }
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<AdapterDeclaration> declared = parse_adapter_declaration(text);
  if (!declared) {
    Error e = std::move(declared).take_error();
    e.message += " (in " + path_to_utf8(path) + ")";
    return e;
  }
  return declared;
}

Result<std::vector<AdapterDeclaration>> load_adapter_declarations(const fs::path& directory) {
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code kind_ec;
    if (it->is_regular_file(kind_ec) && ends_with(path_to_utf8(it->path().filename()), ".json")) files.push_back(it->path());
  }
  if (ec) return make_error(Errc::Io, "cannot list '" + path_to_utf8(directory) + "': " + ec.message());
  std::sort(files.begin(), files.end());

  std::vector<AdapterDeclaration> entries;
  std::vector<fs::path> from;  // the file each entry came from, for the message that names a collision
  for (const fs::path& file : files) {
    Result<AdapterDeclaration> loaded = load_adapter_declaration(file);
    if (!loaded) return std::move(loaded).take_error();
    for (std::size_t i = 0; i < entries.size(); ++i) {
      if (canonical_family(entries[i].family) == canonical_family(loaded->family)) {
        return make_error(Errc::InvalidArgument, "adapters: '" + path_to_utf8(from[i].filename()) + "' and '" +
                                                     path_to_utf8(file.filename()) + "' both declare the family '" +
                                                     std::string(canonical_family(loaded->family)) + "'");
      }
    }
    from.push_back(file);
    entries.push_back(std::move(loaded).value());
  }
  return entries;
}

const AdapterDeclaration* find_adapter_declaration(const std::vector<AdapterDeclaration>& entries, std::string_view family) noexcept {
  const std::string_view wanted = canonical_family(family);
  for (const AdapterDeclaration& declared : entries) {
    if (canonical_family(declared.family) == wanted) return &declared;
  }
  return nullptr;
}

}  // namespace zethus::models
