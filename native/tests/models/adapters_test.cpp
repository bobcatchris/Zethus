// What a family declares about the adapters it can take (models/adapters.hpp, Z-175): the file format and its refusals, the judgement of
// one adapter and of a stack against a declaration, the directory loader, and the repository's own declarations checked against the
// manifests they name and the limits the gateway enforces.
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "zethus/models/adapters.hpp"
#include "zethus/models/manifest.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

const char* const kGood = R"({
  "schema": "zethus.native.adapters/1",
  "family": "ltx25_distilled",
  "lora_compatible": true,
  "supported_ranks": [8, 16, 32, 64],
  "strength_range": [-1.0, 2.0],
  "max_stack": 3,
  "note": "why"
})";

// kGood with `from` replaced by `to`; the text must contain `from`, so a test cannot silently stop testing.
std::string with(std::string_view from, std::string_view to) {
  std::string text = kGood;
  const std::size_t at = text.find(from);
  ZT_REQUIRE(at != std::string::npos);
  text.replace(at, from.size(), to);
  return text;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  zt::write_file(path, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

// A check that carries its own message: the family a loop was on, the refusal text that was not the one wanted.
#define CHECK_MSG(cond, message) \
  do {                           \
    if (!(cond)) ::zt::record_failure(__FILE__, __LINE__, std::string("CHECK failed: " #cond "  -> ") + (message)); \
  } while (0)
#define REQUIRE_MSG(cond, message) \
  do {                             \
    if (!(cond)) ::zt::fatal(__FILE__, __LINE__, std::string("REQUIRE failed: " #cond "  -> ") + (message)); \
  } while (0)

}  // namespace

// ------------------------------------------------------------------------------------------------ the file

ZT_TEST(adapters, a_declaration_with_every_key_parses) {
  const Result<AdapterDeclaration> d = parse_adapter_declaration(kGood);
  ZT_REQUIRE_OK(d);
  ZT_CHECK_EQ(d->family, std::string("ltx25_distilled"));
  ZT_CHECK(d->lora_compatible);
  ZT_CHECK((d->supported_ranks == std::vector<std::uint32_t>{8, 16, 32, 64}));
  ZT_CHECK(d->strength_min == -1.0 && d->strength_max == 2.0);
  ZT_CHECK_EQ(d->max_stack, 3u);
  ZT_CHECK_EQ(d->note, std::string("why"));
}

ZT_TEST(adapters, a_declaration_that_states_no_limits_takes_the_gateways) {
  const Result<AdapterDeclaration> d = parse_adapter_declaration(
      R"({"schema": "zethus.native.adapters/1", "family": "f", "lora_compatible": true, "supported_ranks": [16]})");
  ZT_REQUIRE_OK(d);
  ZT_CHECK(d->strength_min == kGatewayAdapterStrengthMin && d->strength_max == kGatewayAdapterStrengthMax);
  ZT_CHECK_EQ(d->max_stack, kGatewayMaxAdapters);
  ZT_CHECK(d->note.empty());
  // and a declaration may be stricter than the gateway
  const Result<AdapterDeclaration> narrow = parse_adapter_declaration(
      R"({"schema": "zethus.native.adapters/1", "family": "f", "lora_compatible": true, "supported_ranks": [16],
          "strength_range": [0, 1.5], "max_stack": 1})");
  ZT_REQUIRE_OK(narrow);
  ZT_CHECK(narrow->strength_min == 0.0 && narrow->strength_max == 1.5);
  ZT_CHECK_EQ(narrow->max_stack, 1u);
}

ZT_TEST(adapters, a_family_that_is_not_compatible_lists_no_ranks_and_takes_no_adapter) {
  const Result<AdapterDeclaration> d =
      parse_adapter_declaration(R"({"schema": "zethus.native.adapters/1", "family": "f", "lora_compatible": false})");
  ZT_REQUIRE_OK(d);
  ZT_CHECK(!d->lora_compatible);
  ZT_CHECK(d->supported_ranks.empty());
  ZT_CHECK(contains(check_adapter_stack(*d, 1), "does not take adapters"));
  ZT_CHECK(contains(check_adapter(*d, 1.0, 16, 16.0), "does not take adapters"));
  ZT_CHECK(check_adapter_stack(*d, 0).empty());  // naming none is always fine
}

ZT_TEST(adapters, a_declaration_that_disagrees_with_itself_or_with_the_format_is_refused) {
  const auto refused = [](const std::string& text, std::string_view reason_part) {
    const Result<AdapterDeclaration> d = parse_adapter_declaration(text);
    CHECK_MSG(!d.ok(), "this document was accepted (wanted a refusal naming '" + std::string(reason_part) + "'): " + text);
    if (!d.ok()) CHECK_MSG(contains(d.error().message, reason_part), d.error().message + " (wanted: " + std::string(reason_part) + ")");
  };

  refused("not json", "");
  refused("[1, 2]", "is not an object");
  refused(with(R"("schema": "zethus.native.adapters/1")", R"("schema": "zethus.native.adapters/2")"), "schema is");
  refused(with(R"("schema": "zethus.native.adapters/1",)", ""), "missing field 'schema'");
  refused(with(R"("family": "ltx25_distilled",)", ""), "missing field 'family'");
  refused(with(R"("family": "ltx25_distilled")", R"("family": "")"), "'family' is empty");
  refused(with(R"("family": "ltx25_distilled")", R"("family": 7)"), "not a string");
  refused(with(R"("lora_compatible": true,)", ""), "missing field 'lora_compatible'");
  refused(with("true", R"("yes")"), "not a boolean");
  refused(with(R"("note": "why")", R"("note": "why", "extra": 1)"), "unknown field 'extra'");
  refused(with(R"("note": "why")", R"("note": 3)"), "not a string");

  // ranks: a list names at least one (to take any rank, leave the field out), an incompatible family has none, and each is a positive
  // whole number, ascending
  refused(with("[8, 16, 32, 64]", "[]"), "'supported_ranks' is empty");
  refused(with("true", "false"), "lists 'supported_ranks'");
  refused(with("[8, 16, 32, 64]", "[8, 0, 32]"), "supported_ranks[1]");
  refused(with("[8, 16, 32, 64]", "[8, -16]"), "supported_ranks[1]");
  refused(with("[8, 16, 32, 64]", "[8, 16.5]"), "supported_ranks[1]");
  refused(with("[8, 16, 32, 64]", R"([8, "16"])"), "supported_ranks[1]");
  refused(with("[8, 16, 32, 64]", "[8, 4294967296]"), "supported_ranks[1]");
  refused(with("[8, 16, 32, 64]", "[8, 513]"), "from 1 to 512");  // the descriptor limit the fixture states: no family lists above it
  refused(with("[8, 16, 32, 64]", "[8, 16, 16]"), "supported_ranks[2]");
  refused(with("[8, 16, 32, 64]", "[16, 8]"), "supported_ranks[1]");
  refused(with("[8, 16, 32, 64]", "8"), "not an array");

  // the strength range: two finite numbers, lowest first
  refused(with("[-1.0, 2.0]", "[-1.0]"), "two numbers");
  refused(with("[-1.0, 2.0]", "[-1.0, 2.0, 3.0]"), "two numbers");
  refused(with("[-1.0, 2.0]", "2.0"), "two numbers");
  refused(with("[-1.0, 2.0]", R"([-1.0, "2"])"), "finite number");
  refused(with("[-1.0, 2.0]", "[2.0, -1.0]"), "lower number to a higher");
  refused(with("[-1.0, 2.0]", "[1.0, 1.0]"), "lower number to a higher");
  refused(with("[-1.0, 2.0]", "[-1.0, 1e999]"), "finite number");

  // the stack depth: a whole number, at most 64, and above 0 for a family that takes adapters
  refused(with(R"("max_stack": 3)", R"("max_stack": -1)"), "max_stack");
  refused(with(R"("max_stack": 3)", R"("max_stack": 2.5)"), "max_stack");
  refused(with(R"("max_stack": 3)", R"("max_stack": 65)"), "max_stack");
  refused(with(R"("max_stack": 3)", R"("max_stack": "3")"), "max_stack");
  refused(with(R"("max_stack": 3)", R"("max_stack": 0)"), "at least one adapter");
}

// ------------------------------------------------------------------------------------------ the judgement

ZT_TEST(adapters, one_adapter_is_judged_by_strength_rank_and_alpha) {
  const Result<AdapterDeclaration> parsed = parse_adapter_declaration(kGood);
  ZT_REQUIRE_OK(parsed);
  const AdapterDeclaration& d = *parsed;

  // inside: the ends of the strength range, every declared rank, and "not declared" for rank and alpha
  ZT_CHECK(check_adapter(d, -1.0, 8, 8.0).empty());
  ZT_CHECK(check_adapter(d, 2.0, 64, 64.0).empty());
  ZT_CHECK(check_adapter(d, 0.0, 16, 0.0).empty());
  ZT_CHECK(check_adapter(d, 0.8, 0, 0.0).empty());  // what a 1.2 gateway sends
  ZT_CHECK(check_adapter(d, 1.0, 32, kAdapterAlphaMax).empty());  // alpha runs to the limit, inclusive

  // outside, each named for what it is
  ZT_CHECK(contains(check_adapter(d, 2.0001, 16, 16.0), "strength 2.0001 is outside -1 to 2"));
  ZT_CHECK(contains(check_adapter(d, -1.0001, 16, 16.0), "strength -1.0001 is outside -1 to 2"));
  ZT_CHECK(contains(check_adapter(d, std::nan(""), 16, 16.0), "not a finite number"));
  ZT_CHECK(contains(check_adapter(d, HUGE_VAL, 16, 16.0), "not a finite number"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 7, 16.0), "rank 7 is not one that the family 'ltx25_distilled' declares (8, 16, 32, 64)"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 128, 16.0), "rank 128"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 16, -0.5), "alpha must be a finite number"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 16, std::nan("")), "alpha must be a finite number"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 16, HUGE_VAL), "alpha must be a finite number"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 32, 1024.5), "alpha must be a finite number from 0 (not declared) to 1024"));
  ZT_CHECK(contains(check_adapter(d, 1.0, 32, 2048.0), "to 1024"));
  // the rank limit holds whatever a family lists (a declaration this library would not parse, built by hand)
  AdapterDeclaration wide = d;
  wide.supported_ranks = {8, 512, 600};
  ZT_CHECK(check_adapter(wide, 1.0, 512, 16.0).empty());
  ZT_CHECK(contains(check_adapter(wide, 1.0, 600, 16.0), "rank 600 is above the 512 an adapter descriptor may carry"));
}

ZT_TEST(adapters, a_declaration_may_list_a_rank_up_to_the_descriptor_limit_and_no_higher) {
  const Result<AdapterDeclaration> edge = parse_adapter_declaration(with("[8, 16, 32, 64]", "[8, 512]"));
  ZT_REQUIRE_OK(edge);
  ZT_CHECK((edge->supported_ranks == std::vector<std::uint32_t>{8, 512}));
  // the numbers the adapter fixture's schema block states (Z-176); tools/ops/probe_ipc_adapters.py holds the fixture to the same ones. They
  // are the library's, with headroom: ranks run to 384 in the files, and the largest alpha a file or its metadata states is 420 (Z-179).
  static_assert(kAdapterRankMax == 512 && kAdapterAlphaMax == 1024.0, "the descriptor limits are what the adapter fixture pins");
}

ZT_TEST(adapters, a_compatible_family_that_lists_no_ranks_takes_any_rank_up_to_the_limit) {
  const Result<AdapterDeclaration> parsed = parse_adapter_declaration(with(R"("supported_ranks": [8, 16, 32, 64],)", ""));
  ZT_REQUIRE_OK(parsed);
  const AdapterDeclaration& d = *parsed;
  ZT_CHECK(d.lora_compatible);
  ZT_CHECK(d.supported_ranks.empty());
  // what the store's adapters carry (a rank of 1, an odd 36 and 52, the official 384) and the limit itself are all inside
  for (const std::uint32_t rank : {1u, 7u, 36u, 52u, 384u, kAdapterRankMax}) {
    CHECK_MSG(check_adapter(d, 1.0, rank, 16.0).empty(), "rank " + std::to_string(rank));
  }
  ZT_CHECK(check_adapter(d, 1.0, 0, 0.0).empty());  // not declared
  ZT_CHECK(contains(check_adapter(d, 1.0, kAdapterRankMax + 1, 16.0), "rank 513 is above the 512 an adapter descriptor may carry"));
  // the alpha the largest metadata states (420) is inside, and so is the limit
  ZT_CHECK(check_adapter(d, 1.0, 64, 420.0).empty());
}

ZT_TEST(adapters, a_stack_is_judged_by_its_depth) {
  const Result<AdapterDeclaration> parsed = parse_adapter_declaration(kGood);
  ZT_REQUIRE_OK(parsed);
  ZT_CHECK(check_adapter_stack(*parsed, 0).empty());
  ZT_CHECK(check_adapter_stack(*parsed, 1).empty());
  ZT_CHECK(check_adapter_stack(*parsed, 3).empty());
  const std::string deep = check_adapter_stack(*parsed, 4);
  ZT_CHECK(contains(deep, "4 adapters are stacked") && contains(deep, "at most 3") && contains(deep, "ltx25_distilled"));
}

ZT_TEST(adapters, the_conformance_declaration_is_the_gateways_limits_and_the_default_ranks) {
  const AdapterDeclaration d = conformance_adapter_declaration();
  ZT_CHECK(d.lora_compatible);
  ZT_CHECK((d.supported_ranks == std::vector<std::uint32_t>{8, 16, 32, 64}));
  ZT_CHECK(d.strength_min == kGatewayAdapterStrengthMin && d.strength_max == kGatewayAdapterStrengthMax);
  ZT_CHECK_EQ(d.max_stack, kGatewayMaxAdapters);
  ZT_CHECK_EQ(d.family, std::string("conformance"));
  // a declaration that names no family judges for "this workload"
  AdapterDeclaration anonymous = d;
  anonymous.family.clear();
  ZT_CHECK(contains(check_adapter(anonymous, 1.0, 7, 0.0), "this workload declares"));
}

// ------------------------------------------------------------------------------------------ the directory

ZT_TEST(adapters, a_directory_loads_in_name_order_and_names_the_file_it_cannot_read) {
  const std::filesystem::path dir = zt::scratch_dir() / "adapters_dir";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "b.json", with(R"("family": "ltx25_distilled")", R"("family": "second")"));
  write_text(dir / "a.json", with(R"("family": "ltx25_distilled")", R"("family": "first")"));
  write_text(dir / "ignored.txt", "not a declaration");
  std::filesystem::create_directories(dir / "nested.json");  // a directory, not a file, whatever its name
  const Result<std::vector<AdapterDeclaration>> loaded = load_adapter_declarations(dir);
  ZT_REQUIRE_OK(loaded);
  ZT_REQUIRE_EQ(loaded->size(), 2u);
  ZT_CHECK_EQ((*loaded)[0].family, std::string("first"));
  ZT_CHECK_EQ((*loaded)[1].family, std::string("second"));
  ZT_REQUIRE(find_adapter_declaration(*loaded, "second") != nullptr);
  ZT_CHECK(find_adapter_declaration(*loaded, "third") == nullptr);

  write_text(dir / "c.json", with(R"("lora_compatible": true,)", ""));
  ZT_CHECK_ERR_MSG(load_adapter_declarations(dir), Errc::Corrupt, "c.json");

  ZT_CHECK_ERR(load_adapter_declaration(dir / "absent.json"), Errc::NotFound);
  ZT_CHECK_ERR(load_adapter_declarations(zt::scratch_dir() / "adapters_no_such_directory"), Errc::Io);
}

ZT_TEST(adapters, two_files_for_one_family_collide_under_either_spelling_of_its_key) {
  const std::filesystem::path dir = zt::scratch_dir() / "adapters_collide";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "a.json", with(R"("family": "ltx25_distilled")", R"("family": "ltx2_5_distilled")"));  // the older spelling
  write_text(dir / "b.json", kGood);                                                                      // the settled one
  ZT_CHECK_ERR_MSG(load_adapter_declarations(dir), Errc::InvalidArgument, "both declare the family 'ltx25_distilled'");

  // the lookup compares by the canonical key too
  std::filesystem::remove(dir / "b.json");
  const Result<std::vector<AdapterDeclaration>> loaded = load_adapter_declarations(dir);
  ZT_REQUIRE_OK(loaded);
  ZT_CHECK(find_adapter_declaration(*loaded, "ltx25_distilled") != nullptr);
  ZT_CHECK(find_adapter_declaration(*loaded, "ltx2_5_distilled") != nullptr);
}

// ------------------------------------------------------------------------------------------ the repository

ZT_TEST(adapters, the_repositorys_declarations_name_carried_families_and_declare_what_z175_froze) {
  const std::filesystem::path root = ZETHUS_REPO_ROOT_DIR;
  const Result<std::vector<AdapterDeclaration>> declared = load_adapter_declarations(root / "native" / "manifests" / "adapters");
  ZT_REQUIRE_OK(declared);

  std::vector<std::string> carried;
  for (const auto& entry : std::filesystem::directory_iterator(root / "native" / "manifests")) {
    if (entry.path().extension() != ".json") continue;
    const Result<Manifest> manifest = load_manifest(entry.path());
    ZT_REQUIRE_OK(manifest);
    carried.emplace_back(canonical_family(manifest->family));
  }
  ZT_REQUIRE(!carried.empty());

  // a declaration for a family no manifest carries can only be a misspelling
  for (const AdapterDeclaration& d : *declared) {
    bool found = false;
    for (const std::string& family : carried) found = found || family == canonical_family(d.family);
    CHECK_MSG(found, "no manifest carries the family '" + d.family + "'");
  }
  // and every carried family says where it stands
  for (const std::string& family : carried) {
    CHECK_MSG(find_adapter_declaration(*declared, family) != nullptr, "the family '" + family + "' has no adapter declaration");
  }

  // the three families of this build: compatible, any rank up to the descriptor limit (no list: Z-179 measured the library, and a list of
  // the trainers' usual ranks refused 21 of the 48 adapters of these families), the gateway's range and stack
  for (const std::string_view family : {"ltx25_distilled", "h3_fl2va", "h3_fasth3_omni"}) {
    const AdapterDeclaration* d = find_adapter_declaration(*declared, family);
    REQUIRE_MSG(d != nullptr, std::string(family) + " has no declaration");
    CHECK_MSG(d->lora_compatible, std::string(family));
    CHECK_MSG(d->supported_ranks.empty(), std::string(family));
    CHECK_MSG(d->strength_min == kGatewayAdapterStrengthMin && d->strength_max == kGatewayAdapterStrengthMax, std::string(family));
    CHECK_MSG(d->max_stack == kGatewayMaxAdapters, std::string(family));
  }
}
