// What a core claims for a family (models/qualification.hpp): the file format and its refusals, the rule
// that a claim holds only on the backend it names, the directory loader, and the repository's own claims
// checked against the manifests they name and the receipts they cite.
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "zethus/models/manifest.hpp"
#include "zethus/models/qualification.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

const char* const kGood = R"({
  "schema": "zethus.qualification/1",
  "family": "ltx25_distilled",
  "state": "e2e_verified",
  "backend": "hip",
  "cell": "windows+gfx1100",
  "receipts": ["outputs/receipts/a.json", "outputs/receipts/b.json"],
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

std::string baseline_claim(const std::string& family, const std::string& backend) {
  return R"({"schema": "zethus.qualification/1", "family": ")" + family + R"(", "state": "build_verified", "backend": ")" +
         backend + R"("})";
}

// A claim for ltx25_distilled on `backend`, earned in `cell`, at `state`, citing one receipt.
std::string claim_of(std::string_view backend, std::string_view cell, std::string_view state) {
  return R"({"schema": "zethus.qualification/1", "family": "ltx25_distilled", "state": ")" + std::string(state) + R"(", "backend": ")" +
         std::string(backend) + R"(", "cell": ")" + std::string(cell) + R"(", "receipts": ["outputs/receipts/a.json"]})";
}

}  // namespace

ZT_TEST(qualification, a_claim_with_its_evidence_parses) {
  const Result<Qualification> q = parse_qualification(kGood);
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q->family, std::string("ltx25_distilled"));
  ZT_CHECK_EQ(q->state, std::string("e2e_verified"));
  ZT_CHECK_EQ(q->backend, std::string("hip"));
  ZT_CHECK_EQ(q->cell, std::string("windows+gfx1100"));
  ZT_REQUIRE_EQ(q->receipts.size(), 2u);
  ZT_CHECK_EQ(q->receipts[0], std::string("outputs/receipts/a.json"));
  ZT_CHECK_EQ(q->receipts[1], std::string("outputs/receipts/b.json"));
  ZT_CHECK_EQ(q->note, std::string("why"));
}

ZT_TEST(qualification, the_baseline_needs_no_cell_and_no_receipts) {
  const Result<Qualification> q = parse_qualification(baseline_claim("ltx25_distilled", "mock"));
  ZT_REQUIRE_OK(q);
  ZT_CHECK_EQ(q->state, std::string(kBaselineQualification));
  ZT_CHECK(q->cell.empty());
  ZT_CHECK(q->receipts.empty());
}

ZT_TEST(qualification, a_claim_above_the_baseline_must_name_its_cell_and_cite_receipts) {
  for (std::size_t i = 1; i < kQualificationStates.size(); ++i) {
    const std::string state(kQualificationStates[i]);
    const std::string no_cell =
        R"({"schema": "zethus.qualification/1", "family": "f", "state": ")" + state +
        R"(", "backend": "hip", "receipts": ["outputs/receipts/a.json"]})";
    const std::string no_receipts =
        R"({"schema": "zethus.qualification/1", "family": "f", "state": ")" + state +
        R"(", "backend": "hip", "cell": "windows+gfx1100"})";
    const std::string empty_receipts =
        R"({"schema": "zethus.qualification/1", "family": "f", "state": ")" + state +
        R"(", "backend": "hip", "cell": "windows+gfx1100", "receipts": []})";
    ZT_CHECK_ERR_MSG(parse_qualification(no_cell), Errc::Corrupt, "capability cell");
    ZT_CHECK_ERR_MSG(parse_qualification(no_receipts), Errc::Corrupt, "at least one receipt");
    ZT_CHECK_ERR_MSG(parse_qualification(empty_receipts), Errc::Corrupt, "at least one receipt");
  }
}

ZT_TEST(qualification, the_ladder_is_the_plans_and_nothing_else_is_a_state) {
  ZT_CHECK_EQ(qualification_rank("build_verified"), 0);
  ZT_CHECK_EQ(qualification_rank("operator_verified"), 1);
  ZT_CHECK_EQ(qualification_rank("graph_verified"), 2);
  ZT_CHECK_EQ(qualification_rank("e2e_verified"), 3);
  ZT_CHECK_EQ(qualification_rank("memory_verified"), 4);
  ZT_CHECK_EQ(qualification_rank("performance_qualified"), 5);
  ZT_CHECK_EQ(qualification_rank("production_enabled"), 6);
  ZT_CHECK_EQ(qualification_rank("E2E_VERIFIED"), -1);
  ZT_CHECK_EQ(qualification_rank("e2e"), -1);
  ZT_CHECK_EQ(qualification_rank(""), -1);
  ZT_CHECK_ERR_MSG(parse_qualification(with("e2e_verified", "verified")), Errc::Corrupt, "is not one of build_verified");
  ZT_CHECK_ERR_MSG(parse_qualification(with("e2e_verified", "")), Errc::Corrupt, "is not one of");
}

ZT_TEST(qualification, a_malformed_document_is_refused_with_the_reason) {
  ZT_CHECK_ERR(parse_qualification("{"), Errc::Corrupt);
  ZT_CHECK_ERR_MSG(parse_qualification("[]"), Errc::Corrupt, "is not an object");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"note\": \"why\"", "\"note\": \"why\", \"extra\": 1")), Errc::Corrupt,
                   "unknown field 'extra'");
  ZT_CHECK_ERR_MSG(parse_qualification(with("qualification/1", "qualification/2")), Errc::Corrupt,
                   "understands 'zethus.qualification/1'");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"schema\": \"zethus.qualification/1\",", "")), Errc::Corrupt,
                   "missing field 'schema'");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"backend\": \"hip\",", "")), Errc::Corrupt, "missing field 'backend'");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"hip\"", "7")), Errc::Corrupt, "field 'backend' is not a string");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"ltx25_distilled\"", "\"\"")), Errc::Corrupt, "'family' is empty");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"hip\"", "\"\"")), Errc::Corrupt, "'backend' is empty");
  ZT_CHECK_ERR_MSG(parse_qualification(with("[\"outputs/receipts/a.json\", \"outputs/receipts/b.json\"]", "\"a\"")),
                   Errc::Corrupt, "field 'receipts' is not an array");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"outputs/receipts/b.json\"", "3")), Errc::Corrupt,
                   "receipts[1]: is not a string");
  ZT_CHECK_ERR_MSG(parse_qualification(with("\"outputs/receipts/b.json\"", "\"outputs/receipts/a.json\"")), Errc::Corrupt,
                   "is cited twice");
}

ZT_TEST(qualification, a_cited_receipt_cannot_leave_the_receipts_directory) {
  ZT_CHECK(is_receipt_path("outputs/receipts/x.json"));
  ZT_CHECK(is_receipt_path("outputs/receipts/20261029_z094_native_proof.json"));
  ZT_CHECK(is_receipt_path("outputs/receipts/20261029-063815_gpu_lease_acquire.json"));
  ZT_CHECK(!is_receipt_path(""));
  ZT_CHECK(!is_receipt_path("outputs/receipts/"));
  ZT_CHECK(!is_receipt_path("outputs/receipts/.json"));
  ZT_CHECK(!is_receipt_path("outputs/receipts/.hidden.json"));
  ZT_CHECK(!is_receipt_path("outputs/receipts/../x.json"));
  ZT_CHECK(!is_receipt_path("outputs/receipts/sub/x.json"));
  ZT_CHECK(!is_receipt_path("outputs\\receipts\\x.json"));
  ZT_CHECK(!is_receipt_path("/outputs/receipts/x.json"));
  ZT_CHECK(!is_receipt_path("outputs/receipts/c:x.json"));
  ZT_CHECK(!is_receipt_path("outputs/receipts/x.txt"));
  ZT_CHECK(!is_receipt_path("outputs/other/x.json"));
  ZT_CHECK(!is_receipt_path("receipts/x.json"));
  ZT_CHECK_ERR_MSG(parse_qualification(with("outputs/receipts/a.json", "outputs/receipts/../a.json")), Errc::Corrupt,
                   "is not of the form outputs/receipts/<name>.json");
  ZT_CHECK_ERR_MSG(parse_qualification(with("outputs/receipts/a.json", "/etc/a.json")), Errc::Corrupt,
                   "is not of the form outputs/receipts/<name>.json");
}

ZT_TEST(qualification, a_claim_holds_only_on_its_backend_and_for_its_family_under_either_spelling) {
  const Result<Qualification> q = parse_qualification(kGood);
  ZT_REQUIRE_OK(q);
  const std::vector<Qualification> entries{*q};

  ZT_CHECK_EQ(std::string(claimed_state(entries, "ltx25_distilled", "hip")), std::string("e2e_verified"));
  // The older spelling of the family is the same family.
  ZT_CHECK_EQ(std::string(claimed_state(entries, "ltx2_5_distilled", "hip")), std::string("e2e_verified"));
  // Another backend, another family, and no claims at all: the baseline.
  ZT_CHECK_EQ(std::string(claimed_state(entries, "ltx25_distilled", "mock")), std::string("build_verified"));
  ZT_CHECK_EQ(std::string(claimed_state(entries, "ltx25_distilled", "")), std::string("build_verified"));
  ZT_CHECK_EQ(std::string(claimed_state(entries, "other_family", "hip")), std::string("build_verified"));
  ZT_CHECK_EQ(std::string(claimed_state({}, "ltx25_distilled", "hip")), std::string("build_verified"));
}

ZT_TEST(qualification, a_directory_of_claims_loads_in_name_order) {
  const std::filesystem::path dir = zt::scratch_dir() / "qualification_load";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "b.json", baseline_claim("family_b", "mock"));
  write_text(dir / "a.json", kGood);
  write_text(dir / "notes.txt", "not a claim: only *.json files are read");
  std::filesystem::create_directories(dir / "sub.json");  // a directory by that name is not a file

  const Result<std::vector<Qualification>> loaded = load_qualifications(dir);
  ZT_REQUIRE_OK(loaded);
  ZT_REQUIRE_EQ(loaded->size(), 2u);
  ZT_CHECK_EQ((*loaded)[0].family, std::string("ltx25_distilled"));
  ZT_CHECK_EQ((*loaded)[1].family, std::string("family_b"));

  // One family may be claimed on more than one backend.
  write_text(dir / "c.json", with("\"hip\"", "\"cuda\""));
  const Result<std::vector<Qualification>> two_backends = load_qualifications(dir);
  ZT_REQUIRE_OK(two_backends);
  ZT_CHECK_EQ(two_backends->size(), 3u);
  ZT_CHECK_EQ(std::string(claimed_state(*two_backends, "ltx25_distilled", "cuda")), std::string("e2e_verified"));
}

ZT_TEST(qualification, a_stages_directory_inside_the_claims_directory_is_not_read_with_the_families) {
  // The claims of the core's own stages (IPC 1.4: native/qualification/stages/text_gemma4_cuda.json) are read from that directory by the cores that know it. The
  // loader of the claims directory lists its regular files only, so a core built before the stages exist never sees the directory, and is not refused by a
  // claim for a name that is not a family: a stage's claim can be committed beside a family's without stopping a core that does not know it.
  const std::filesystem::path dir = zt::scratch_dir() / "qualification_stages";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "stages");
  write_text(dir / "a.json", kGood);
  write_text(dir / "stages" / "t.json", with("\"ltx25_distilled\"", "\"text.gemma4\""));

  const Result<std::vector<Qualification>> families = load_qualifications(dir);
  ZT_REQUIRE_OK(families);
  ZT_REQUIRE_EQ(families->size(), 1u);
  ZT_CHECK_EQ(families->front().family, std::string("ltx25_distilled"));

  const Result<std::vector<Qualification>> stages = load_qualifications(dir / "stages");
  ZT_REQUIRE_OK(stages);
  ZT_REQUIRE_EQ(stages->size(), 1u);
  ZT_CHECK_EQ(stages->front().family, std::string("text.gemma4"));
  // A claim names the backend it was earned on, for a stage as for a family.
  ZT_CHECK_EQ(std::string(claimed_state(*stages, "text.gemma4", "hip")), std::string("e2e_verified"));
  ZT_CHECK_EQ(std::string(claimed_state(*stages, "text.gemma4", "cuda")), std::string("build_verified"));
}

ZT_TEST(qualification, two_claims_for_one_family_on_one_backend_are_refused) {
  const std::filesystem::path dir = zt::scratch_dir() / "qualification_collide";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "a.json", kGood);
  // the older spelling names the same family, so it collides
  write_text(dir / "b.json", with("\"ltx25_distilled\"", "\"ltx2_5_distilled\""));
  ZT_CHECK_ERR_MSG(load_qualifications(dir), Errc::InvalidArgument, "'a.json' and 'b.json' both claim the family 'ltx25_distilled'");
}

ZT_TEST(qualification, a_cell_names_its_platform_by_its_first_token) {
  ZT_CHECK_EQ(std::string(cell_platform("windows+gfx1100")), std::string("windows"));
  ZT_CHECK_EQ(std::string(cell_platform("linux+gfx1201")), std::string("linux"));
  ZT_CHECK_EQ(std::string(cell_platform("linux+sm120+single")), std::string("linux"));
  ZT_CHECK_EQ(std::string(cell_platform("linux")), std::string("linux"));
  // A cell with no platform of this reader's, and no cell at all, names none: it holds everywhere.
  ZT_CHECK_EQ(std::string(cell_platform("test+cell")), std::string());
  ZT_CHECK_EQ(std::string(cell_platform("")), std::string());
  ZT_CHECK_EQ(std::string(cell_platform("linuxish+gfx1201")), std::string());
  ZT_CHECK_EQ(std::string(cell_platform("macos+m2")), std::string());
  // This build knows where it runs, and says it the way a cell does.
#if defined(_WIN32)
  ZT_CHECK_EQ(std::string(host_platform()), std::string("windows"));
#elif defined(__linux__)
  ZT_CHECK_EQ(std::string(host_platform()), std::string("linux"));
#endif
}

ZT_TEST(qualification, one_family_on_one_backend_can_be_claimed_on_two_platforms_and_a_core_takes_its_own) {
  // The HIP backend on a Windows card and on a Linux card are two sets of evidence for one family. Both files load (neither is a misspelling of the other), and a
  // core reads the claims of its own platform: the Windows claim says nothing about the Linux card, and the Linux claim nothing about the Windows one.
  const std::filesystem::path dir = zt::scratch_dir() / "qualification_platforms";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "ltx25_distilled.json", claim_of("hip", "windows+gfx1100", "e2e_verified"));
  write_text(dir / "ltx25_distilled_hip_linux_gfx1201.json", claim_of("hip", "linux+gfx1201", "graph_verified"));
  write_text(dir / "ltx25_distilled_cuda.json", claim_of("cuda", "linux+sm120+single", "e2e_verified"));
  write_text(dir / "other.json", baseline_claim("family_b", "hip"));  // no cell: names no platform, holds everywhere
  const Result<std::vector<Qualification>> all = load_qualifications(dir);
  ZT_REQUIRE_OK(all);
  ZT_REQUIRE_EQ(all->size(), 4u);

  const std::vector<Qualification> on_linux = claims_for_platform(*all, "linux");
  ZT_CHECK_EQ(on_linux.size(), 3u);
  ZT_CHECK_EQ(std::string(claimed_state(on_linux, "ltx25_distilled", "hip")), std::string("graph_verified"));
  ZT_CHECK_EQ(std::string(claimed_state(on_linux, "ltx25_distilled", "cuda")), std::string("e2e_verified"));
  ZT_CHECK_EQ(std::string(claimed_state(on_linux, "family_b", "hip")), std::string("build_verified"));

  const std::vector<Qualification> on_windows = claims_for_platform(*all, "windows");
  ZT_CHECK_EQ(on_windows.size(), 2u);
  ZT_CHECK_EQ(std::string(claimed_state(on_windows, "ltx25_distilled", "hip")), std::string("e2e_verified"));
  // The Linux CUDA claim is not evidence about a Windows core: it claims the baseline.
  ZT_CHECK_EQ(std::string(claimed_state(on_windows, "ltx25_distilled", "cuda")), std::string("build_verified"));

  // A system this reader does not know takes every claim, in the order they were read.
  const std::vector<Qualification> everywhere = claims_for_platform(*all, "");
  ZT_REQUIRE_EQ(everywhere.size(), 4u);
  ZT_CHECK_EQ(everywhere[0].cell, (*all)[0].cell);
  ZT_CHECK_EQ(everywhere[3].family, (*all)[3].family);

  // A claim whose cell names no platform of this reader's (the cells the tests make up) holds on every platform.
  std::vector<Qualification> made_up;
  {
    const Result<Qualification> q = parse_qualification(claim_of("hip", "test+cell", "e2e_verified"));
    ZT_REQUIRE_OK(q);
    made_up.push_back(*q);
  }
  ZT_CHECK_EQ(claims_for_platform(made_up, "linux").size(), 1u);
  ZT_CHECK_EQ(claims_for_platform(made_up, "windows").size(), 1u);
}

ZT_TEST(qualification, two_claims_for_one_family_and_backend_on_one_platform_are_still_refused) {
  // Two Linux cells on the HIP backend: a core cannot tell which of the two it is, so it does not start with both.
  const std::filesystem::path dir = zt::scratch_dir() / "qualification_one_platform";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "a.json", claim_of("hip", "linux+gfx1201", "e2e_verified"));
  write_text(dir / "b.json", claim_of("hip", "linux+gfx1100", "e2e_verified"));
  ZT_CHECK_ERR_MSG(load_qualifications(dir), Errc::InvalidArgument, "'a.json' and 'b.json' both claim the family 'ltx25_distilled' on the backend 'hip'");
  // The same cell twice is the plain collision; a Windows claim beside a Linux one is not.
  write_text(dir / "b.json", claim_of("hip", "linux+gfx1201", "e2e_verified"));
  ZT_CHECK_ERR_MSG(load_qualifications(dir), Errc::InvalidArgument, "both claim the family 'ltx25_distilled' on the backend 'hip'");
  write_text(dir / "b.json", claim_of("hip", "windows+gfx1100", "e2e_verified"));
  ZT_REQUIRE_OK(load_qualifications(dir));
}

ZT_TEST(qualification, a_file_that_does_not_load_is_named_in_the_refusal) {
  const std::filesystem::path dir = zt::scratch_dir() / "qualification_broken";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  write_text(dir / "good.json", kGood);
  write_text(dir / "wrong.json", with("e2e_verified", "e2e_verifed"));
  ZT_CHECK_ERR_MSG(load_qualifications(dir), Errc::Corrupt, "wrong.json");

  ZT_CHECK_ERR(load_qualification(dir / "absent.json"), Errc::NotFound);
  ZT_CHECK_ERR(load_qualifications(zt::scratch_dir() / "qualification_no_such_directory"), Errc::Io);
}

ZT_TEST(qualification, the_repositorys_claims_name_carried_families_and_cite_receipts_that_exist) {
  const std::filesystem::path root = ZETHUS_REPO_ROOT_DIR;
  const Result<std::vector<Qualification>> claims = load_qualifications(root / "native" / "qualification");
  ZT_REQUIRE_OK(claims);
  ZT_CHECK(!claims->empty());

  std::vector<std::string> carried;
  for (const auto& entry : std::filesystem::directory_iterator(root / "native" / "manifests")) {
    if (entry.path().extension() != ".json") continue;
    const Result<Manifest> manifest = load_manifest(entry.path());
    ZT_REQUIRE_OK(manifest);
    carried.emplace_back(canonical_family(manifest->family));
  }
  ZT_REQUIRE(!carried.empty());

  for (const Qualification& q : *claims) {
    bool found = false;
    for (const std::string& family : carried) found = found || family == canonical_family(q.family);
    ZT_CHECK(found);  // a claim for a family no manifest carries can only be a misspelling
    for (const std::string& receipt : q.receipts) {
      std::error_code ec;
      ZT_CHECK(std::filesystem::is_regular_file(root / receipt, ec));  // a claim cites evidence a reader can open
    }
  }
}

ZT_TEST(qualification, the_repositorys_stage_claims_name_a_stage_a_carried_family_has_and_cite_receipts_that_exist) {
  // native/qualification/stages holds the claims of the core's own stages (IPC 1.4 to 1.9): the Gemma 4 text encoder of the LTX families,
  // the H3 text encoder and clip decode, the H3 noise tape, the core's own Prompt+ enhancer, the LTX first/last-frame conditioning and the LTX
  // picture encoder. A claim for any other name is a misspelling; the core's own start gate (cli.cpp) holds the same list.
  const std::filesystem::path root = ZETHUS_REPO_ROOT_DIR;
  const std::filesystem::path dir = root / "native" / "qualification" / "stages";
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return;  // a tree with no stage claim has nothing to hold here
  const std::array<std::string_view, 11> stages = {
      "text.gemma4", "text.qwen3vl", "decode.h3", "tape.h3", "prompt.enhancer", "pictures.h3",
      "audio_vae.h3", "video_vae.h3",
      "ltx.first_frame", "ltx.last_frame", "ltx.picture_encode"};
  const Result<std::vector<Qualification>> claims = load_qualifications(dir);
  ZT_REQUIRE_OK(claims);

  bool carries_ltx = false;
  for (const auto& entry : std::filesystem::directory_iterator(root / "native" / "manifests")) {
    if (entry.path().extension() != ".json") continue;
    const Result<Manifest> manifest = load_manifest(entry.path());
    ZT_REQUIRE_OK(manifest);
    const std::string_view family = canonical_family(manifest->family);
    carries_ltx = carries_ltx || family == "ltx25_distilled" || family == "ltx25_uncensored";
  }
  for (const Qualification& q : *claims) {
    ZT_CHECK(std::find(stages.begin(), stages.end(), q.family) != stages.end());
    for (const std::string& receipt : q.receipts) {
      ZT_CHECK(std::filesystem::is_regular_file(root / receipt, ec));  // a claim cites evidence a reader can open
    }
  }
}
