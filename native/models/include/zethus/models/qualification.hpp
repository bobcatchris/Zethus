// What a core claims for a model family it carries, and the receipts behind the claim (plan section 2.3).
//
// The claim is data, not code. native/qualification/<family>.json names the state, the backend the
// evidence was earned on, the capability cell, and the receipts that carry it. The core advertises
// `model.<family>` from these files and from nowhere else, so a promotion, and a rollback, is one
// reviewable edit to one file. The family's manifest is not touched by it: the Phase 2 baseline pins that
// file's digest, and a promotion must not force a re-pin.
//
// Two rules keep the claim honest.
//  * It holds only on the backend it names. A core running another backend (the mock, a different
//    accelerator) claims build_verified, the state every carried family has by being built and loaded, so
//    it can never be routed a job it cannot run.
//  * Above build_verified it must cite evidence: the capability cell it was earned in and at least one
//    receipt, each named as outputs/receipts/<name>.json under the repository root. A claim without
//    them does not load, and a core that cannot load its claims does not start.
//
// The ladder is the plan's; passing one state does not imply a later one, so a file states exactly the
// state its receipts earn.
//
// A claim's cell begins with the platform the evidence was earned on ("windows+gfx1100", "linux+sm120+single",
// "linux+gfx1201"). The same family can be claimed on the same backend on two platforms (the HIP backend on a
// Windows card and on a Linux card are two sets of evidence), so the files are told apart by platform: both load,
// and a core takes the claims of its own platform (claims_for_platform) and no others. Within one platform one
// claim per family and backend remains the rule.
#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::models {

inline constexpr std::string_view kQualificationSchema = "zethus.qualification/1";

// The states of plan section 2.3, lowest first, spelled exactly as the plan, the manifests and the
// gateway spell them.
inline constexpr std::array<std::string_view, 7> kQualificationStates = {
    "build_verified",    "operator_verified", "graph_verified",         "e2e_verified",
    "memory_verified",   "performance_qualified", "production_enabled"};

// What every carried family has by construction, and what a core claims where no file says more.
inline constexpr std::string_view kBaselineQualification = "build_verified";

// Position of `state` on the ladder, 0 for build_verified; -1 for a spelling that is not the plan's.
int qualification_rank(std::string_view state) noexcept;

// True for outputs/receipts/<name>.json: the form a cited receipt takes. Forward slashes only, one file
// name, no parent steps and no hidden names, so the path cannot leave the receipts directory.
bool is_receipt_path(std::string_view path) noexcept;

struct Qualification {
  std::string family;                 // as written; compare through canonical_family
  std::string state;                  // one of kQualificationStates
  std::string backend;                // the backend the evidence was earned on, e.g. "hip"
  std::string cell;                   // the capability cell, e.g. "windows+gfx1100"
  std::vector<std::string> receipts;  // outputs/receipts/<name>.json, repository-relative
  std::string note;
};

// Parses one claim. Unknown fields, an unknown schema, a state outside the ladder, a malformed receipt
// path, a repeated receipt, and a claim above build_verified without a cell or without receipts are refused.
Result<Qualification> parse_qualification(std::string_view json_text);

// Reads and parses one file; a refusal names the file.
Result<Qualification> load_qualification(const std::filesystem::path& path);

// Every *.json in `directory`, in name order. Two files that claim the same family on the same backend
// on the same platform are refused (the canonical family key decides, so the older spelling and the settled
// one collide; a claim for a Windows cell and one for a Linux cell are not the same platform).
Result<std::vector<Qualification>> load_qualifications(const std::filesystem::path& directory);

// The platform a capability cell names: its first token when that is "windows" or "linux"; "" for an empty
// cell and for one whose first token is neither (a cell a test makes up), which holds everywhere.
std::string_view cell_platform(std::string_view cell) noexcept;

// The platform this build runs on: "windows", "linux", or "" on another system (which then takes every claim).
std::string_view host_platform() noexcept;

// The claims that speak for a core running on `platform`: those whose cell names the other platform are
// evidence earned elsewhere and are left out. A claim that names no platform, and every claim when `platform`
// is empty, stays. The order is kept.
std::vector<Qualification> claims_for_platform(std::vector<Qualification> entries, std::string_view platform);

// The state a core running `backend` claims for `family`: the matching entry's state, else
// build_verified. The view points into `entries` (or at a constant) and lasts as long as they do.
std::string_view claimed_state(const std::vector<Qualification>& entries, std::string_view family,
                               std::string_view backend) noexcept;

}  // namespace zethus::models
