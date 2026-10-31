// What a model family declares about the adapters (LoRAs) it can take, and the one place an adapter descriptor of the IPC protocol
// (LoraSpec, 1.3) is judged against that declaration (Z-175).
//
// The declaration is data, beside the manifest and not inside it: native/manifests/adapters/<family>.json. A manifest is pinned by
// digest in the qualification gates, so a key added to it would force a re-pin of every family, and the manifest parser refuses a key it
// does not know. The adapter statement therefore lives in a file of its own that names its family, the way
// native/qualification/<family>.json does for the claim, and the manifest loader (which lists the manifests directory's regular files
// only) never sees it. The core reads both at start and refuses a declaration for a family no manifest carries.
//
// A declaration says what the family's weights can take: whether a low-rank adapter fits them at all (`lora_compatible`), at which
// ranks (`supported_ranks`), and the limits the gateway already enforces before a job reaches the core (a strength range and a stack
// depth), so a core fed by another client, or by a test, holds the same line. It does not say that this core applies adapters: a family
// route refuses them by name until the loader that merges them is built, and `lora_compatible` is the statement that loader will be held to.
//
// File form (every key but `note`, `strength_range`, `max_stack` required; unknown keys are refused):
//   { "schema": "zethus.native.adapters/1", "family": "ltx25_distilled", "lora_compatible": true,
//     "supported_ranks": [8, 16, 32, 64], "strength_range": [-1.0, 2.0], "max_stack": 3, "note": "..." }
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::models {

inline constexpr std::string_view kAdapterSchema = "zethus.native.adapters/1";

// The limits the gateway puts on a job before it reaches the core (backend/app/engine/engine_bridge.py: MAX_LORAS and
// LORA_STRENGTH_RANGE). A declaration that does not state them takes these, and tools/ops/probe_ipc_adapters.py holds both sides to the
// same numbers.
inline constexpr std::uint32_t kGatewayMaxAdapters = 3;
inline constexpr double kGatewayAdapterStrengthMin = -1.0;
inline constexpr double kGatewayAdapterStrengthMax = 2.0;

// The ranks the families of this build declare: the ones the LoRA trainers the Studio's adapters come from are run at.
inline constexpr std::array<std::uint32_t, 4> kDefaultAdapterRanks = {8, 16, 32, 64};

// What a descriptor may carry on the wire whatever a family declares, as the adapter fixture states it (native/tests/data/lora_fixture.json,
// its `schema` block, Z-176): a declared rank is 1 to 256 and a declared alpha is 0 to 256 (0 is "not declared" for both). A family's
// `supported_ranks` must lie inside the rank limit, and a descriptor outside either is refused whatever the family says, so the contract the
// fixture pins is the one the core enforces.
inline constexpr std::uint32_t kAdapterRankMax = 256;
inline constexpr double kAdapterAlphaMax = 256.0;

struct AdapterDeclaration {
  std::string family;                          // as written; compare through canonical_family
  bool lora_compatible{false};                 // the family's weights can take a low-rank adapter at all
  std::vector<std::uint32_t> supported_ranks;  // ascending, each 1 to kAdapterRankMax: the ranks an adapter may have; non-empty when compatible
  double strength_min{kGatewayAdapterStrengthMin};
  double strength_max{kGatewayAdapterStrengthMax};
  std::uint32_t max_stack{kGatewayMaxAdapters};  // the most adapters one job may stack
  std::string note;
};

// The declaration the conformance workload judges descriptors by: compatible, the default ranks and the gateway's limits. No family file
// stands behind it; it is what a family that declares nothing unusual would say.
AdapterDeclaration conformance_adapter_declaration();

// "" when `count` adapters may be stacked on a job of this family, otherwise why not.
std::string check_adapter_stack(const AdapterDeclaration& declared, std::size_t count);

// "" when one adapter with this strength, rank and alpha fits the declaration, otherwise why not. A rank of 0 and an alpha of 0 are the
// protocol's "not declared" (the core then reads them from the adapter file) and pass; a rank that is declared must be one the family lists,
// and no rank above kAdapterRankMax or alpha above kAdapterAlphaMax passes whatever the family lists.
std::string check_adapter(const AdapterDeclaration& declared, double strength, std::uint32_t rank, double alpha);

// Parses one declaration. Unknown fields, an unknown schema, an empty family, a compatible family without ranks (or an incompatible one
// with some), ranks that are not ascending whole numbers from 1 to kAdapterRankMax, a strength range that is not two finite ascending
// numbers, and a stack depth of 0 on a compatible family are refused.
Result<AdapterDeclaration> parse_adapter_declaration(std::string_view json_text);

// Reads and parses one file; a refusal names the file.
Result<AdapterDeclaration> load_adapter_declaration(const std::filesystem::path& path);

// Every *.json in `directory`, in name order. Two files that declare the same family are refused (the canonical family key decides, so the
// older spelling and the settled one collide).
Result<std::vector<AdapterDeclaration>> load_adapter_declarations(const std::filesystem::path& directory);

// The declaration of `family` among `entries` (compared by canonical key), or nullptr when none names it.
const AdapterDeclaration* find_adapter_declaration(const std::vector<AdapterDeclaration>& entries, std::string_view family) noexcept;

}  // namespace zethus::models
