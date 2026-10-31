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
// ranks (`supported_ranks`, when the family takes only some), and the limits the gateway already enforces before a job reaches the core (a
// strength range and a stack depth), so a core fed by another client, or by a test, holds the same line. It does not say that this core
// applies adapters: a family route refuses them by name until its loader is built (LTX 2.5 distilled's is: adapter_stack.hpp, and
// ipc/adapters.hpp in the core), and `lora_compatible` is the statement that loader is held to.
//
// File form (`schema`, `family` and `lora_compatible` required; `supported_ranks`, `strength_range`, `max_stack` and `note` optional;
// unknown keys are refused). Without `supported_ranks` a compatible family takes any rank up to kAdapterRankMax, which is what the real
// families say: the adapters of the Studio's store run from rank 1 to 384 and 12 of the 39 LTX ones carry a different rank per module, so a
// list of "the ranks the trainers run at" refused 21 of the 48 adapters of the native families (Z-179).
//   { "schema": "zethus.native.adapters/1", "family": "ltx25_distilled", "lora_compatible": true,
//     "strength_range": [-1.0, 2.0], "max_stack": 3, "note": "..." }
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

// The ranks the conformance workload declares: a list, so that the logic that judges a rank against a family's list stays exercised. No
// real family lists ranks (see the file form above).
inline constexpr std::array<std::uint32_t, 4> kDefaultAdapterRanks = {8, 16, 32, 64};

// What a descriptor may carry on the wire whatever a family declares, as the adapter fixture states it (native/tests/data/lora_fixture.json,
// its `schema` block, Z-176): a declared rank is 1 to 512 and a declared alpha is 0 to 1024 (0 is "not declared" for both). A descriptor's
// rank is the largest rank in the adapter file (models/adapter_file.hpp reads it), and the alpha is the scale numerator the file does not
// already carry. The numbers are the measured library's with headroom, not a design choice: the largest rank in the 89 adapter files is 384,
// and the largest alpha either a tensor or a metadata key states is 420 (Z-179, replacing the 256 and 256 that Z-175 took from the fixture's
// first draft without checking them against the files). A family's `supported_ranks` must lie inside the rank limit, and a descriptor outside
// either limit is refused whatever the family says, so the contract the fixture pins is the one the core enforces.
inline constexpr std::uint32_t kAdapterRankMax = 512;
inline constexpr double kAdapterAlphaMax = 1024.0;

struct AdapterDeclaration {
  std::string family;                          // as written; compare through canonical_family
  bool lora_compatible{false};                 // the family's weights can take a low-rank adapter at all
  std::vector<std::uint32_t> supported_ranks;  // ascending, each 1 to kAdapterRankMax: the ranks an adapter may have. Empty on a compatible
                                               // family means any rank up to kAdapterRankMax; an incompatible family has none
  double strength_min{kGatewayAdapterStrengthMin};
  double strength_max{kGatewayAdapterStrengthMax};
  std::uint32_t max_stack{kGatewayMaxAdapters};  // the most adapters one job may stack
  std::string note;
};

// The declaration the conformance workload judges descriptors by: compatible, the default ranks (a list, on purpose) and the gateway's
// limits. No family file stands behind it.
AdapterDeclaration conformance_adapter_declaration();

// "" when `count` adapters may be stacked on a job of this family, otherwise why not.
std::string check_adapter_stack(const AdapterDeclaration& declared, std::size_t count);

// "" when one adapter with this strength, rank and alpha fits the declaration, otherwise why not. A rank of 0 and an alpha of 0 are the
// protocol's "not declared" (the core then reads them from the adapter file) and pass; a rank that is declared must be one the family lists
// (any rank, when it lists none), and no rank above kAdapterRankMax or alpha above kAdapterAlphaMax passes whatever the family says.
std::string check_adapter(const AdapterDeclaration& declared, double strength, std::uint32_t rank, double alpha);

// Parses one declaration. Unknown fields, an unknown schema, an empty family, a list of ranks that is empty (leave the field out to take any
// rank) or that an incompatible family carries, ranks that are not ascending whole numbers from 1 to kAdapterRankMax, a strength range that
// is not two finite ascending numbers, and a stack depth of 0 on a compatible family are refused.
Result<AdapterDeclaration> parse_adapter_declaration(std::string_view json_text);

// Reads and parses one file; a refusal names the file.
Result<AdapterDeclaration> load_adapter_declaration(const std::filesystem::path& path);

// Every *.json in `directory`, in name order. Two files that declare the same family are refused (the canonical family key decides, so the
// older spelling and the settled one collide).
Result<std::vector<AdapterDeclaration>> load_adapter_declarations(const std::filesystem::path& directory);

// The declaration of `family` among `entries` (compared by canonical key), or nullptr when none names it.
const AdapterDeclaration* find_adapter_declaration(const std::vector<AdapterDeclaration>& entries, std::string_view family) noexcept;

}  // namespace zethus::models
