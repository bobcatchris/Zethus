// A job's adapters on the LTX 2.5 two-stage route (Z-179 item 4): the descriptors the gateway sent, opened against the family as a
// models::AdapterStack, and handed to the pipeline through the provider interface it reads them by (ltx25_adapters.hpp). The engine opens them
// twice, on purpose: at the door, so a job whose adapters cannot be applied is refused before anything is loaded, and at the start of the run, so
// the mapped files live exactly as long as the job does. The receipt writers say what each file held and what became of it.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/ipc/messages.hpp"
#include "zethus/core/ltx25_adapters.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/models/adapters.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ipc {

// The model's layers an adapter can address, sorted (ltx25::adapter_module_names of the production shape).
const std::vector<std::string>& ltx25_adapter_layers();

// The Wan 2.2 model's layers an adapter can address, sorted (400 block linears and 7 global linears).
const std::vector<std::string>& wan22_adapter_layers();

// The native 2D DiT model's layers an adapter can address, sorted.
const std::vector<std::string>& dit2d_adapter_layers(std::string_view family);

// The MiniMax H3 model's layers an adapter can address, sorted (50 blocks).
const std::vector<std::string>& h3_adapter_layers();

// The descriptors of a job as the models layer takes them. The gateway resolves a name to its file and the core does not guess at the store, so
// a descriptor with no path is refused.
Result<std::vector<models::AdapterRequest>> adapter_requests(const std::vector<LoraSpec>& loras);

// What the pipeline reads a job's adapters through: the stack's views, as the core's own factor type.
class StackAdapterProvider final : public ltx25::AdapterProvider {
 public:
  explicit StackAdapterProvider(models::AdapterStack stack) : stack_(std::move(stack)) {}

  std::vector<ltx25::LowRankFactors> layers(std::string_view module) const override;
  const models::AdapterStack& stack() const noexcept { return stack_; }

 private:
  models::AdapterStack stack_;
};

// Opens the adapters of a job for `family`: each judged against `declared` (the family's declaration, or none), bound to the family's transformer
// under `checkpoint_root`, and every module they address checked against the layers the model applies adapters to.
Result<std::unique_ptr<StackAdapterProvider>> open_job_adapters(std::string_view family, const std::filesystem::path& checkpoint_root,
                                                                const std::vector<LoraSpec>& loras, const models::AdapterDeclaration* declared);

// result.adapters of a family job: every descriptor as it arrived, in order (an empty list when the job named none, as the conformance workload's
// receipt has it, so a reader can take the key unconditionally), and for a job that opened its adapters (`stack` not null) what each file held and
// what became of it. `applied` is true when the adapter's factors rode beside the layers; an adapter of strength 0 is opened, judged and bound like
// the others and contributes nothing, and says so.
void write_family_adapters(json::Writer& w, const std::vector<LoraSpec>& loras, const models::AdapterStack* stack);
void write_family_adapters(json::Writer& w, const std::vector<LoraSpec>& loras, std::span<const models::AdapterOutcome> outcomes);

// features.loras_applied: the gateway receipt's own type (the list of what the profile attached, {name, strength}), here the adapters whose factors
// rode beside the layers. Empty without a stack.
void write_loras_applied(json::Writer& w, const std::vector<LoraSpec>& loras, const models::AdapterStack* stack);
void write_loras_applied(json::Writer& w, const std::vector<LoraSpec>& loras, std::span<const models::AdapterOutcome> outcomes);

// How many of the stack's adapters rode beside the layers.
std::size_t applied_adapters(const models::AdapterStack& stack) noexcept;

}  // namespace zethus::ipc
