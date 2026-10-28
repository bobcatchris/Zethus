// What the engine and server tests share: a manifest and an engine configuration that run the mock backend
// beside the test program, a sink that collects events, and small readers for the JSON the events carry.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/core/ipc/engine.hpp"
#include "zethus/core/ipc/messages.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"

namespace zt::rig {

// The two components of the real family that a request can name; the paths are the real manifest's. The digests
// are placeholders of the right shape (nothing here opens a checkpoint), so the manifest also survives a trip
// through manifest_to_json and parse_manifest, which is how a test hands it to `zethus-core serve`.
inline zethus::models::Manifest test_manifest() {
  zethus::models::Manifest m;
  m.family = "ltx2_5_distilled";
  zethus::models::ManifestComponent transformer;
  transformer.id = "transformer";
  transformer.path = "ltx_video/ltx_2_5/ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors";
  transformer.rule = "test";
  transformer.tensor_table_sha256 = std::string(64, 'a');
  transformer.binding_table_sha256 = std::string(64, 'b');
  zethus::models::ManifestComponent video_vae;
  video_vae.id = "video_vae";
  video_vae.path = "ltx_video/ltx_2_5/ltx-2.5-22b_video_vae_bf16.safetensors";
  video_vae.rule = "test";
  video_vae.tensor_table_sha256 = std::string(64, 'c');
  video_vae.binding_table_sha256 = std::string(64, 'd');
  m.components = {transformer, video_vae};
  return m;
}

inline zethus::ipc::EngineConfig engine_config(std::chrono::milliseconds step_delay = std::chrono::milliseconds(0)) {
  zethus::ipc::EngineConfig config;
  config.plugin_dir = zethus::executable_dir();
  config.backend = "mock";
  config.manifests.push_back(test_manifest());
  config.step_delay = step_delay;
  return config;
}

inline zethus::ipc::GenerateSpec generate_spec(std::string model = "mock", std::uint32_t steps = 3, std::int64_t seed = 7) {
  zethus::ipc::GenerateSpec spec;
  spec.model_id = std::move(model);
  spec.prompt = "a lighthouse in fog";
  spec.steps = steps;
  spec.width = 640;
  spec.height = 384;
  spec.frames = 17;
  spec.seed = seed;
  return spec;
}

// ------------------------------------------------------------------------------------------ json access

// The member at keys[0] / keys[1] / ... of `root`; nullptr when any step is missing.
inline const zethus::json::Value* at_path(const zethus::json::Value& root, std::initializer_list<std::string_view> keys) {
  const zethus::json::Value* v = &root;
  for (const std::string_view key : keys) {
    v = v->find(key);
    if (v == nullptr) return nullptr;
  }
  return v;
}

inline std::string string_at(const zethus::json::Value& root, std::initializer_list<std::string_view> keys, std::string fallback = "<absent>") {
  const zethus::json::Value* v = at_path(root, keys);
  return v != nullptr && v->is_string() ? v->as_string() : fallback;
}

// The JSON an event carries: a lifecycle event's result_json, or a generic event's json. Null when it carries none.
inline zethus::json::Value event_json(const zethus::ipc::Event& event) {
  std::string text;
  if (const auto* outcome = std::get_if<zethus::ipc::JobOutcome>(&event.body)) text = outcome->result_json;
  if (const auto* generic = std::get_if<zethus::ipc::GenericEvent>(&event.body)) text = generic->json;
  if (text.empty()) return {};
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  return parsed.ok() ? std::move(parsed).value() : zethus::json::Value{};
}

// ----------------------------------------------------------------------------------------------- sink

// Keeps every event the engine publishes, tagged with the session it was published for.
class Collector final : public zethus::ipc::EventSink {
 public:
  struct Item {
    std::uint64_t owner{0};
    zethus::ipc::Event event;
  };

  void publish(std::uint64_t owner, zethus::ipc::Event event) override {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      items_.push_back(Item{owner, std::move(event)});
    }
    cv_.notify_all();
  }

  std::vector<Item> snapshot() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return items_;
  }

  // The names of the events of one job (all events when `job_id` is empty), in the order they were published.
  std::vector<std::string> names(std::string_view job_id = {}) const {
    std::vector<std::string> out;
    for (const Item& item : snapshot()) {
      if (job_id.empty() || item.event.job_id == job_id) out.push_back(item.event.name);
    }
    return out;
  }

  std::optional<zethus::ipc::Event> find(std::string_view name, std::string_view job_id = {}) const {
    for (const Item& item : snapshot()) {
      if (item.event.name == name && (job_id.empty() || item.event.job_id == job_id)) return item.event;
    }
    return std::nullopt;
  }

  std::size_t count(std::string_view name, std::string_view job_id = {}) const {
    std::size_t n = 0;
    for (const Item& item : snapshot()) {
      if (item.event.name == name && (job_id.empty() || item.event.job_id == job_id)) ++n;
    }
    return n;
  }

  // Waits until an event with this name (for this job, when one is named) has been published.
  bool wait_for(std::string_view name, std::string_view job_id, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] {
      for (const Item& item : items_) {
        if (item.event.name == name && (job_id.empty() || item.event.job_id == job_id)) return true;
      }
      return false;
    });
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<Item> items_;
};

}  // namespace zt::rig
