// A job's adapters on the LTX 2.5 route (zethus/core/ipc/adapters.hpp, Z-179 item 4): the provider the pipeline reads them through, the layers the
// model applies adapters to, what is refused before anything is loaded, and the receipt's account of each adapter. The family's transformer is a
// miniature header and the adapter files carry real factor bytes (adapter_fixture.hpp), so nothing here needs a model or an adapter on disk. The
// engine's door over these functions is ipc_engine_test's, and the files of the library itself are adapter_library_test's.
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "adapter_fixture.hpp"
#include "ipc_rig.hpp"
#include "zethus/core/ipc/adapters.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;
using namespace zt::adapter_fixture;

namespace {

constexpr const char* kFamily = "ltx25_distilled";

LoraSpec adapter(std::string name, double strength, const std::filesystem::path& path, std::uint32_t rank = 0, double alpha = 0.0) {
  LoraSpec spec;
  spec.name = std::move(name);
  spec.strength = strength;
  spec.path = path_to_utf8(path);
  spec.rank = rank;
  spec.alpha = alpha;
  return spec;
}

bool same_bytes(std::span<const std::byte> view, const std::vector<std::uint8_t>& want) {
  return view.size() == want.size() && std::memcmp(view.data(), want.data(), want.size()) == 0;
}

bool contains(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

}  // namespace

ZT_TEST(ipc_adapters, the_provider_hands_the_pipeline_the_stacks_factors_in_the_cores_own_type) {
  const std::vector<LoraSpec> job{adapter("one.safetensors", 0.5, adapter_one()), adapter("two.safetensors", -0.75, adapter_two())};
  Result<std::unique_ptr<StackAdapterProvider>> opened = open_job_adapters(kFamily, family_root(), job, nullptr);
  ZT_REQUIRE_OK(opened);
  const StackAdapterProvider& provider = *opened.value();

  const std::vector<ltx25::LowRankFactors> q = provider.layers("transformer_blocks.0.attn1.to_q");
  ZT_REQUIRE_EQ(q.size(), std::size_t{2});  // both adapters, in the job's order
  ZT_CHECK_EQ(q[0].rank, 2u);
  ZT_CHECK_EQ(q[0].in_features, 4u);
  ZT_CHECK_EQ(q[0].out_features, 8u);
  ZT_CHECK(q[0].storage == DType::F32);
  ZT_CHECK_EQ(q[0].factor, 0.5);
  ZT_CHECK(same_bytes(q[0].a, as_f32(matrix(2, 4, 1))));
  ZT_CHECK(same_bytes(q[0].b, as_f32(matrix(8, 2, 2))));
  ZT_CHECK_EQ(q[1].rank, 1u);
  ZT_CHECK_EQ(q[1].factor, -0.75);
  ZT_CHECK(same_bytes(q[1].a, as_f32(matrix(1, 4, 7))));

  const std::vector<ltx25::LowRankFactors> out = provider.layers("transformer_blocks.0.attn1.to_out.0");
  ZT_REQUIRE_EQ(out.size(), std::size_t{1});
  ZT_CHECK(out[0].storage == DType::BF16);
  ZT_CHECK_EQ(out[0].factor, 1.0);  // 0.5 x (alpha 6 / rank 3)

  ZT_CHECK(provider.layers("transformer_blocks.0.attn1.to_k").empty());
  ZT_CHECK(provider.layers("no.such.layer").empty());
  ZT_CHECK_EQ(provider.stack().outcomes().size(), std::size_t{2});
}

ZT_TEST(ipc_adapters, the_layers_the_model_applies_adapters_to_are_the_joint_models_and_sorted) {
  const std::vector<std::string>& layers = ltx25_adapter_layers();
  // 48 blocks of (12 video + 12 audio + 10 cross) linear layers, and 8 head layers and 6 cross head layers on each stream
  ZT_CHECK_EQ(layers.size(), std::size_t{48 * (12 + 12 + 10) + 2 * (8 + 6)});
  ZT_CHECK(std::is_sorted(layers.begin(), layers.end()));
  const auto has = [&](const char* name) { return std::binary_search(layers.begin(), layers.end(), std::string(name)); };
  ZT_CHECK(has("transformer_blocks.0.attn1.to_q"));
  ZT_CHECK(has("transformer_blocks.47.audio_attn1.to_out.0"));
  ZT_CHECK(has("transformer_blocks.12.audio_to_video_attn.to_k"));
  ZT_CHECK(!has("transformer_blocks.48.attn1.to_q"));  // the model has blocks 0 to 47
  ZT_CHECK(!has("scale_shift_table"));
}

ZT_TEST(ipc_adapters, a_descriptor_without_a_file_and_a_layer_the_model_lacks_each_refuse_the_job) {
  // a name with no resolved path: the core does not guess at the store
  LoraSpec named;
  named.name = "style.safetensors";
  named.strength = 0.8;
  Result<std::unique_ptr<StackAdapterProvider>> no_path = open_job_adapters(kFamily, family_root(), {adapter("one.safetensors", 1.0, adapter_one()), named}, nullptr);
  ZT_CHECK_ERR_MSG(no_path, Errc::InvalidArgument, "adapter 2");
  ZT_CHECK_ERR_MSG(no_path, Errc::InvalidArgument, "no path arrived");

  // a layer the checkpoint has and the model does not (block 48 of 48): bound to the checkpoint, refused for the model
  Result<std::unique_ptr<StackAdapterProvider>> beyond = open_job_adapters(kFamily, family_root(), {adapter("block_48.safetensors", 1.0, adapter_block_48())}, nullptr);
  ZT_CHECK_ERR_MSG(beyond, Errc::Unsupported, "adapter 1 (block_48.safetensors)");
  ZT_CHECK_ERR_MSG(beyond, Errc::Unsupported, "transformer_blocks.48.attn1.to_q");
  ZT_CHECK_ERR_MSG(beyond, Errc::Unsupported, "does not apply adapters to");

  // a family whose adapter naming is not ported
  ZT_CHECK_ERR_MSG(open_job_adapters("no_such_family", family_root(), {adapter("one.safetensors", 1.0, adapter_one())}, nullptr), Errc::InvalidArgument, "no_such_family");

  // no adapters at all is an empty stack
  Result<std::unique_ptr<StackAdapterProvider>> none = open_job_adapters(kFamily, family_root(), {}, nullptr);
  ZT_REQUIRE_OK(none);
  ZT_CHECK(none.value()->stack().outcomes().empty());
}

ZT_TEST(ipc_adapters, the_receipt_says_what_each_adapter_held_and_what_became_of_it) {
  // two adapters, the second at strength 0: opened, judged and bound like the first, and contributing nothing
  const std::vector<LoraSpec> job{adapter("one.safetensors", 0.5, adapter_one(), 3, 0.0), adapter("two.safetensors", 0.0, adapter_two())};
  Result<std::unique_ptr<StackAdapterProvider>> opened = open_job_adapters(kFamily, family_root(), job, nullptr);
  ZT_REQUIRE_OK(opened);

  json::Writer w(false);
  w.begin_object();
  write_family_adapters(w, job, &opened.value()->stack());
  write_loras_applied(w, job, &opened.value()->stack());
  w.end_object();
  Result<json::Value> parsed = json::parse(w.str());
  ZT_REQUIRE_OK(parsed);
  const json::Value& receipt = parsed.value();

  const json::Value* adapters = receipt.find("adapters");
  ZT_REQUIRE(adapters != nullptr && adapters->is_array());
  ZT_REQUIRE_EQ(adapters->as_array().size(), std::size_t{2});
  const json::Value& first = adapters->as_array()[0];
  ZT_CHECK_EQ(zt::rig::string_at(first, {"name"}), std::string("one.safetensors"));
  ZT_CHECK(first.find("strength")->as_number().f64 == 0.5);
  ZT_CHECK(first.find("rank")->as_number().u64 == 3u);     // the descriptor as it arrived
  ZT_CHECK(first.find("alpha")->as_number().f64 == 0.0);   // not declared, as it arrived
  ZT_CHECK(first.find("applied")->as_bool());
  ZT_CHECK(first.find("modules")->as_number().u64 == 3u);          // to_q, to_out, and the text path's module
  ZT_CHECK(first.find("applied_modules")->as_number().u64 == 2u);
  ZT_CHECK(first.find("skipped_modules")->as_number().u64 == 1u);  // the text path, left out as the reference leaves it
  ZT_CHECK(first.find("rank_min")->as_number().u64 == 2u);
  ZT_CHECK(first.find("rank_max")->as_number().u64 == 3u);
  ZT_REQUIRE(first.find("file_alpha") != nullptr);
  ZT_CHECK(first.find("file_alpha")->as_number().f64 == 6.0);
  ZT_CHECK(first.find("note") == nullptr);

  const json::Value& second = adapters->as_array()[1];
  ZT_CHECK(!second.find("applied")->as_bool());
  ZT_CHECK(second.find("applied_modules")->as_number().u64 == 0u);
  ZT_CHECK(second.find("file_alpha") == nullptr);  // that file states none
  ZT_REQUIRE(second.find("note") != nullptr);
  ZT_CHECK(contains(second.find("note")->as_string(), "strength 0"));

  // loras_applied is the gateway receipt's own type, and holds the adapter that rode beside the layers
  const json::Value* applied = receipt.find("loras_applied");
  ZT_REQUIRE(applied != nullptr && applied->is_array());
  ZT_REQUIRE_EQ(applied->as_array().size(), std::size_t{1});
  ZT_CHECK_EQ(zt::rig::string_at(applied->as_array()[0], {"name"}), std::string("one.safetensors"));
  ZT_CHECK(applied->as_array()[0].find("strength")->as_number().f64 == 0.5);
  ZT_CHECK_EQ(applied_adapters(opened.value()->stack()), std::size_t{1});
}

ZT_TEST(ipc_adapters, a_job_without_adapters_has_an_empty_account_and_a_descriptor_alone_is_echoed_as_not_applied) {
  json::Writer none(false);
  none.begin_object();
  write_family_adapters(none, {}, nullptr);
  write_loras_applied(none, {}, nullptr);
  none.end_object();
  Result<json::Value> parsed = json::parse(none.str());
  ZT_REQUIRE_OK(parsed);
  ZT_REQUIRE(parsed.value().find("adapters") != nullptr && parsed.value().find("adapters")->as_array().empty());
  ZT_REQUIRE(parsed.value().find("loras_applied") != nullptr && parsed.value().find("loras_applied")->as_array().empty());

  // descriptors with no stack (a job that never got as far as opening them): echoed, applied false, none in loras_applied
  const std::vector<LoraSpec> job{adapter("x.safetensors", 1.0, adapter_one(), 16, 8.0)};
  json::Writer echoed(false);
  echoed.begin_object();
  write_family_adapters(echoed, job, nullptr);
  write_loras_applied(echoed, job, nullptr);
  echoed.end_object();
  Result<json::Value> echo = json::parse(echoed.str());
  ZT_REQUIRE_OK(echo);
  const json::Value& entry = echo.value().find("adapters")->as_array()[0];
  ZT_CHECK(!entry.find("applied")->as_bool());
  ZT_CHECK(entry.find("rank")->as_number().u64 == 16u);
  ZT_CHECK(entry.find("alpha")->as_number().f64 == 8.0);
  ZT_CHECK(entry.find("modules") == nullptr);
  ZT_CHECK(echo.value().find("loras_applied")->as_array().empty());
}

ZT_TEST(ipc_adapters, krea2_adapter_layers_include_text_fusion_blocks_and_stay_sorted) {
  const std::vector<std::string>& layers = dit2d_adapter_layers("krea2_turbo");
  ZT_CHECK(std::is_sorted(layers.begin(), layers.end()));
  ZT_CHECK(std::binary_search(layers.begin(), layers.end(), "blocks.0.attn.wq"));
  ZT_CHECK(std::binary_search(layers.begin(), layers.end(), "txtfusion.layerwise_blocks.0.attn.gate"));
  ZT_CHECK(std::binary_search(layers.begin(), layers.end(), "txtfusion.layerwise_blocks.1.mlp.down"));
  ZT_CHECK(std::binary_search(layers.begin(), layers.end(), "txtfusion.refiner_blocks.0.attn.wq"));
  ZT_CHECK(std::binary_search(layers.begin(), layers.end(), "txtfusion.refiner_blocks.1.mlp.up"));
}
