// The adapters of one job opened against a family (models/adapter_stack.hpp, Z-179 item 4): what the model is handed for each of its layers, and
// each way a job's adapters are refused. The family's transformer is a miniature header the test writes at the path the real one has under a
// checkpoint root, and the adapter files are written with real factor bytes (the views the stack hands out are compared with what was written),
// so nothing depends on a model or an adapter being on disk. The library's own files are bound against the real checkpoint by
// adapter_library_test, and the engine's route over this stack by ipc_engine_test.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "adapter_fixture.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

constexpr const char* kFamily = "ltx25_distilled";

using namespace zt::adapter_fixture;

AdapterRequest request(std::string name, const std::filesystem::path& path, double strength = 1.0, std::uint32_t rank = 0, double alpha = 0.0) {
  AdapterRequest r;
  r.name = std::move(name);
  r.path = path;
  r.strength = strength;
  r.declared_rank = rank;
  r.alpha = alpha;
  return r;
}

Result<AdapterStack> open_stack(const std::vector<AdapterRequest>& requests, const AdapterDeclaration* declared = nullptr, std::string_view family = kFamily) {
  return AdapterStack::open(family, family_root(), requests, declared);
}

bool same_bytes(std::span<const std::byte> view, const std::vector<std::uint8_t>& want) {
  return view.size() == want.size() && std::memcmp(view.data(), want.data(), want.size()) == 0;
}

// The refusal says every one of `parts`; a miss reports the message so a wrong sentence is read, not guessed at.
void expect_refused(Result<AdapterStack> opened, Errc code, std::initializer_list<std::string_view> parts) {
  if (opened) {
    zt::record_failure(__FILE__, __LINE__, "expected a refusal, got a stack");
    return;
  }
  if (opened.error().code != code) {
    zt::record_failure(__FILE__, __LINE__, strf("expected error %s, got %s: %s", errc_name(code), errc_name(opened.error().code), opened.error().message.c_str()));
  }
  for (const std::string_view part : parts) {
    if (opened.error().message.find(part) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, strf("expected '%.*s' in: %s", static_cast<int>(part.size()), part.data(), opened.error().message.c_str()));
    }
  }
}

}  // namespace

ZT_TEST(adapter_stack, an_adapter_opens_against_the_family_and_hands_out_its_factors_by_layer) {
  Result<AdapterStack> opened = open_stack({request("one", adapter_one(), 0.5)});
  ZT_REQUIRE_OK(opened);
  const AdapterStack& stack = opened.value();

  const std::span<const AdapterFactors> q = stack.layers("transformer_blocks.0.attn1.to_q");
  ZT_REQUIRE_EQ(q.size(), std::size_t{1});
  ZT_CHECK_EQ(q[0].rank, 2u);
  ZT_CHECK_EQ(q[0].in_features, 4u);
  ZT_CHECK_EQ(q[0].out_features, 8u);
  ZT_CHECK(q[0].storage == DType::F32);
  ZT_CHECK_EQ(q[0].factor, 0.5);  // strength 0.5 x scale 1 (no alpha stated for this module)
  ZT_CHECK(same_bytes(q[0].a, as_f32(matrix(2, 4, 1))));
  ZT_CHECK(same_bytes(q[0].b, as_f32(matrix(8, 2, 2))));

  const std::span<const AdapterFactors> out = stack.layers("transformer_blocks.0.attn1.to_out.0");
  ZT_REQUIRE_EQ(out.size(), std::size_t{1});
  ZT_CHECK_EQ(out[0].rank, 3u);
  ZT_CHECK_EQ(out[0].in_features, 8u);
  ZT_CHECK_EQ(out[0].out_features, 4u);
  ZT_CHECK(out[0].storage == DType::BF16);
  ZT_CHECK_EQ(out[0].factor, 1.0);  // 0.5 x (alpha 6 / rank 3)
  ZT_CHECK(same_bytes(out[0].a, as_bf16(matrix(3, 8, 3))));
  ZT_CHECK(same_bytes(out[0].b, as_bf16(matrix(4, 3, 4))));

  // a layer no adapter addresses, a layer the family does not have, and the layers that carry adapters, by name
  ZT_CHECK(stack.layers("transformer_blocks.0.attn1.to_k").empty());
  ZT_CHECK(stack.layers("transformer_blocks.1.attn1.to_q").empty());
  ZT_CHECK(stack.layers("no.such.layer").empty());
  const std::vector<std::string> modules = stack.modules();
  ZT_REQUIRE_EQ(modules.size(), std::size_t{2});
  ZT_CHECK_EQ(modules[0], "transformer_blocks.0.attn1.to_out.0");
  ZT_CHECK_EQ(modules[1], "transformer_blocks.0.attn1.to_q");

  // what became of the adapter: three modules, two applied, the text path left out and named
  ZT_REQUIRE_EQ(stack.outcomes().size(), std::size_t{1});
  const AdapterOutcome& outcome = stack.outcomes()[0];
  ZT_CHECK_EQ(outcome.name, "one");
  ZT_CHECK_EQ(outcome.strength, 0.5);
  ZT_CHECK_EQ(outcome.modules, std::size_t{3});
  ZT_CHECK_EQ(outcome.applied, std::size_t{2});
  ZT_CHECK_EQ(outcome.skipped, std::size_t{1});
  ZT_REQUIRE_EQ(outcome.skipped_modules.size(), std::size_t{1});
  ZT_CHECK_EQ(outcome.skipped_modules[0], "diffusion_model.text_embedding_projection.aggregate_embed");
  ZT_CHECK_EQ(outcome.min_rank, 2u);
  ZT_CHECK_EQ(outcome.max_rank, 3u);
  ZT_REQUIRE(outcome.alpha.has_value());
  ZT_CHECK_EQ(*outcome.alpha, 6.0);
  ZT_CHECK(!outcome.header_alpha.has_value());
  ZT_CHECK(!outcome.zero_strength);
  ZT_CHECK(outcome.file_bytes > 0);
}

ZT_TEST(adapter_stack, adapters_stack_on_one_layer_in_the_order_of_the_job) {
  const std::filesystem::path one = adapter_one();
  const std::filesystem::path two = adapter_two();
  {
    Result<AdapterStack> opened = open_stack({request("one", one, 1.0), request("two", two, -0.75)});
    ZT_REQUIRE_OK(opened);
    const std::span<const AdapterFactors> q = opened.value().layers("transformer_blocks.0.attn1.to_q");
    ZT_REQUIRE_EQ(q.size(), std::size_t{2});
    ZT_CHECK_EQ(q[0].rank, 2u);
    ZT_CHECK_EQ(q[0].factor, 1.0);
    ZT_CHECK_EQ(q[1].rank, 1u);
    ZT_CHECK_EQ(q[1].factor, -0.75);
    ZT_CHECK(same_bytes(q[1].a, as_f32(matrix(1, 4, 7))));  // the lora_down / lora_up spelling reads the same way
    ZT_CHECK(same_bytes(q[1].b, as_f32(matrix(8, 1, 8))));
    ZT_REQUIRE_EQ(opened.value().outcomes().size(), std::size_t{2});
    ZT_CHECK_EQ(opened.value().outcomes()[1].name, "two");
    ZT_CHECK_EQ(opened.value().outcomes()[1].skipped, std::size_t{0});
    // the second adapter has no alpha at all
    ZT_CHECK(!opened.value().outcomes()[1].alpha.has_value());
    ZT_CHECK_EQ(opened.value().layers("transformer_blocks.0.attn1.to_out.0").size(), std::size_t{1});
  }
  {
    Result<AdapterStack> opened = open_stack({request("two", two, -0.75), request("one", one, 1.0)});
    ZT_REQUIRE_OK(opened);
    const std::span<const AdapterFactors> q = opened.value().layers("transformer_blocks.0.attn1.to_q");
    ZT_REQUIRE_EQ(q.size(), std::size_t{2});
    ZT_CHECK_EQ(q[0].rank, 1u);
    ZT_CHECK_EQ(q[1].rank, 2u);
  }
  {  // the same file twice is two adapters
    Result<AdapterStack> opened = open_stack({request("one", one, 1.0), request("again", one, 0.25)});
    ZT_REQUIRE_OK(opened);
    const std::span<const AdapterFactors> q = opened.value().layers("transformer_blocks.0.attn1.to_q");
    ZT_REQUIRE_EQ(q.size(), std::size_t{2});
    ZT_CHECK_EQ(q[0].factor, 1.0);
    ZT_CHECK_EQ(q[1].factor, 0.25);
  }
}

ZT_TEST(adapter_stack, an_adapter_of_strength_zero_is_checked_and_bound_but_contributes_nothing) {
  Result<AdapterStack> opened = open_stack({request("one", adapter_one(), 0.0), request("two", adapter_two(), 1.0)});
  ZT_REQUIRE_OK(opened);
  const AdapterStack& stack = opened.value();
  ZT_CHECK(stack.layers("transformer_blocks.0.attn1.to_out.0").empty());
  ZT_REQUIRE_EQ(stack.layers("transformer_blocks.0.attn1.to_q").size(), std::size_t{1});
  ZT_CHECK_EQ(stack.layers("transformer_blocks.0.attn1.to_q")[0].rank, 1u);
  ZT_REQUIRE_EQ(stack.outcomes().size(), std::size_t{2});
  ZT_CHECK(stack.outcomes()[0].zero_strength);
  ZT_CHECK_EQ(stack.outcomes()[0].modules, std::size_t{3});
  ZT_CHECK_EQ(stack.outcomes()[0].applied, std::size_t{0});
  ZT_CHECK_EQ(stack.outcomes()[0].skipped, std::size_t{1});
  ZT_CHECK_EQ(stack.outcomes()[1].applied, std::size_t{1});

  // a refused adapter is refused at strength 0 as well: what the job names must fit the model whether or not it is turned up
  const std::filesystem::path foreign = write_safetensors(zt::scratch_dir() / "stack_adapters" / "foreign_zero.safetensors",
                                                          {f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_A.weight", {2, 4}, 1),
                                                           f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_B.weight", {8, 2}, 2)});
  expect_refused(open_stack({request("foreign", foreign, 0.0)}), Errc::InvalidArgument, {"adapter 1 (foreign)", "transformer_blocks.7.attn1.to_q"});
}

ZT_TEST(adapter_stack, an_empty_job_is_an_empty_stack_and_a_family_without_ported_naming_is_refused) {
  Result<AdapterStack> empty = open_stack({});
  ZT_REQUIRE_OK(empty);
  ZT_CHECK(empty.value().outcomes().empty());
  ZT_CHECK(empty.value().modules().empty());
  ZT_CHECK(empty.value().layers("transformer_blocks.0.attn1.to_q").empty());

  expect_refused(open_stack({request("one", adapter_one())}, nullptr, "h3_fl2va"), Errc::Unsupported, {"h3_fl2va", "is not ported yet"});
  expect_refused(open_stack({request("one", adapter_one())}, nullptr, "no_such_family"), Errc::Unsupported, {"no_such_family"});
  // the older spelling of the family is the same family
  ZT_CHECK(static_cast<bool>(open_stack({request("one", adapter_one())}, nullptr, "ltx2_5_distilled")));
  // a checkpoint root with no transformer in it
  expect_refused(AdapterStack::open(kFamily, zt::scratch_dir() / "stack_no_root", std::vector<AdapterRequest>{request("one", adapter_one())}), Errc::NotFound,
                 {"ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"});
}

ZT_TEST(adapter_stack, every_refusal_names_the_adapter_and_what_is_wrong_with_it) {
  const std::filesystem::path one = adapter_one();
  const std::filesystem::path dir = zt::scratch_dir() / "stack_adapters";
  const auto qa = [](std::vector<std::uint64_t> shape, int seed = 1) { return f32(std::string(kQ) + ".lora_A.weight", std::move(shape), seed); };
  const auto qb = [](std::vector<std::uint64_t> shape, int seed = 2) { return f32(std::string(kQ) + ".lora_B.weight", std::move(shape), seed); };

  // a file that is not there, named by the job's own name
  expect_refused(open_stack({request("one", one), request("gone", dir / "not_there.safetensors")}), Errc::NotFound, {"adapter 2 (gone)", "not_there.safetensors"});

  // a descriptor that declares another rank than the file's largest
  expect_refused(open_stack({request("one", one, 1.0, 5)}), Errc::InvalidArgument, {"adapter 1 (one)", "the descriptor says rank 5", "largest rank is 3"});
  ZT_CHECK(static_cast<bool>(open_stack({request("one", one, 1.0, 3)})));

  // a module the model does not have, and one whose factors do not fit the layer
  expect_refused(open_stack({request("a", write_safetensors(dir / "block_seven.safetensors",
                                                      {f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_A.weight", {2, 4}, 1),
                                                       f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_B.weight", {8, 2}, 2)}))}),
                 Errc::InvalidArgument, {"adapter 1 (a)", "is not one of the model's modules"});
  expect_refused(open_stack({request("wide", write_safetensors(dir / "wide.safetensors", {qa({2, 5}), qb({8, 2})}))}), Errc::InvalidArgument,
                 {"adapter 1 (wide)", "take 5 inputs", "give 8 outputs"});

  // a whole-tensor delta beside the factors, for a layer that has the tensor
  expect_refused(open_stack({request("delta", write_safetensors(dir / "delta.safetensors",
                                                          {qa({2, 4}), qb({8, 2}), f32(std::string(kQ) + ".diff", {8, 4}, 3)}))}),
                 Errc::Unsupported, {"adapter 1 (delta)", "weight delta", "transformer", "to_q", "int8"});
  expect_refused(open_stack({request("bias", write_safetensors(dir / "bias.safetensors", {qa({2, 4}), qb({8, 2}), bf16(std::string(kQ) + ".diff_b", {8}, 3)}))}),
                 Errc::Unsupported, {"adapter 1 (bias)", "bias delta", ".diff_b"});

  // the two factors of a module in different types
  expect_refused(open_stack({request("mixed", write_safetensors(dir / "mixed.safetensors", {qa({2, 4}), bf16(std::string(kQ) + ".lora_B.weight", {8, 2}, 2)}))}),
                 Errc::Unsupported, {"adapter 1 (mixed)", "A is stored as F32 and B as BF16"});

  // two spellings of one module address one layer
  expect_refused(open_stack({request("twice", write_safetensors(dir / "twice.safetensors",
                                                          {qa({2, 4}), qb({8, 2}), f32("model." + std::string(kQ) + ".lora_A.weight", {2, 4}, 1),
                                                           f32("model." + std::string(kQ) + ".lora_B.weight", {8, 2}, 2)}))}),
                 Errc::InvalidArgument, {"adapter 1 (twice)", "address the layer 'transformer_blocks.0.attn1.to_q'"});

  // a file that is not an adapter at all, named by its file when the job gave no name
  expect_refused(open_stack({request("", write_safetensors(dir / "plain.safetensors", {f32("some.weight", {2, 2}, 1)}))}), Errc::InvalidArgument,
                 {"adapter 1 (plain.safetensors)"});

  // the second adapter is the one named when the first is fine
  expect_refused(open_stack({request("one", one), request("second", write_safetensors(dir / "block_seven_b.safetensors",
                                                                                 {f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_A.weight", {2, 4}, 1),
                                                                                  f32("diffusion_model.transformer_blocks.7.attn1.to_q.lora_B.weight", {8, 2}, 2)}))}),
                 Errc::InvalidArgument, {"adapter 2 (second)"});
}

ZT_TEST(adapter_stack, the_families_declaration_judges_the_measured_rank_and_the_strength) {
  const std::filesystem::path one = adapter_one();  // largest rank 3
  AdapterDeclaration declared;
  declared.family = kFamily;
  declared.lora_compatible = true;
  declared.supported_ranks = {8, 16};
  expect_refused(open_stack({request("one", one)}, &declared), Errc::InvalidArgument, {"adapter 1 (one)", "rank 3", "(8, 16)"});
  declared.supported_ranks = {3};
  ZT_CHECK(static_cast<bool>(open_stack({request("one", one, 2.0)}, &declared)));
  expect_refused(open_stack({request("one", one, 2.5)}, &declared), Errc::InvalidArgument, {"adapter 1 (one)", "strength 2.5"});
  declared.supported_ranks.clear();  // any rank
  ZT_CHECK(static_cast<bool>(open_stack({request("one", one)}, &declared)));
}

ZT_TEST(adapter_stack, an_alpha_the_descriptor_declares_replaces_the_files_own) {
  const std::filesystem::path one = adapter_one();  // to_q at rank 2 with no alpha, to_out at rank 3 with an alpha of 6
  Result<AdapterStack> opened = open_stack({request("one", one, 0.5, 0, 12.0)});
  ZT_REQUIRE_OK(opened);
  const AdapterStack& stack = opened.value();
  ZT_REQUIRE_EQ(stack.layers("transformer_blocks.0.attn1.to_q").size(), std::size_t{1});
  ZT_REQUIRE_EQ(stack.layers("transformer_blocks.0.attn1.to_out.0").size(), std::size_t{1});
  ZT_CHECK_EQ(stack.layers("transformer_blocks.0.attn1.to_q")[0].factor, 3.0);       // 0.5 x 12 / 2
  ZT_CHECK_EQ(stack.layers("transformer_blocks.0.attn1.to_out.0")[0].factor, 2.0);   // 0.5 x 12 / 3: the file's own alpha of 6 is replaced
  ZT_CHECK_EQ(stack.outcomes()[0].declared_alpha, 12.0);
  ZT_REQUIRE(stack.outcomes()[0].alpha.has_value());
  ZT_CHECK_EQ(*stack.outcomes()[0].alpha, 6.0);  // and what the file states is still reported as it is

  // 0 is "not declared"; a negative or non-finite alpha is refused, and so is one beyond what the family's declaration allows
  ZT_CHECK_EQ(open_stack({request("one", one, 0.5, 0, 0.0)}).value().layers("transformer_blocks.0.attn1.to_out.0")[0].factor, 1.0);
  expect_refused(open_stack({request("one", one, 1.0, 0, -1.0)}), Errc::InvalidArgument, {"adapter 1 (one)", "alpha"});
  expect_refused(open_stack({request("one", one, 1.0, 0, std::numeric_limits<double>::quiet_NaN())}), Errc::InvalidArgument, {"adapter 1 (one)", "alpha"});
  AdapterDeclaration declared;
  declared.family = kFamily;
  declared.lora_compatible = true;
  expect_refused(open_stack({request("one", one, 1.0, 0, 2000.0)}, &declared), Errc::InvalidArgument, {"adapter 1 (one)", "alpha", "1024"});
  ZT_CHECK(static_cast<bool>(open_stack({request("one", one, 1.0, 0, 1024.0)}, &declared)));
}

ZT_TEST(adapter_stack, a_layer_the_model_cannot_apply_an_adapter_to_refuses_the_whole_adapter) {
  const std::vector<AdapterRequest> job{request("one", adapter_one())};  // addresses to_q and to_out, and the text path (left out)
  const std::vector<std::string> both = {"transformer_blocks.0.attn1.to_out.0", "transformer_blocks.0.attn1.to_q"};  // sorted, as the model lists them
  ZT_CHECK(static_cast<bool>(AdapterStack::open(kFamily, family_root(), job, nullptr, both)));
  const std::vector<std::string> only_q = {"transformer_blocks.0.attn1.to_q"};
  expect_refused(AdapterStack::open(kFamily, family_root(), job, nullptr, only_q), Errc::Unsupported,
                 {"adapter 1 (one)", "transformer_blocks.0.attn1.to_out.0", "does not apply adapters to"});
  // an empty list is "no restriction", not "nothing is reachable"
  ZT_CHECK(static_cast<bool>(AdapterStack::open(kFamily, family_root(), job, nullptr, {})));
}

ZT_TEST(adapter_stack, the_views_stay_valid_while_the_stack_moves) {
  Result<AdapterStack> opened = open_stack({request("one", adapter_one(), 1.0), request("two", adapter_two(), 1.0)});
  ZT_REQUIRE_OK(opened);
  AdapterStack moved = std::move(opened).value();
  const std::span<const AdapterFactors> q = moved.layers("transformer_blocks.0.attn1.to_q");
  ZT_REQUIRE_EQ(q.size(), std::size_t{2});
  ZT_CHECK(same_bytes(q[0].a, as_f32(matrix(2, 4, 1))));
  ZT_CHECK(same_bytes(q[1].b, as_f32(matrix(8, 1, 8))));
  AdapterStack again = std::move(moved);
  const std::span<const AdapterFactors> q2 = again.layers("transformer_blocks.0.attn1.to_q");
  ZT_REQUIRE_EQ(q2.size(), std::size_t{2});
  ZT_CHECK(same_bytes(q2[0].b, as_f32(matrix(8, 2, 2))));
  ZT_CHECK_EQ(again.outcomes().size(), std::size_t{2});
}
