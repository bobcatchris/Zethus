// The adapter reader (models/adapter_file.hpp, Z-179) over the adapter files of the library itself: everything under the loras folder
// (ZETHUS_LORAS_DIR, else <checkpoints>/loras, else ckpts/loras), never committed. It reads headers and a few scalar tensors only, so a
// 7.6 GB adapter costs what its header costs.
//
// Every case skips itself when the store or a file it needs is absent, and the binary then exits 77 so CTest reports it as skipped. The
// expected values were read independently of this code, with struct and json, from the official adapter files of the two native families
// (they carry no personal content and are what a user is told to download), so they would catch the reader and the files disagreeing.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/models/adapter_binding.hpp"
#include "zethus/models/adapter_file.hpp"
#include "zethus/models/adapter_stack.hpp"
#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::models;

namespace {

namespace fs = std::filesystem;

// ZETHUS_LORAS_DIR when it is set, else loras beside the checkpoints, else the repository's own ckpts/loras. The adapters are not always
// under the checkpoint root: a checkpoint root of another install's ckpts leaves its loras one level up, and the repository reaches them
// through a ckpts/loras junction.
fs::path store() {
  std::vector<fs::path> candidates;
  if (const char* env = std::getenv("ZETHUS_LORAS_DIR"); env != nullptr && *env != '\0') candidates.push_back(path_from_utf8(env));
  candidates.push_back(checkpoint_root(ZETHUS_REPO_ROOT_DIR) / "loras");
  candidates.push_back(fs::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "loras");
  std::error_code ec;
  for (const fs::path& candidate : candidates) {
    if (fs::is_directory(candidate, ec)) return candidate;
  }
  return candidates.front();
}

std::vector<fs::path> adapter_files() {
  std::vector<fs::path> files;
  std::error_code ec;
  if (!fs::is_directory(store(), ec)) return files;
  for (fs::recursive_directory_iterator it(store(), fs::directory_options::follow_directory_symlink, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code kind;
    if (it->is_regular_file(kind) && it->path().extension() == ".safetensors") files.push_back(it->path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

// The first file called `name` anywhere under the store, or a skip.
fs::path need(const std::string& name) {
  for (const fs::path& file : adapter_files()) {
    if (file.filename() == name) return file;
  }
  ZT_SKIP("'" + name + "' is not under " + path_to_utf8(store()) + " (set ZETHUS_LORAS_DIR)");
}

bool contains_text(const std::string& text, std::string_view part) { return text.find(part) != std::string::npos; }

AdapterFileInfo inspect(const fs::path& path) {
  Result<AdapterFileInfo> info = inspect_adapter_file(path);
  ZT_REQUIRE_OK(info);
  return std::move(info).value();
}

const std::string* metadata_of(const AdapterFileInfo& info, const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.first == key) return &entry.second;
  }
  return nullptr;
}

}  // namespace

ZT_TEST(adapter_library, every_adapter_file_of_the_library_inspects_and_the_native_families_ones_are_usable) {
  const std::vector<fs::path> files = adapter_files();
  if (files.empty()) ZT_SKIP("no adapter files under " + path_to_utf8(store()) + " (set ZETHUS_LORAS_DIR)");

  std::map<std::string, std::size_t> per_folder;
  std::map<std::string, std::size_t> flagged_per_folder;
  for (const fs::path& file : files) {
    const std::string folder = path_to_utf8(*file.lexically_relative(store()).begin());
    ++per_folder[folder];
    const Result<AdapterFileInfo> info = inspect_adapter_file(file);
    if (!info) {
      zt::record_failure(__FILE__, __LINE__, "'" + path_to_utf8(file.filename()) + "' does not inspect: " + info.error().message);
      continue;
    }
    if (!info->problems.empty()) ++flagged_per_folder[folder];
    // The two native families are the ones this build will apply adapters to; a file of theirs the reader cannot describe whole is a
    // finding, not a skip.
    if ((folder == "ltx2" || folder == "minimax_h3") && !info->problems.empty()) {
      zt::record_failure(__FILE__, __LINE__, "'" + path_to_utf8(file.filename()) + "' has problems: " + info->problems.front());
    }
    if (info->modules.empty() && info->problems.empty()) {
      zt::record_failure(__FILE__, __LINE__, "'" + path_to_utf8(file.filename()) + "' has neither modules nor a problem");
    }
  }
  for (const auto& [folder, count] : per_folder) {
    std::printf("    [adapters] %-12s %3zu files, %3zu the reader flags\n", folder.c_str(), count, flagged_per_folder[folder]);
  }
}

ZT_TEST(adapter_library, the_official_ltx_distilled_adapter_has_five_ranks_and_folds_its_alpha_in) {
  const AdapterFileInfo info = inspect(need("ltx-2.3-22b-distilled-lora-384.safetensors"));
  ZT_CHECK(info.problems.empty());
  ZT_CHECK_EQ(info.modules.size(), std::size_t{1660});
  ZT_CHECK_EQ(info.max_rank, 384u);
  ZT_CHECK_EQ(info.min_rank, 32u);
  ZT_CHECK(info.variable_rank);
  ZT_CHECK(info.factor_names == AdapterFactorNames::LoraAB);
  ZT_CHECK(info.module_spelling == AdapterModuleSpelling::Dotted);
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{0});
  ZT_CHECK(!info.alpha.has_value());
  ZT_CHECK_EQ(info.weight_deltas, std::size_t{0});
  // The metadata says what the trainer was told; it is reported, and nothing here reads it as the scale.
  const std::string* alpha = metadata_of(info, "lora_alpha");
  const std::string* rank = metadata_of(info, "lora_rank");
  ZT_REQUIRE(alpha != nullptr && rank != nullptr);
  ZT_CHECK_EQ(*alpha, "384");
  ZT_CHECK_EQ(*rank, "384");
  // The names are the checkpoint's own module names under the container prefix.
  const auto first = std::find_if(info.modules.begin(), info.modules.end(),
                                  [](const AdapterModuleInfo& m) { return m.name == "diffusion_model.transformer_blocks.0.attn1.to_q"; });
  ZT_REQUIRE(first != info.modules.end());
  ZT_CHECK_EQ(first->in_features, std::uint64_t{4096});
  ZT_CHECK_EQ(first->out_features, std::uint64_t{4096});
  ZT_CHECK(first->dtype == DType::BF16);

  ZT_CHECK(check_adapter_file(info, 384).empty());
  ZT_CHECK(contains_text(check_adapter_file(info, 32), "largest rank is 384"));
}

ZT_TEST(adapter_library, an_official_ltx_control_adapter_has_one_rank) {
  const AdapterFileInfo info = inspect(need("ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"));
  ZT_CHECK(info.problems.empty());
  ZT_CHECK_EQ(info.modules.size(), std::size_t{480});
  ZT_CHECK_EQ(info.max_rank, 64u);
  ZT_CHECK(!info.variable_rank);
  ZT_CHECK(check_adapter_file(info, 64).empty());
  ZT_CHECK(!check_adapter_file(info, 32).empty());
}

ZT_TEST(adapter_library, the_ltx_adapters_of_the_library_bind_to_the_native_ltx_checkpoint) {
  // The checkpoint side is the header of the file the engine runs (the int8 ConvRot transformer), read through its key rule: 1660 linear
  // layers, 1344 of them int8 and 316 bf16, and the norms and projections beside them.
  Result<std::vector<FamilyModule>> modules = family_adapter_modules("ltx25_distilled", checkpoint_root(ZETHUS_REPO_ROOT_DIR));
  if (!modules && modules.error().code == Errc::NotFound) ZT_SKIP(modules.error().message);
  ZT_REQUIRE_OK(modules);
  std::size_t linear = 0;
  for (const FamilyModule& m : modules.value()) {
    if (m.weight_dims.size() == 2) ++linear;
  }
  ZT_CHECK_EQ(linear, std::size_t{1660});

  // The official adapters bind whole, with nothing skipped: their names are the checkpoint's own and their shapes are its shapes.
  for (const char* name : {"ltx-2.3-22b-distilled-lora-384.safetensors", "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"}) {
    const AdapterFileInfo info = inspect(need(name));
    Result<AdapterBinding> binding = bind_adapter(info, "ltx25_distilled", modules.value());
    ZT_REQUIRE_OK(binding);
    ZT_CHECK_EQ(binding.value().bound, info.modules.size() + info.deltas.size());
    ZT_CHECK_EQ(binding.value().skipped + binding.value().missing + binding.value().mismatched, std::size_t{0});
    ZT_CHECK(check_adapter_binding(binding.value()).empty());
  }

  // Every adapter of the LTX folder, as a tally (the library changes as files are added, so only the official two are asserted): how many
  // bind whole, how many bind once the text path is skipped, and how many the reference loader would refuse, with the first reason.
  std::size_t files = 0;
  std::size_t whole = 0;
  std::size_t whole_after_skipping = 0;
  std::vector<std::string> refused;
  for (const fs::path& file : adapter_files()) {
    if (path_to_utf8(*file.lexically_relative(store()).begin()) != "ltx2") continue;
    ++files;
    const Result<AdapterFileInfo> info = inspect_adapter_file(file);
    if (!info) {
      zt::record_failure(__FILE__, __LINE__, "'" + path_to_utf8(file.filename()) + "' does not inspect: " + info.error().message);
      continue;
    }
    Result<AdapterBinding> binding = bind_adapter(*info, "ltx25_distilled", modules.value());
    ZT_REQUIRE_OK(binding);
    if (check_adapter_binding(binding.value()).empty()) {
      ++(binding.value().skipped == 0 ? whole : whole_after_skipping);
    } else {
      refused.push_back(check_adapter_binding(binding.value()));
    }
  }
  std::printf("    [binding] ltx2: %zu files, %zu bind whole, %zu bind once the text path is skipped, %zu are refused\n", files, whole,
              whole_after_skipping, refused.size());
  for (std::size_t i = 0; i < refused.size(); ++i) std::printf("    [binding]   refused %zu: %.230s\n", i + 1, refused[i].c_str());
}

ZT_TEST(adapter_library, the_official_ltx_adapters_open_as_a_stack_whose_views_are_the_files_own_bytes) {
  // What the engine hands the model for a job that stacks the two official adapters: every one of the 1660 linear layers carries the
  // distilled adapter at the rank its module has, and the 480 layers the control adapter addresses carry it as a second branch. The
  // factors are views of the mapped files (7 GB and 1 GB), so opening the stack costs the headers and nothing is read until a layer is.
  const fs::path root = checkpoint_root(ZETHUS_REPO_ROOT_DIR);
  const fs::path distilled = need("ltx-2.3-22b-distilled-lora-384.safetensors");
  const fs::path control = need("ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors");
  const AdapterFileInfo distilled_info = inspect(distilled);

  AdapterRequest first;
  first.name = "distilled";
  first.path = distilled;
  first.strength = 0.6;
  first.declared_rank = 384;
  AdapterRequest second;
  second.name = "control";
  second.path = control;
  second.strength = 1.0;
  second.declared_rank = 64;
  Result<AdapterStack> opened = AdapterStack::open("ltx25_distilled", root, std::vector<AdapterRequest>{first, second});
  if (!opened && opened.error().code == Errc::NotFound) ZT_SKIP(opened.error().message);
  ZT_REQUIRE_OK(opened);
  const AdapterStack& stack = opened.value();

  ZT_REQUIRE_EQ(stack.outcomes().size(), std::size_t{2});
  ZT_CHECK_EQ(stack.outcomes()[0].modules, std::size_t{1660});
  ZT_CHECK_EQ(stack.outcomes()[0].applied, std::size_t{1660});
  ZT_CHECK_EQ(stack.outcomes()[0].skipped, std::size_t{0});
  ZT_CHECK_EQ(stack.outcomes()[0].max_rank, 384u);
  ZT_CHECK(!stack.outcomes()[0].alpha.has_value());
  ZT_CHECK_EQ(stack.outcomes()[1].modules, std::size_t{480});
  ZT_CHECK_EQ(stack.outcomes()[1].applied, std::size_t{480});
  ZT_CHECK_EQ(stack.outcomes()[1].max_rank, 64u);
  ZT_CHECK_EQ(stack.modules().size(), std::size_t{1660});

  // Every layer carries the distilled adapter first, at strength x 1 (the file states no alpha), at its module's rank and shape, in the
  // file's own type; the control adapter follows on the layers it addresses.
  std::size_t with_control = 0;
  std::size_t touched = 0;
  std::size_t checked = 0;
  for (const AdapterModuleInfo& module : distilled_info.modules) {
    const std::string layer = module.name.substr(std::string_view("diffusion_model.").size());
    const std::span<const AdapterFactors> factors = stack.layers(layer);
    if (factors.empty()) {
      zt::record_failure(__FILE__, __LINE__, "the layer '" + layer + "' carries no adapter");
      continue;
    }
    const AdapterFactors& f = factors.front();
    const std::size_t width = f.storage == DType::F32 ? 4 : 2;
    if (f.rank != module.rank || f.in_features != module.in_features || f.out_features != module.out_features || f.factor != 0.6 ||
        f.storage != module.dtype || f.a.size() != std::size_t{f.rank} * f.in_features * width ||
        f.b.size() != std::size_t{f.out_features} * f.rank * width) {
      zt::record_failure(__FILE__, __LINE__, "the layer '" + layer + "' carries factors that are not the file's");
      continue;
    }
    if (factors.size() == 2) {
      ++with_control;
      if (factors[1].factor != 1.0 || factors[1].rank != 64) zt::record_failure(__FILE__, __LINE__, "the layer '" + layer + "' carries a wrong control branch");
    } else if (factors.size() != 1) {
      zt::record_failure(__FILE__, __LINE__, "the layer '" + layer + "' carries " + std::to_string(factors.size()) + " branches");
    }
    // a sample of the views is read, which a stale or short mapping would not survive
    if (++checked % 37 == 0) {
      touched += std::to_integer<unsigned>(f.a.front()) + std::to_integer<unsigned>(f.a.back()) + std::to_integer<unsigned>(f.b.front()) +
                 std::to_integer<unsigned>(f.b.back());
    }
  }
  ZT_CHECK_EQ(with_control, std::size_t{480});
  ZT_CHECK(touched < 0xFFFFFFFFu);
}

ZT_TEST(adapter_library, the_official_h3_distillation_adapter_is_named_the_way_a_diffusers_export_names_it) {
  const AdapterFileInfo info = inspect(need("minimax_h3_fl2va_pdd_8step_lora_bf16.safetensors"));
  ZT_CHECK(info.problems.empty());
  ZT_CHECK_EQ(info.modules.size(), std::size_t{362});
  ZT_CHECK_EQ(info.max_rank, 64u);
  ZT_CHECK(!info.variable_rank);
  ZT_CHECK(info.factor_names == AdapterFactorNames::DownUp);
  ZT_CHECK(info.module_spelling == AdapterModuleSpelling::Dotted);
  ZT_CHECK_EQ(info.alpha_tensors, std::size_t{0});
  const std::string* alpha = metadata_of(info, "lora_alpha");
  ZT_REQUIRE(alpha != nullptr);
  ZT_CHECK_EQ(*alpha, "64.0");
  // q, k and v are separate modules here; the checkpoint they are for fuses them into attn.qkv_proj, which is the loader's step to make.
  const auto has = [&info](const std::string& name) {
    return std::any_of(info.modules.begin(), info.modules.end(), [&name](const AdapterModuleInfo& m) { return m.name == name; });
  };
  ZT_CHECK(has("transformer_blocks.0.attn.to_q"));
  ZT_CHECK(has("transformer_blocks.0.attn.to_k"));
  ZT_CHECK(has("transformer_blocks.0.attn.to_v"));
  ZT_CHECK(has("transformer_blocks.0.adaln_proj.linear"));
}
