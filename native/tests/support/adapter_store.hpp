// Where the library's adapter (LoRA) files are and how a test finds one: shared by every test that reads the official adapters, so that
// "where do the loras live" has one answer. The store is never committed; a case that needs a file it does not find skips itself.
//
// The files are the two official ones of the native LTX family and the official one of the H3 family. They carry no personal content and are what
// a user is told to download, so a test may name them; the library's other files are the owner's and no test names them.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "zethus/models/manifest.hpp"
#include "zethus/runtime/paths.hpp"
#include "zt_test.hpp"

namespace zt::adapters {

inline constexpr const char* kLtxDistilledLora = "ltx-2.3-22b-distilled-lora-384.safetensors";
inline constexpr const char* kLtxControlLora = "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors";
inline constexpr const char* kH3FastLora = "minimax_h3_fl2va_pdd_8step_lora_bf16.safetensors";

// ZETHUS_LORAS_DIR when it is set, else loras beside the checkpoints, else the repository's own ckpts/loras. The adapters are not always under the
// checkpoint root: a checkpoint root of another install's ckpts leaves its loras one level up, and the repository reaches them through a
// ckpts/loras junction.
inline std::filesystem::path store() {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates;
  if (const char* env = std::getenv("ZETHUS_LORAS_DIR"); env != nullptr && *env != '\0') candidates.push_back(zethus::path_from_utf8(env));
  candidates.push_back(zethus::models::checkpoint_root(ZETHUS_REPO_ROOT_DIR) / "loras");
  candidates.push_back(fs::path(ZETHUS_REPO_ROOT_DIR) / "ckpts" / "loras");
  std::error_code ec;
  for (const fs::path& candidate : candidates) {
    if (fs::is_directory(candidate, ec)) return candidate;
  }
  return candidates.front();
}

// Every .safetensors file under the store, sorted.
inline std::vector<std::filesystem::path> adapter_files() {
  namespace fs = std::filesystem;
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

// The first file called `name` anywhere under the store, or a skip of the calling case.
inline std::filesystem::path need(const std::string& name) {
  for (const std::filesystem::path& file : adapter_files()) {
    if (file.filename() == name) return file;
  }
  ZT_SKIP("'" + name + "' is not under " + zethus::path_to_utf8(store()) + " (set ZETHUS_LORAS_DIR)");
}

}  // namespace zt::adapters
