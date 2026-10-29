// Checkpoint tensor-name rules: how the names stored in a safetensors file map onto the names a
// model's parameters have.
//
// These are ports of the reference loader's rules, kept byte-for-byte equivalent so a native load
// binds exactly the tensors the reference load binds. Four things are ported:
//
//   SdOps              the reference "state dict ops": an ordered list of key matchers (prefix and
//                      suffix), key replacements and key-rewriting operations.
//   strip_model_prefix a wrapper prefix ("model." / "velocity_model.") some exporters add, removed
//                      from the front as many times as it repeats.
//   VAE splitting      a combined encoder/decoder file whose per-channel statistics belong to both.
//   FileRule           a rule written as a function over every name of the file, for a reference loader
//                      that decides per file and not per key (the MiniMax H3 loaders: a root that is
//                      renamed or removed depending on which keys the file holds, statistics that are
//                      dropped by name). The function is a direct port of the reference's own and is
//                      not preceded by the wrapper-prefix strip above.
//
// Quirks that are kept on purpose because the reference files rely on them:
//   * A key is accepted when it satisfies ANY matcher. With no matcher at all nothing is accepted
//     (the reference uses any() over an empty list), so a rule set without matchers maps nothing.
//   * Replacements run in the order they were added, each on the result of the previous one, and
//     each replaces every occurrence in the key, not only a prefix.
//   * The first key-rewriting operation whose matcher fits the (already replaced) key is applied.
//   * If no key in a file satisfies the rule set at all, the file is assumed to be in the model's own
//     naming already and every tensor passes through unchanged (wrapper prefixes still stripped).
//     The native binding reports that case as `passthrough` so it is never silent.
//
// What is not ported: operations that change tensor values (the reference's fp8 down-cast rule set).
// A rule that needs one is not representable here, so it cannot be mistaken for a supported one.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace zethus::models {

struct Matcher {
  std::string prefix;
  std::string suffix;
  bool matches(std::string_view key) const noexcept;
};

struct Replacement {
  std::string content;
  std::string replacement;
};

// A rewrite of the key only; the tensor bytes are never touched.
using KeyRewrite = std::string (*)(std::string_view key);

struct KeyRewriteOp {
  Matcher matcher;
  KeyRewrite rewrite;
  const char* name;
};

// The reference's removeprefix("vocoder.") (a single removal).
std::string strip_vocoder_prefix(std::string_view key);

// Removes leading "model." / "velocity_model." for as long as either is present.
std::string strip_model_prefix(std::string_view key);

class SdOps {
 public:
  explicit SdOps(std::string name) : name_(std::move(name)) {}

  SdOps& with_matching(std::string prefix = {}, std::string suffix = {});
  SdOps& with_replacement(std::string content, std::string replacement);
  SdOps& with_rewrite(KeyRewrite rewrite, const char* rewrite_name, std::string key_prefix = {},
                      std::string key_suffix = {});

  const std::string& name() const noexcept { return name_; }
  const std::vector<Matcher>& matchers() const noexcept { return matchers_; }
  const std::vector<Replacement>& replacements() const noexcept { return replacements_; }
  const std::vector<KeyRewriteOp>& rewrites() const noexcept { return rewrites_; }

  // nullopt when no matcher accepts the key. Otherwise the key with every replacement applied in order.
  std::optional<std::string> apply_to_key(std::string_view key) const;

  // The key after the first matching rewrite operation, or the key itself when none matches.
  std::string apply_rewrites(std::string_view key) const;

 private:
  std::string name_;
  std::vector<Matcher> matchers_;
  std::vector<Replacement> replacements_;
  std::vector<KeyRewriteOp> rewrites_;
};

// One source tensor reaching one target name. A source can reach several targets (the VAE statistics).
struct NameMapping {
  std::uint32_t source;  // index into the names that were passed in
  std::string target;
};

struct MappedNames {
  std::vector<NameMapping> mappings;  // in source order, then target order
  std::uint32_t skipped = 0;          // sources the rule does not claim
  bool passthrough = false;           // the "already in the model's own naming" fallback was taken
};

// A rule written as a function over every name of the file. It returns the whole mapping, so it can decide
// from the file (which keys it holds) as well as from one key; `skipped` counts the names it drops and
// `passthrough` stays false unless the function itself takes a fallback and says so.
using FileRule = MappedNames (*)(std::span<const std::string_view> names);

// A named way to turn the names in one file into the names a component expects.
class KeyRule {
 public:
  enum class Kind { Identity, SdOps, VaeSplit, Function };

  static KeyRule identity(std::string name);
  static KeyRule sd_ops(SdOps ops);
  // prefix is the component prefix of the combined file ("vae." or "audio_vae.").
  static KeyRule vae_split(std::string name, std::string prefix);
  static KeyRule function(std::string name, FileRule apply);

  Kind kind() const noexcept { return kind_; }
  const std::string& name() const noexcept { return name_; }
  const std::string& vae_prefix() const noexcept { return vae_prefix_; }
  const SdOps* ops() const noexcept { return ops_ ? &*ops_ : nullptr; }
  FileRule file_rule() const noexcept { return function_; }

 private:
  Kind kind_{Kind::Identity};
  std::string name_;
  std::string vae_prefix_;
  std::optional<SdOps> ops_;
  FileRule function_ = nullptr;
};

// Applies the rule to every name. The names are the keys exactly as stored in the file.
MappedNames map_names(const KeyRule& rule, std::span<const std::string_view> names);

}  // namespace zethus::models
