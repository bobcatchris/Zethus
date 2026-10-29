#include "zethus/models/key_rules.hpp"

#include <utility>

namespace zethus::models {

namespace {

bool starts_with(std::string_view s, std::string_view p) noexcept {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with(std::string_view s, std::string_view p) noexcept {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// Replaces every non-overlapping occurrence, scanning left to right and never rescanning the text
// that was just inserted. An empty `what` changes nothing (no rule uses one).
std::string replace_all(std::string_view text, std::string_view what, std::string_view with) {
  if (what.empty()) return std::string(text);
  std::string out;
  out.reserve(text.size());
  std::size_t pos = 0;
  for (;;) {
    const std::size_t hit = text.find(what, pos);
    if (hit == std::string_view::npos) {
      out.append(text.substr(pos));
      return out;
    }
    out.append(text.substr(pos, hit - pos));
    out.append(with);
    pos = hit + what.size();
  }
}

constexpr std::string_view kVaeOwnPrefixes[] = {"encoder.", "decoder.", "per_channel_statistics."};
constexpr std::string_view kStats = "per_channel_statistics.";

}  // namespace

bool Matcher::matches(std::string_view key) const noexcept {
  return starts_with(key, prefix) && ends_with(key, suffix);
}

std::string strip_vocoder_prefix(std::string_view key) {
  constexpr std::string_view p = "vocoder.";
  if (starts_with(key, p)) key.remove_prefix(p.size());
  return std::string(key);
}

std::string strip_model_prefix(std::string_view key) {
  for (;;) {
    if (starts_with(key, "model.")) {
      key.remove_prefix(6);
    } else if (starts_with(key, "velocity_model.")) {
      key.remove_prefix(15);
    } else {
      return std::string(key);
    }
  }
}

SdOps& SdOps::with_matching(std::string prefix, std::string suffix) {
  matchers_.push_back({std::move(prefix), std::move(suffix)});
  return *this;
}

SdOps& SdOps::with_replacement(std::string content, std::string replacement) {
  replacements_.push_back({std::move(content), std::move(replacement)});
  return *this;
}

SdOps& SdOps::with_rewrite(KeyRewrite rewrite, const char* rewrite_name, std::string key_prefix,
                           std::string key_suffix) {
  rewrites_.push_back({{std::move(key_prefix), std::move(key_suffix)}, rewrite, rewrite_name});
  return *this;
}

std::optional<std::string> SdOps::apply_to_key(std::string_view key) const {
  bool valid = false;
  for (const Matcher& m : matchers_) {
    if (m.matches(key)) {
      valid = true;
      break;
    }
  }
  if (!valid) return std::nullopt;

  std::string out(key);
  for (const Replacement& r : replacements_) {
    if (!r.content.empty() && out.find(r.content) != std::string::npos) {
      out = replace_all(out, r.content, r.replacement);
    }
  }
  return out;
}

std::string SdOps::apply_rewrites(std::string_view key) const {
  for (const KeyRewriteOp& op : rewrites_) {
    if (op.matcher.matches(key)) return op.rewrite(key);
  }
  return std::string(key);
}

KeyRule KeyRule::identity(std::string name) {
  KeyRule r;
  r.kind_ = Kind::Identity;
  r.name_ = std::move(name);
  return r;
}

KeyRule KeyRule::sd_ops(SdOps ops) {
  KeyRule r;
  r.kind_ = Kind::SdOps;
  r.name_ = ops.name();
  r.ops_ = std::move(ops);
  return r;
}

KeyRule KeyRule::vae_split(std::string name, std::string prefix) {
  KeyRule r;
  r.kind_ = Kind::VaeSplit;
  r.name_ = std::move(name);
  r.vae_prefix_ = std::move(prefix);
  return r;
}

KeyRule KeyRule::function(std::string name, FileRule apply) {
  KeyRule r;
  r.kind_ = Kind::Function;
  r.name_ = std::move(name);
  r.function_ = apply;
  return r;
}

MappedNames map_names(const KeyRule& rule, std::span<const std::string_view> names) {
  MappedNames out;
  out.mappings.reserve(names.size());

  switch (rule.kind()) {
    case KeyRule::Kind::Identity: {
      for (std::uint32_t i = 0; i < names.size(); ++i) out.mappings.push_back({i, std::string(names[i])});
      break;
    }

    case KeyRule::Kind::SdOps: {
      const SdOps& ops = *rule.ops();
      std::vector<std::string> stripped;
      stripped.reserve(names.size());
      bool any_match = false;
      for (std::string_view n : names) {
        stripped.push_back(strip_model_prefix(n));
        if (!any_match && ops.apply_to_key(stripped.back()).has_value()) any_match = true;
      }
      if (!any_match) {
        // The file is not in the layout the rule describes; the reference then takes every tensor as
        // it is, with the wrapper prefixes removed.
        out.passthrough = true;
        for (std::uint32_t i = 0; i < stripped.size(); ++i) out.mappings.push_back({i, std::move(stripped[i])});
        break;
      }
      for (std::uint32_t i = 0; i < stripped.size(); ++i) {
        const std::optional<std::string> renamed = ops.apply_to_key(stripped[i]);
        if (!renamed) {
          ++out.skipped;
          continue;
        }
        out.mappings.push_back({i, ops.apply_rewrites(*renamed)});
      }
      break;
    }

    case KeyRule::Kind::VaeSplit: {
      const std::string& prefix = rule.vae_prefix();
      for (std::uint32_t i = 0; i < names.size(); ++i) {
        std::string key = strip_model_prefix(names[i]);
        if (starts_with(key, prefix)) {
          key.erase(0, prefix.size());
        } else {
          bool own = false;
          for (std::string_view p : kVaeOwnPrefixes) own = own || starts_with(key, p);
          if (!own) {
            ++out.skipped;
            continue;
          }
        }
        if (starts_with(key, kStats)) {
          const std::string suffix = key.substr(kStats.size());
          out.mappings.push_back({i, "encoder.per_channel_statistics." + suffix});
          out.mappings.push_back({i, "decoder.per_channel_statistics." + suffix});
        } else {
          out.mappings.push_back({i, std::move(key)});
        }
      }
      break;
    }

    case KeyRule::Kind::Function: {
      // The function is the reference's own preprocessing and sees the names exactly as the file stores them.
      if (rule.file_rule() != nullptr) out = rule.file_rule()(names);
      break;
    }
  }
  return out;
}

}  // namespace zethus::models
