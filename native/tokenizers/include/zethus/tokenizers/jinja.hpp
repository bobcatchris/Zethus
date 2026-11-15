// The native chat-template renderer (Z-840 Step 1b.4). A from-scratch C++20 Jinja-subset interpreter
// that reproduces HF apply_chat_template's rendered prompt bit-for-bit, so the engine formats prompts
// without Python. The rendered string is then encoded by the existing native Tokenizer.
//
// HF compiles templates with ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True), a
// tojson filter overridden to json.dumps(ensure_ascii=False), and raise_exception/strftime_now globals.
// This engine matches that whitespace control and those globals. Unsupported constructs refuse with
// Errc::Unsupported rather than emit a wrong prompt.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>

#include "zethus/formats/json.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::tokenizers {

class ChatTemplate {
 public:
  ChatTemplate();
  ~ChatTemplate();
  ChatTemplate(const ChatTemplate&);
  ChatTemplate& operator=(const ChatTemplate&);
  ChatTemplate(ChatTemplate&&) noexcept;
  ChatTemplate& operator=(ChatTemplate&&) noexcept;

  static Result<ChatTemplate> from_string(std::string_view template_text);
  // Accepts chat_template.jinja (raw template), chat_template.json ({"chat_template": "..."}), or
  // tokenizer_config.json (an embedded "chat_template" string).
  static Result<ChatTemplate> from_file(const std::filesystem::path& path);

  // messages: a JSON array of {role, content, ...} objects. context: a JSON object of the extra
  // variables HF injects (bos_token, eos_token, add_generation_prompt, tools, enable_thinking, ...).
  // Returns the rendered prompt string.
  Result<std::string> render(const json::Value& messages, const json::Value& context) const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

}  // namespace zethus::tokenizers