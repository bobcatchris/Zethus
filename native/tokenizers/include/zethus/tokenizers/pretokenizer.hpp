// The Qwen2 / Qwen3 Split pre-tokenizer (Z-839 Step 1b). HF config: Split(pattern=Regex(...),
// behavior=Isolated, invert=false) followed by ByteLevel. This reproduces the regex on NFC-normalized
// unicode, returning the isolated pieces (still in unicode space; ByteLevel maps them afterwards).
//
// marks_in_word=false (Qwen3-VL):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// marks_in_word=true (Qwen3.5): the letter run also absorbs combining marks and the punctuation run
// excludes them:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// The alternatives are tried in order at each position, leftmost match wins. \p{N} is a SINGLE digit
// (the Qwen2 change from GPT-2's {1,3}).
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace zethus::tokenizers {

std::vector<std::u32string> split_qwen(std::u32string_view text, bool marks_in_word = false);

}  // namespace zethus::tokenizers