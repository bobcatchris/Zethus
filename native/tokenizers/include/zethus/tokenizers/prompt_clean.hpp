// The Wan 2.2 raw-prompt preprocessing (Z-842 increment 2a), native. The gateway's hybrid staging
// preprocesses every Wan prompt with the chain
//   regex.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text))).strip()).strip()
// (backend/app/engine/engine_bridge.py _native_wan22_prestage) before the UMT5 tokenizer sees it.
// This reproduces that chain bit-for-bit for the clean subset: ftfy.fix_text's segmentation, fixer
// loop and every default fixer (unescape_html, c1 controls, ligatures, character width, curly
// quotes, line breaks, surrogates, terminal escapes, control characters, NFC), then the stdlib
// html.unescape pair, the Python-whitespace collapse and the two strips.
//
// The one thing this does not port is ftfy.fix_encoding, the mojibake repair: wherever the fixer
// loop would call it, the cleaner applies the same guard fix_encoding itself applies first
// (possible_encoding(text, "ascii") or not is_bad(text) -> identity) and refuses instead. A prompt
// that is not all-ASCII and that the badness heuristic flags is rejected with Errc::Unsupported, so
// the native route never emits token IDs the reference would have produced differently.
#pragma once

#include <string>
#include <string_view>

#include "zethus/runtime/result.hpp"

namespace zethus::tokenizers {

// The full Wan staging text chain: UTF-8 in, UTF-8 out. Refuses Errc::Unsupported when
// ftfy.fix_encoding would have repaired the text as mojibake.
Result<std::string> clean_wan_prompt(std::string_view utf8);

// ftfy.badness.is_bad: true when the BADNESS_RE alternatives match anywhere. Exposed for the tests
// that replay the generated corpus (native/tests/data/prompt_clean_badness.json).
bool mojibake_suspected(std::string_view utf8);

}  // namespace zethus::tokenizers
