// The GPT-2 / Qwen ByteLevel mapping (Z-839 Step 1b). HF's ByteLevel pre-tokenizer represents each byte
// of a piece's UTF-8 as a printable unicode char so the BPE vocab (which lives in that space) can match
// it. The map is fixed: bytes 33-126, 161-172, 174-255 map to themselves; the rest map to 256+n in byte
// order. This is the same table HF tokenizers and GPT-2 use.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace zethus::tokenizers {

char32_t byte_to_char(unsigned char b);
unsigned char char_to_byte(char32_t c);

// A unicode piece -> its UTF-8 bytes -> the byte-level unicode space (one char per byte).
std::u32string to_byte_level(std::u32string_view text);

// Byte-level unicode space -> UTF-8 byte string.
std::string from_byte_level(std::u32string_view text);


}  // namespace zethus::tokenizers