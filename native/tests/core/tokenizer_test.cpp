// The native tokenizer (Z-839 Step 1b). Two layers:
//   * pure-host unit cases that always run (the ByteLevel map, the Qwen Split scanner on both regex
//     variants, the Gemma literal Split, the BPE merge loop and byte_fallback/fuse_unk on tiny vocabs,
//     a synthetic Gemma Replace/Split/TemplateProcessing pipeline, and the loader's refusals) — no
//     checkpoint needed;
//   * hf_parity, which reads the committed golden (native/tests/data/tokenizer_parity.json, written by
//     tools/ops/gen_tokenizer_parity.py from HF tokenizers) and the real tokenizer.json files under
//     ckpts/, encodes natively, and holds every token ID bit-for-bit. Skipped (exit 77) without the files.
// Nothing here touches a GPU.

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "zethus/formats/json.hpp"
#include "zethus/tokenizers/bpe.hpp"
#include "zethus/tokenizers/byte_level.hpp"
#include "zethus/tokenizers/jinja.hpp"
#include "zethus/tokenizers/pretokenizer.hpp"
#include "zethus/tokenizers/prompt_clean.hpp"
#include "zethus/tokenizers/tokenizer.hpp"
#include "zethus/tokenizers/unicode.hpp"
#include "zethus/tokenizers/unigram.hpp"
#include "zt_test.hpp"

namespace fs = std::filesystem;
namespace tk = zethus::tokenizers;
namespace j = zethus::json;
using zethus::Errc;

namespace {

fs::path repo_file(const char* relative) { return fs::path(ZETHUS_REPO_ROOT_DIR) / relative; }

fs::path ckpts_root() {
  const char* env = std::getenv("ZETHUS_CKPTS_DIR");
  if (env != nullptr && *env != '\0') return fs::path(env);
  return repo_file("ckpts");
}

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_text(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
}

// A JSON string literal (with its quotes) for a vocab piece written straight into a fixture.
std::string json_string(std::string_view s) {
  std::string out = "\"";
  for (const char ch : s) {
    if (ch == '"' || ch == '\\') out.push_back('\\');
    out.push_back(ch);
  }
  return out + "\"";
}

std::int64_t num_i64(const j::Number& n) {
  if (n.fits_u64) return static_cast<std::int64_t>(n.u64);
  return static_cast<std::int64_t>(n.f64);
}

// Split (NFC first, as the pipeline does) then ByteLevel, joined with '|' for a readable comparison.
std::string split_join(std::u32string_view text, bool marks_in_word) {
  const auto nfc = tk::unicode::normalize_nfc(text);
  std::u32string out;
  const auto pieces = tk::split_qwen(nfc, marks_in_word);
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (i) out += U'|';
    out += tk::to_byte_level(pieces[i]);
  }
  return tk::unicode::encode_utf8(out);
}

std::string u8(std::u32string_view cps) { return tk::unicode::encode_utf8(cps); }

std::string ids_str(const std::vector<std::int64_t>& ids) {
  std::string s;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) s += ",";
    s += std::to_string(ids[i]);
  }
  return s;
}

std::string clean_ok(std::string_view raw) {
  auto cleaned = tk::clean_wan_prompt(raw);
  ZT_REQUIRE_OK(cleaned);
  return *cleaned;
}

}  // namespace

// ------------------------------------------------------------------ prompt cleaning (Z-842 increment 2a)

ZT_TEST(tokenizer, prompt_clean_fixers) {
  // clean_wan_prompt replays the gateway's Wan staging line (engine_bridge._native_wan22_prestage):
  // the ftfy fix_text fixer subset, then the double stdlib HTML unescape, strip, and whitespace
  // collapse. Expected outputs verified against the reference chain on this interpreter.
  ZT_CHECK_EQ(clean_ok("P&amp;EACUTE;REZ &lt;hero&gt;"), u8(U"P\u00c9REZ <hero>"));
  ZT_CHECK_EQ(clean_ok("this&notin that &copy 2026"), u8(U"this\u00acin that \u00a9 2026"));
  ZT_CHECK_EQ(clean_ok("P&#62;&#x2019;s tale &#0; &#13;"), u8(U"P>'s tale \ufffd"));
  ZT_CHECK_EQ(clean_ok("\u201chere\u2019s \ufb02ubberi\ufb01c\u201d"), std::string("\"here's flubberific\""));
  ZT_CHECK_EQ(clean_ok("\uff2c\uff2f\uff35\uff24\u3000\uff2e\uff2f\uff29\uff33\uff25\uff33"), std::string("LOUD NOISES"));
  ZT_CHECK_EQ(clean_ok("a\r\nb\u2028c\u2029d"), std::string("a b c d"));
  ZT_CHECK_EQ(clean_ok("e\u0301xpression cafe\u0301 \ufb01n\ufb02"), u8(U"\u00e9xpression caf\u00e9 finfl"));
  // Built with an explicit length: both const char* and const char32_t* lose everything after an
  // embedded NUL when they decay into a (string)_view.
  const char32_t control_raw[] = U"keep this\u0000\u0008\u000b\u001c\u001f\u007f keep that\u206a\u206f\ufeff";
  ZT_CHECK_EQ(clean_ok(tk::unicode::encode_utf8(
                  std::u32string_view(control_raw, std::size(control_raw) - 1))),
              std::string("keep this keep that"));
  ZT_CHECK_EQ(clean_ok("\x1b[36;44mI'm blue\x1b[0m, da ba dee \x1b[0mda ba doo"),
               std::string("I'm blue, da ba dee da ba doo"));
  ZT_CHECK_EQ(clean_ok("  a  b\t c  "), std::string("a b c"));
  ZT_CHECK_EQ(clean_ok(""), std::string(""));
  // unescape_html "auto" is global across segments: the '<' in the first disables the ftfy HTML
  // unescape for every later segment too, while the double stdlib unescape still applies.
  ZT_CHECK_EQ(clean_ok("<b>bold</b> dream &amp; &copy; 2026 &lt;tag&gt;"),
              u8(U"<b>bold</b> dream & \u00a9 2026 <tag>"));
  ZT_CHECK_EQ(clean_ok("first <b>line</b>\nsecond &amp; line &quot;quoted&quot;"),
              std::string("first <b>line</b> second & line \"quoted\""));
}

ZT_TEST(tokenizer, prompt_clean_refusals) {
  // The honest fix_encoding boundary: mojibake the reference would repair through ftfy's fix_encoding
  // (and any C1 control, which BADNESS_RE matches standalone) refuses instead of being approximated.
  ZT_CHECK_ERR(tk::clean_wan_prompt("\u00c3\u00a9"), Errc::Unsupported);                 // Ã©
  ZT_CHECK_ERR(tk::clean_wan_prompt("\u00e2\u0153\u009d No problems"), Errc::Unsupported);  // âœ” No problems
  ZT_CHECK_ERR(tk::clean_wan_prompt("\u00c3\u00a9\u00c3\u00a8\u00c2"), Errc::Unsupported);  // Ã©Ã¨Â
  ZT_CHECK_ERR(tk::clean_wan_prompt("\u00e2\u20ac\u0153quoted\u00e2\u20ac\u009d"), Errc::Unsupported);
  ZT_CHECK_ERR(tk::clean_wan_prompt("voil\u00c3 le travail"), Errc::Unsupported);
  ZT_CHECK_ERR(tk::clean_wan_prompt("a\u0085b"), Errc::Unsupported);        // raw C1
  ZT_CHECK_ERR(tk::clean_wan_prompt("caf\u0085 latte"), Errc::Unsupported);
  ZT_CHECK_ERR(tk::clean_wan_prompt("&macr;\\_(\u00e3\u0083\u0084)_/&macr;"), Errc::Unsupported);
  ZT_CHECK_ERR(tk::clean_wan_prompt("\u0432\u0402\u2122 \u2014 \u0432\u0402\u044c"), Errc::Unsupported);
  ZT_CHECK_ERR(tk::clean_wan_prompt("\u00d8\u00a7\u00d9\u201e\u00d8\u00a7\u00d9\u2026 \u00d8\u00b4\u00d8"),
               Errc::Unsupported);
  // Clean text passes: accented prose, CJK, emoji, decomposed marks.
  ZT_CHECK(!tk::mojibake_suspected("caf\u00e9 na\u00efve r\u00e9sum\u00e9 \u2014 \u00e8\u00e9\u00ea"));
  ZT_CHECK(!tk::mojibake_suspected(u8(U"\u4e2d\u6587\U0001f600 \u65e5\u672c\u8a9e")));
  ZT_CHECK(!tk::mojibake_suspected("e\u0301xpression"));
  ZT_CHECK(!tk::mojibake_suspected("   \n\t "));
  // Refusal flags agree in both directions on the same inputs.
  ZT_CHECK(tk::mojibake_suspected("\u00c3\u00a9"));
  ZT_CHECK(tk::mojibake_suspected("a\u0085b"));
}

ZT_TEST(tokenizer, prompt_clean_badness_corpus) {
  // The committed corpus (tools/ops/gen_prompt_clean_tables.py, 12,113 cases) replayed through the
  // C++ matcher: every entry's expected is_bad must match mojibake_suspected exactly.
  const fs::path fixture_path = repo_file("native/tests/data/prompt_clean_badness.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("badness corpus absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);
  const j::Value* cases = parsed->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());
  int compared = 0;
  int ci = 0;
  for (const auto& c : cases->as_array()) {
    const j::Value* t = c.find("t");
    const j::Value* bad = c.find("bad");
    ZT_REQUIRE(t != nullptr && t->is_string());
    ZT_REQUIRE(bad != nullptr && bad->is_bool());
    if (tk::mojibake_suspected(t->as_string()) != bad->as_bool()) {
      ::zt::record_failure(__FILE__, __LINE__,
                           "badness corpus mismatch at " + std::to_string(ci) + ": " + t->as_string());
    }
    ++compared;
    ++ci;
  }
  ZT_REQUIRE(compared > 0);
  std::printf("[badness] %d corpus cases matched\n", compared);
}

ZT_TEST(tokenizer, wan22_inputs_parity) {
  // The staging-input golden (tools/ops/gen_wan22_inputs_parity.py): clean_wan_prompt must reproduce
  // the reference chain's cleaned strings and refusals; with umt5-xxl/tokenizer.json under ckpts/ the
  // staged token IDs and attention masks must also match bit-for-bit. The string half needs no
  // checkpoints and always runs; the IDs half is skipped without the tokenizer.
  const fs::path fixture_path = repo_file("native/tests/data/wan22_inputs_parity.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("wan22 parity fixture absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);
  const j::Value* cases = parsed->find("cases");
  ZT_REQUIRE(cases != nullptr && cases->is_array());

  const fs::path tok_path = ckpts_root() / "umt5-xxl" / "tokenizer.json";
  tk::Tokenizer tokenizer;
  bool have_tokenizer = false;
  if (fs::is_regular_file(tok_path)) {
    auto loaded = tk::Tokenizer::from_file(tok_path);
    ZT_REQUIRE_OK(loaded);
    tokenizer = std::move(*loaded);
    have_tokenizer = true;
  } else {
    std::printf("[wan22_inputs_parity] %s absent: comparing cleaned strings and refusals only\n",
                tok_path.string().c_str());
  }

  int compared_sides = 0;
  int compared_ids = 0;
  int ci = 0;
  for (const auto& c : cases->as_array()) {
    const j::Value* name = c.find("name");
    const j::Value* ptext = c.find("prompt_text");
    const j::Value* ntext = c.find("negative_text");
    const j::Value* sides[2] = {c.find("prompt"), c.find("negative")};
    const j::Value* texts[2] = {ptext, ntext};
    ZT_REQUIRE(name != nullptr && name->is_string());
    ZT_REQUIRE(ptext != nullptr && ptext->is_string() && ntext != nullptr && ntext->is_string());
    ZT_REQUIRE(sides[0] != nullptr && sides[0]->is_object());
    ZT_REQUIRE(sides[1] != nullptr && sides[1]->is_object());
    const std::string case_name = name->as_string();

    for (int s = 0; s < 2; ++s) {
      const j::Value* refuse = sides[s]->find("refuse");
      ZT_REQUIRE(refuse != nullptr && refuse->is_bool());
      const std::string label = case_name + (s == 0 ? ".prompt" : ".negative");
      auto cleaned = tk::clean_wan_prompt(texts[s]->as_string());
      if (refuse->as_bool()) {
        if (cleaned) {
          ::zt::record_failure(__FILE__, __LINE__,
                               label + ": expected a refusal, native cleaned to [" + *cleaned + "]");
          continue;
        }
        ++compared_sides;
        continue;
      }
      if (!cleaned) {
        ::zt::record_failure(__FILE__, __LINE__,
                             label + ": unexpected refusal: " + cleaned.error().message);
        continue;
      }
      const j::Value* want = sides[s]->find("cleaned");
      ZT_REQUIRE(want != nullptr && want->is_string());
      if (*cleaned != want->as_string()) {
        ::zt::record_failure(__FILE__, __LINE__, label + ": cleaned mismatch exp=[" + want->as_string() +
                                                      "] got=[" + *cleaned + "]");
        continue;
      }
      ++compared_sides;

      const j::Value* want_ids = sides[s]->find("ids");
      const j::Value* want_mask = sides[s]->find("mask");
      if (want_ids == nullptr) continue;  // golden generated without a tokenizer
      ZT_REQUIRE(want_ids->is_array() && want_mask != nullptr && want_mask->is_array());
      if (!have_tokenizer) continue;
      auto enc = tokenizer.encode(*cleaned, /*add_special_tokens=*/true);
      if (!enc) {
        ::zt::record_failure(__FILE__, __LINE__, label + ": encode error: " + enc.error().message);
        continue;
      }
      // HF truncation(max_length=512) truncates the content before the template tail is appended, so
      // an overlong input keeps the first 511 pieces plus the final special token (the golden's
      // truncated case ends with the template EOS at index 511). Mirrors run_wan22's raw path.
      std::size_t n = enc->ids.size();
      if (n > 512) {
        const std::int64_t tail = enc->ids.back();
        enc->ids.resize(511);
        enc->ids.push_back(tail);
        n = 512;
      }
      // ...and enable_padding(length=512, pad_id=0) pads, as the pipeline's normalize() does for the
      // unpadded ids the raw path stores.
      enc->ids.resize(512, 0);
      std::vector<std::uint8_t> mask(512, 0);
      for (std::size_t i = 0; i < n; ++i) mask[i] = 1;
      const auto& exp_ids = want_ids->as_array();
      const auto& exp_mask = want_mask->as_array();
      bool same = exp_ids.size() == enc->ids.size() && exp_mask.size() == mask.size();
      if (same) {
        for (std::size_t i = 0; i < enc->ids.size() && same; ++i) {
          if (!exp_ids[i].is_number() || enc->ids[i] != num_i64(exp_ids[i].as_number())) same = false;
        }
        for (std::size_t i = 0; i < mask.size() && same; ++i) {
          if (!exp_mask[i].is_number() || mask[i] != num_i64(exp_mask[i].as_number())) same = false;
        }
      }
      if (!same) {
        const auto head = [](const std::vector<std::int64_t>& v) {
          const std::size_t n = std::min<std::size_t>(8, v.size());
          return ids_str(std::vector<std::int64_t>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n)));
        };
        std::vector<std::int64_t> exp_head;
        for (std::size_t i = 0; i < exp_ids.size() && i < 8; ++i) {
          if (exp_ids[i].is_number()) exp_head.push_back(num_i64(exp_ids[i].as_number()));
        }
        ::zt::record_failure(__FILE__, __LINE__,
                             label + ": ids/mask mismatch: exp " + std::to_string(exp_ids.size()) + " ids, got " +
                                 std::to_string(enc->ids.size()) + "; exp head=[" + head(exp_head) +
                                 "] got head=[" + head(enc->ids) + "]");
        continue;
      }
      ++compared_ids;
    }
    ++ci;
  }
  ZT_REQUIRE(compared_sides > 0);
  if (!have_tokenizer) {
    std::printf("[wan22_inputs_parity] %d cleaned sides compared, IDs skipped (no tokenizer)\n", compared_sides);
    return;
  }
  std::printf("[wan22_inputs_parity] %d cleaned sides, %d id+mask sides compared bit-for-bit\n",
              compared_sides, compared_ids);
}

ZT_TEST(tokenizer, byte_level_map) {
  // The GPT-2 table: printable bytes map to themselves; the rest to 256+n in byte order. Compared as
  // uint32_t because std::cmp_equal (behind ZT_CHECK_EQ) does not accept char32_t.
  const auto b2c = [](unsigned char b) { return static_cast<std::uint32_t>(tk::byte_to_char(b)); };
  ZT_CHECK_EQ(b2c('!'), static_cast<std::uint32_t>(U'!'));
  ZT_CHECK_EQ(b2c(' '), static_cast<std::uint32_t>(U'\u0120'));  // Ġ
  ZT_CHECK_EQ(b2c(0), static_cast<std::uint32_t>(U'\u0100'));
  ZT_CHECK_EQ(b2c(0x81), static_cast<std::uint32_t>(U'\u0123'));  // ģ
  ZT_CHECK_EQ(b2c(0xCC), static_cast<std::uint32_t>(U'\u00CC'));  // Ì (direct)
  ZT_CHECK_EQ(b2c(0xA9), static_cast<std::uint32_t>(U'\u00A9'));  // © (direct)
  ZT_CHECK_EQ(u8(tk::to_byte_level(U" ")), u8(U"\u0120"));
  ZT_CHECK_EQ(u8(tk::to_byte_level(U"é")), u8(U"Ã©"));  // é -> 0xC3 0xA9
  ZT_CHECK_EQ(u8(tk::to_byte_level(U"\u0301")), u8(U"Ìģ"));  // combining acute -> 0xCC 0x81
}

ZT_TEST(tokenizer, split_qwen3vl) {
  // Verified against HF pre_tokenize_str (NFC then Split) on Qwen3-VL. marks_in_word=false.
  ZT_CHECK_EQ(split_join(U"Hello, world!", false), u8(U"Hello|,|Ġworld|!"));
  ZT_CHECK_EQ(split_join(U"don't stop", false), u8(U"don|'t|Ġstop"));
  ZT_CHECK_EQ(split_join(U"  trailing  ", false), u8(U"Ġ|Ġtrailing|ĠĠ"));
  ZT_CHECK_EQ(split_join(U"a1b22c333", false), u8(U"a|1|b|2|2|c|3|3|3"));
  ZT_CHECK_EQ(split_join(U"x  y\tz", false), u8(U"x|Ġ|Ġy|ĉz"));
  ZT_CHECK_EQ(split_join(U"  \n\n  ", false), u8(U"ĠĠĊĊ|ĠĠ"));
  ZT_CHECK_EQ(split_join(U"中文", false), u8(U"ä¸Ńæĸĩ"));
  // A non-composing mark is punctuation-side here: q | mark+r.
  ZT_CHECK_EQ(split_join(U"q\u0301r", false), u8(U"q|Ìģr"));
  ZT_CHECK_EQ(split_join(U"a\u0327b", false), u8(U"a|Ì§b"));
}

ZT_TEST(tokenizer, split_qwen35) {
  // Qwen3.5 absorbs combining marks into the letter run. marks_in_word=true.
  ZT_CHECK_EQ(split_join(U"Hello, world!", true), u8(U"Hello|,|Ġworld|!"));
  ZT_CHECK_EQ(split_join(U"q\u0301r", true), u8(U"qÌģr"));
  ZT_CHECK_EQ(split_join(U"a\u0327b", true), u8(U"aÌ§b"));
}

ZT_TEST(tokenizer, split_gemma) {
  // Gemma Split(String " ", MergedWithPrevious): each delimiter attaches to the preceding piece. After
  // the Replace normalizer there are no spaces left, so the whole string is one piece.
  auto join = [](std::u32string_view text, std::u32string_view pat) {
    std::u32string out;
    const auto pieces = tk::split_merged_with_previous(text, pat);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (i) out += U'|';
      out += pieces[i];
    }
    return tk::unicode::encode_utf8(out);
  };
  ZT_CHECK_EQ(join(U"a b c", U" "), u8(U"a |b |c"));
  ZT_CHECK_EQ(join(U"a  b", U" "), u8(U"a | |b"));
  ZT_CHECK_EQ(join(U"hello\u2581world", U" "), u8(U"hello\u2581world"));
  ZT_CHECK_EQ(join(U"abc", U" "), u8(U"abc"));
  ZT_CHECK_EQ(join(U"", U" "), std::string(""));
}

ZT_TEST(tokenizer, bpe_merge) {
  std::unordered_map<std::string, std::int64_t> vocab = {
      {"a", 0}, {"b", 1}, {"c", 2}, {"ab", 3}, {"bc", 4}, {"abc", 5}, {"aa", 6}};
  std::unordered_map<std::string, std::int64_t> merges;
  auto add_merge = [&](const std::string& a, const std::string& b, std::int64_t rank) {
    std::string k = a;
    k.push_back('\0');
    k += b;
    merges.emplace(std::move(k), rank);
  };
  add_merge("a", "b", 0);
  add_merge("ab", "c", 1);
  add_merge("a", "a", 2);
  tk::BpeModel bpe(std::move(vocab), std::move(merges));

  ZT_CHECK_EQ(bpe.encode_word(U"abc"), (std::vector<std::int64_t>{5}));
  ZT_CHECK_EQ(bpe.encode_word(U"ab"), (std::vector<std::int64_t>{3}));
  ZT_CHECK_EQ(bpe.encode_word(U"bc"), (std::vector<std::int64_t>{1, 2}));  // no (b,c) merge
  // Ties break leftmost: aaa -> aa + a, not a + aa.
  ZT_CHECK_EQ(bpe.encode_word(U"aaa"), (std::vector<std::int64_t>{6, 0}));
  ZT_CHECK_EQ(bpe.encode_word(U""), (std::vector<std::int64_t>{}));
}

ZT_TEST(tokenizer, bpe_byte_fallback) {
  // SentencePiece byte_fallback: a character absent from the vocab becomes its UTF-8 bytes as <0xNN>
  // tokens before merging (verified against HF: U+00E9 -> <0xC3><0xA9>). No merge rule touches them.
  std::unordered_map<std::string, std::int64_t> vocab = {
      {"a", 0}, {"b", 1}, {"ab", 2}, {"<0xC3>", 10}, {"<0xA9>", 11}, {"<0x00>", 12}, {"<unk>", 99}};
  std::unordered_map<std::string, std::int64_t> merges;
  std::string k = "a";
  k.push_back('\0');
  k += "b";
  merges.emplace(std::move(k), 0);
  tk::BpeConfig cfg;
  cfg.byte_fallback = true;
  cfg.fuse_unk = true;
  cfg.unk_token = "<unk>";
  tk::BpeModel bpe(std::move(vocab), std::move(merges), cfg);
  ZT_CHECK_EQ(bpe.encode_word(U"ab"), (std::vector<std::int64_t>{2}));
  ZT_CHECK_EQ(bpe.encode_word(U"é"), (std::vector<std::int64_t>{10, 11}));
  ZT_CHECK_EQ(bpe.encode_word(U"aé"), (std::vector<std::int64_t>{0, 10, 11}));
  // Explicit length: a u32string_view built from the U"\u0000" literal alone would truncate at the null.
  ZT_CHECK_EQ(bpe.encode_word(std::u32string_view(U"\u0000", 1)), (std::vector<std::int64_t>{12}));

  // fuse_unk collapses a run of symbols still absent after merging into one unk (verified against HF).
  std::unordered_map<std::string, std::int64_t> v2 = {{"a", 0}, {"<unk>", 99}};
  tk::BpeConfig cfg2;
  cfg2.byte_fallback = false;
  cfg2.fuse_unk = true;
  cfg2.unk_token = "<unk>";
  tk::BpeModel bpe2(std::move(v2), {}, cfg2);
  ZT_CHECK_EQ(bpe2.encode_word(U"xyz"), (std::vector<std::int64_t>{99}));
  ZT_CHECK_EQ(bpe2.encode_word(U"xya"), (std::vector<std::int64_t>{99, 0}));
  ZT_CHECK_EQ(bpe2.encode_word(U"a"), (std::vector<std::int64_t>{0}));
}

ZT_TEST(tokenizer, gemma_pipeline) {
  // A synthetic Gemma-shaped tokenizer.json exercises the whole SentencePiece path host-only: Replace
  // " "->U+2581, Split MergedWithPrevious, BPE byte_fallback/fuse_unk, TemplateProcessing BOS. Expected
  // IDs were confirmed against HF tokenizers loading this exact file.
  const fs::path p = zt::scratch_dir() / "tiny_gemma.json";
  write_text(p, R"JSON({
    "normalizer": {"type":"Replace","pattern":{"String":" "},"content":"▁"},
    "pre_tokenizer": {"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
    "model": {"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,
      "end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"ignore_merges":false,
      "vocab": {"<unk>":0,"<bos>":1,"▁":2,"h":3,"i":4,"▁i":5,"<0xC3>":6,"<0xA9>":7},
      "merges": [["▁","i"]]},
    "post_processor": {"type":"TemplateProcessing",
      "single":[{"SpecialToken":{"id":"<bos>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
      "pair":[], "special_tokens":{"<bos>":{"id":"<bos>","ids":[1],"tokens":["<bos>"]}}},
    "added_tokens": [
      {"id":0,"content":"<unk>","normalized":false,"special":true,"single_word":false,"lstrip":false,"rstrip":false},
      {"id":1,"content":"<bos>","normalized":false,"special":true,"single_word":false,"lstrip":false,"rstrip":false}]
  })JSON");
  auto loaded = tk::Tokenizer::from_file(p);
  ZT_REQUIRE_OK(loaded);
  auto ids = [&](const char* s, bool sp) {
    auto e = loaded->encode(s, sp);
    ZT_REQUIRE_OK(e);
    return e->ids;
  };
  ZT_CHECK_EQ(ids("hi", true), (std::vector<std::int64_t>{1, 3, 4}));
  ZT_CHECK_EQ(ids("hi", false), (std::vector<std::int64_t>{3, 4}));
  ZT_CHECK_EQ(ids(" hi", true), (std::vector<std::int64_t>{1, 2, 3, 4}));
  ZT_CHECK_EQ(ids("é", true), (std::vector<std::int64_t>{1, 6, 7}));
  ZT_CHECK_EQ(ids("<bos>", true), (std::vector<std::int64_t>{1, 1}));
  ZT_CHECK_EQ(ids("<bos>", false), (std::vector<std::int64_t>{1}));
  ZT_CHECK_EQ(ids("i i", true), (std::vector<std::int64_t>{1, 4, 5}));
}

ZT_TEST(tokenizer, split_merged_with_next) {
  // The mirror of MergedWithPrevious: each delimiter STARTS a piece. Used by Metaspace on U+2581.
  auto join = [](std::u32string_view text, std::u32string_view pat) {
    std::u32string out;
    const auto pieces = tk::split_merged_with_next(text, pat);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (i) out += U'|';
      out += pieces[i];
    }
    return tk::unicode::encode_utf8(out);
  };
  ZT_CHECK_EQ(join(U"a,b,c", U","), u8(U"a|,b|,c"));
  ZT_CHECK_EQ(join(U"a,,b", U","), u8(U"a|,|,b"));
  ZT_CHECK_EQ(join(U",a", U","), u8(U",a"));
  ZT_CHECK_EQ(join(U"abc", U","), u8(U"abc"));
  ZT_CHECK_EQ(join(U"", U","), std::string(""));
}

ZT_TEST(tokenizer, split_metaspace) {
  // UMT5 Metaspace: replace " "->U+2581, prepend one U+2581 unless already leading, split MergedWithNext.
  auto join = [](std::u32string_view text, bool prefix) {
    std::u32string out;
    const auto pieces = tk::split_metaspace(text, U"\u2581", prefix);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (i) out += U'|';
      out += pieces[i];
    }
    return tk::unicode::encode_utf8(out);
  };
  ZT_CHECK_EQ(join(U"hello world", true), u8(U"\u2581hello|\u2581world"));
  ZT_CHECK_EQ(join(U"hello ", true), u8(U"\u2581hello|\u2581"));
  ZT_CHECK_EQ(join(U" leading", true), u8(U"\u2581leading"));  // already leading after replace: no prepend
  ZT_CHECK_EQ(join(U"a \u2581 b", true), u8(U"\u2581a|\u2581|\u2581|\u2581b"));
  ZT_CHECK_EQ(join(U" ", true), u8(U"\u2581"));
  ZT_CHECK_EQ(join(U"", true), std::string(""));
  ZT_CHECK_EQ(join(U"abc", false), u8(U"abc"));  // no prefix, no spaces: one raw piece
}

ZT_TEST(tokenizer, unigram_viterbi) {
  // A tiny Unigram vocab exercises the Viterbi segmentation and the unk-run fusion directly. Scores are
  // log-probs; unk_score = min(-2) - 10 = -12. ids are the vocab indices used here.
  std::unordered_map<std::string, tk::UnigramModel::Entry> vocab = {
      {"\u2581", {4, -1.0}}, {"a", {5, -2.0}}, {"b", {6, -2.0}},
      {"\u2581a", {7, -0.5}}, {"ab", {8, -1.0}}, {"\u2581ab", {9, -0.2}}};
  tk::UnigramModel uni(std::move(vocab), /*unk_id=*/3, /*unk_score=*/-12.0);
  ZT_CHECK_EQ(uni.encode_word(U"\u2581ab"), (std::vector<std::int64_t>{9}));   // longest best-score token
  ZT_CHECK_EQ(uni.encode_word(U"\u2581a"), (std::vector<std::int64_t>{7}));
  ZT_CHECK_EQ(uni.encode_word(U"\u2581b"), (std::vector<std::int64_t>{4, 6}));  // no "▁b" token
  ZT_CHECK_EQ(uni.encode_word(U"\u2581"), (std::vector<std::int64_t>{4}));
  ZT_CHECK_EQ(uni.encode_word(U"\u2581zz"), (std::vector<std::int64_t>{4, 3}));  // "zz" unk run -> one unk
  ZT_CHECK_EQ(uni.encode_word(U"\u2581a\t\tb"), (std::vector<std::int64_t>{7, 3, 6}));  // unk run mid-piece
  ZT_CHECK_EQ(uni.encode_word(U""), (std::vector<std::int64_t>{}));
}

ZT_TEST(tokenizer, umt5_pipeline) {
  // A synthetic UMT5-shaped tokenizer.json exercises the whole Unigram path host-only: Replace-regex
  // " {2,}"->" " normalizer, Metaspace pre-tokenizer, Unigram Viterbi with unk-run fusion, and
  // TemplateProcessing EOS. Expected IDs were confirmed against HF tokenizers loading this exact file.
  const fs::path p = zt::scratch_dir() / "tiny_umt5.json";
  write_text(p, R"JSON({
    "normalizer": {"type":"Sequence","normalizers":[{"type":"Replace","pattern":{"Regex":" {2,}"},"content":" "}]},
    "pre_tokenizer": {"type":"Metaspace","replacement":"▁","add_prefix_space":true},
    "model": {"type":"Unigram","unk_id":3,"byte_fallback":false,
      "vocab":[["<pad>",0.0],["</s>",0.0],["<s>",0.0],["<unk>",0.0],
               ["▁",-1.0],["a",-2.0],["b",-2.0],["▁a",-0.5],["ab",-1.0],["▁ab",-0.2]]},
    "post_processor": {"type":"TemplateProcessing",
      "single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
      "pair":[], "special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}},
    "added_tokens": [
      {"id":0,"content":"<pad>","normalized":false,"special":true,"single_word":false,"lstrip":false,"rstrip":false},
      {"id":1,"content":"</s>","normalized":false,"special":true,"single_word":false,"lstrip":false,"rstrip":false},
      {"id":2,"content":"<s>","normalized":false,"special":true,"single_word":false,"lstrip":false,"rstrip":false},
      {"id":3,"content":"<unk>","normalized":false,"special":true,"single_word":false,"lstrip":false,"rstrip":false}]
  })JSON");
  auto loaded = tk::Tokenizer::from_file(p);
  ZT_REQUIRE_OK(loaded);
  auto ids = [&](const char* s, bool sp) {
    auto e = loaded->encode(s, sp);
    ZT_REQUIRE_OK(e);
    return e->ids;
  };
  ZT_CHECK_EQ(ids("ab", true), (std::vector<std::int64_t>{9, 1}));
  ZT_CHECK_EQ(ids("a", true), (std::vector<std::int64_t>{7, 1}));
  ZT_CHECK_EQ(ids("a b", true), (std::vector<std::int64_t>{7, 4, 6, 1}));
  ZT_CHECK_EQ(ids("a  b", true), (std::vector<std::int64_t>{7, 4, 6, 1}));  // collapse 2 spaces
  ZT_CHECK_EQ(ids("z", true), (std::vector<std::int64_t>{4, 3, 1}));
  ZT_CHECK_EQ(ids("zz", true), (std::vector<std::int64_t>{4, 3, 1}));  // unk run fused
  ZT_CHECK_EQ(ids("z z", true), (std::vector<std::int64_t>{4, 3, 4, 3, 1}));
  ZT_CHECK_EQ(ids("a\t\tb", true), (std::vector<std::int64_t>{7, 3, 6, 1}));
  ZT_CHECK_EQ(ids("</s>", true), (std::vector<std::int64_t>{1, 1}));  // added token + template EOS
  ZT_CHECK_EQ(ids("a</s>b", true), (std::vector<std::int64_t>{7, 1, 4, 6, 1}));
  ZT_CHECK_EQ(ids("", true), (std::vector<std::int64_t>{1}));
  ZT_CHECK_EQ(ids(" ", true), (std::vector<std::int64_t>{4, 1}));
  ZT_CHECK_EQ(ids("ab", false), (std::vector<std::int64_t>{9}));  // no EOS without special tokens
}

ZT_TEST(tokenizer, loader_refusals) {
  const fs::path dir = zt::scratch_dir();
  auto load_str = [&](const std::string& name, const std::string& body) {
    const fs::path p = dir / name;
    write_text(p, body);
    return tk::Tokenizer::from_file(p);
  };

  // Missing file -> Io.
  ZT_CHECK_ERR(tk::Tokenizer::from_file(dir / "does_not_exist.json"), Errc::Io);
  // Malformed JSON -> Corrupt.
  ZT_CHECK_ERR(load_str("bad.json", "{"), Errc::Corrupt);
  // Root not an object -> Corrupt.
  ZT_CHECK_ERR(load_str("arr.json", "[]"), Errc::Corrupt);
  // Unsupported normalizer.
  ZT_CHECK_ERR(load_str("norm.json", R"({"normalizer":{"type":"BertNormalizer"}})"), Errc::Unsupported);
  // Missing pre_tokenizer.
  ZT_CHECK_ERR(load_str("nopt.json", R"({"normalizer":{"type":"NFC"}})"), Errc::Unsupported);
  // A Split regex other than Qwen's is refused, not approximated.
  ZT_CHECK_ERR(load_str("regex.json",
                        R"({"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
                        R"({"type":"Split","pattern":{"Regex":"foo"},"behavior":"Isolated","invert":false},)"
                        R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}})"),
               Errc::Unsupported);
  // A model other than BPE/Unigram is refused.
  ZT_CHECK_ERR(load_str("wordpiece.json",
                        R"({"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
                        R"({"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},)"
                        R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
                        R"("model":{"type":"WordPiece","vocab":{}}})"),
               Errc::Unsupported);
  // Only the exact " {2,}"->" " Replace regex is implemented; a near-miss regex is refused, not approximated.
  ZT_CHECK_ERR(load_str("replace_regex.json",
                        R"({"normalizer":{"type":"Replace","pattern":{"Regex":" {3,}"},"content":" "},)"
                        R"("pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false}})"),
               Errc::Unsupported);
  // Unigram byte_fallback is not implemented (UMT5 sets it false).
  ZT_CHECK_ERR(load_str("unigram_bf.json",
                        R"({"pre_tokenizer":{"type":"Metaspace","replacement":"▁","add_prefix_space":true},)"
                        R"("model":{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[["a",-1.0]]}})"),
               Errc::Unsupported);
  // Metaspace prepend_scheme other than "first" is refused.
  ZT_CHECK_ERR(load_str("metaspace_scheme.json",
                        R"({"pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"},)"
                        R"("model":{"type":"Unigram","unk_id":0,"vocab":[["a",-1.0]]}})"),
               Errc::Unsupported);
  // A single Split whose behavior is not MergedWithPrevious is refused, not approximated.
  ZT_CHECK_ERR(load_str("split_isolated.json",
                        R"({"pre_tokenizer":{"type":"Split","pattern":{"String":" "},"behavior":"Isolated","invert":false}})"),
               Errc::Unsupported);
}

ZT_TEST(tokenizer, hf_parity) {
  const fs::path fixture_path = repo_file("native/tests/data/tokenizer_parity.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("parity fixture absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);
  const j::Value* specs = parsed->find("specs");
  ZT_REQUIRE(specs != nullptr && specs->is_array());

  const fs::path root = ckpts_root();
  int ran_specs = 0;
  int total_cases = 0;
  for (const auto& spec : specs->as_array()) {
    const j::Value* name = spec.find("name");
    const j::Value* rel = spec.find("tokenizer");
    const j::Value* cases = spec.find("cases");
    ZT_REQUIRE(name != nullptr && name->is_string());
    ZT_REQUIRE(rel != nullptr && rel->is_string());
    ZT_REQUIRE(cases != nullptr && cases->is_array());
    const std::string spec_name = name->as_string();

    const fs::path tok_path = root / fs::path(rel->as_string());
    if (!fs::is_regular_file(tok_path)) {
      std::printf("[hf_parity] spec %s skipped: %s absent\n", spec_name.c_str(), tok_path.string().c_str());
      continue;
    }
    auto loaded = tk::Tokenizer::from_file(tok_path);
    if (!loaded) {
      ::zt::record_failure(__FILE__, __LINE__, "spec " + spec_name + " failed to load: " + loaded.error().message);
      continue;
    }
    ++ran_specs;
    int ci = 0;
    for (const auto& c : cases->as_array()) {
      const j::Value* input = c.find("input");
      const j::Value* ids = c.find("ids");
      ZT_REQUIRE(input != nullptr && input->is_string());
      ZT_REQUIRE(ids != nullptr && ids->is_array());
      auto enc = loaded->encode(input->as_string(), true);
      if (!enc) {
        ::zt::record_failure(__FILE__, __LINE__,
                             "spec " + spec_name + " case " + std::to_string(ci) + " encode error: " + enc.error().message);
        ++ci;
        continue;
      }
      const auto& got = enc->ids;
      const auto& exp = ids->as_array();
      ++total_cases;
      bool same = got.size() == exp.size();
      if (same) {
        for (std::size_t i = 0; i < got.size(); ++i) {
          if (!exp[i].is_number() || got[i] != num_i64(exp[i].as_number())) {
            same = false;
            break;
          }
        }
      }
      if (!same) {
        std::vector<std::int64_t> exp_ids;
        for (const auto& e : exp) {
          if (e.is_number()) exp_ids.push_back(num_i64(e.as_number()));
        }
        ::zt::record_failure(__FILE__, __LINE__,
                             "parity mismatch spec=" + spec_name + " case=" + std::to_string(ci) +
                                 " input=[" + input->as_string() + "] exp=[" + ids_str(exp_ids) + "] got=[" +
                                 ids_str(got) + "]");
      }
      ++ci;
    }
  }
  if (ran_specs == 0) ZT_SKIP("no spec tokenizer present under " + root.string());
  std::printf("[hf_parity] %d specs, %d cases compared bit-for-bit\n", ran_specs, total_cases);
}

// ------------------------------------------------------------------ chat templates (Z-840 Step 1b.4)

ZT_TEST(tokenizer, chat_template_basic) {
  auto ct = tk::ChatTemplate::from_string(
      "{{- bos -}}{%- for m in messages -%}{%- if m.role == 'user' -%}<u>{{- m.content | trim -}}</u>{%- endif -%}{%- endfor -%}");
  ZT_REQUIRE_OK(ct);
  j::Value msgs = j::Value::make_array({
      j::Value::make_object({{"role", j::Value::make_string("user")}, {"content", j::Value::make_string(" hi ")}}),
      j::Value::make_object({{"role", j::Value::make_string("assistant")}, {"content", j::Value::make_string("x")}}),
  });
  j::Value ctx = j::Value::make_object({{"bos", j::Value::make_string("<b>")}});
  auto out = ct->render(msgs, ctx);
  ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(*out, std::string("<b><u>hi</u>"));
}

ZT_TEST(tokenizer, chat_template_loop) {
  auto ct = tk::ChatTemplate::from_string(
      "{%- for m in messages -%}{{ loop.index0 }}:{{ 'A' if loop.first else 'B' }};{%- endfor -%}");
  ZT_REQUIRE_OK(ct);
  j::Value msgs = j::Value::make_array({j::Value::make_string("a"), j::Value::make_string("b")});
  j::Value ctx = j::Value::make_object({});
  auto out = ct->render(msgs, ctx);
  ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(*out, std::string("0:A;1:B;"));
}

ZT_TEST(tokenizer, chat_template_namespace) {
  auto ct = tk::ChatTemplate::from_string(
      "{%- set ns = namespace(n=0) -%}{%- for m in messages -%}{%- set ns.n = ns.n + 1 -%}{%- endfor -%}{{ ns.n }}");
  ZT_REQUIRE_OK(ct);
  j::Value msgs = j::Value::make_array({j::Value::make_string("a"), j::Value::make_string("b"), j::Value::make_string("c")});
  auto out = ct->render(msgs, j::Value::make_object({}));
  ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(*out, std::string("3"));
}

ZT_TEST(tokenizer, chat_template_slice) {
  auto ct = tk::ChatTemplate::from_string("{{ messages[1:] | length }}:{{ messages[::-1] | length }}");
  ZT_REQUIRE_OK(ct);
  j::Value msgs = j::Value::make_array({j::Value::make_string("a"), j::Value::make_string("b"), j::Value::make_string("c")});
  auto out = ct->render(msgs, j::Value::make_object({}));
  ZT_REQUIRE_OK(out);
  ZT_CHECK_EQ(*out, std::string("2:3"));
}

ZT_TEST(tokenizer, chat_template_refusals) {
  auto boom = tk::ChatTemplate::from_string("{{ raise_exception('boom') }}");
  ZT_REQUIRE_OK(boom);
  auto out = boom->render(j::Value::make_array({}), j::Value::make_object({}));
  ZT_CHECK_ERR(out, Errc::Unsupported);

  auto bad = tk::ChatTemplate::from_string("{% filter upper %}x{% endfilter %}");
  ZT_CHECK_ERR(bad, Errc::Unsupported);
}

ZT_TEST(tokenizer, chat_template_parity) {
  const fs::path fixture_path = repo_file("native/tests/data/chat_template_parity.json");
  if (!fs::is_regular_file(fixture_path)) ZT_SKIP("chat parity fixture absent: " + fixture_path.string());

  j::ParseLimits limits;
  limits.max_depth = 64;
  auto parsed = j::parse(read_text(fixture_path), limits);
  ZT_REQUIRE_OK(parsed);
  const j::Value* specs = parsed->find("specs");
  ZT_REQUIRE(specs != nullptr && specs->is_array());

  const fs::path root = ckpts_root();
  int ran_specs = 0;
  int total_cases = 0;
  for (const auto& spec : specs->as_array()) {
    const j::Value* name = spec.find("name");
    const j::Value* encoder = spec.find("encoder");
    const j::Value* tmpl = spec.find("template");
    const j::Value* rel = spec.find("tokenizer");
    const j::Value* cases = spec.find("cases");
    ZT_REQUIRE(name && name->is_string() && encoder && encoder->is_string());
    ZT_REQUIRE(tmpl && tmpl->is_string() && rel && rel->is_string() && cases && cases->is_array());
    const std::string spec_name = name->as_string();

    const fs::path tmpl_path = root / fs::path(encoder->as_string()) / fs::path(tmpl->as_string());
    const fs::path tok_path = root / fs::path(rel->as_string());
    if (!fs::is_regular_file(tmpl_path) || !fs::is_regular_file(tok_path)) {
      std::printf("[chat_parity] spec %s skipped: template or tokenizer absent\n", spec_name.c_str());
      continue;
    }
    auto ct = tk::ChatTemplate::from_file(tmpl_path);
    if (!ct) {
      ::zt::record_failure(__FILE__, __LINE__, "spec " + spec_name + " template load failed: " + ct.error().message);
      continue;
    }
    auto loaded = tk::Tokenizer::from_file(tok_path);
    if (!loaded) {
      ::zt::record_failure(__FILE__, __LINE__, "spec " + spec_name + " tokenizer load failed: " + loaded.error().message);
      continue;
    }
    ++ran_specs;
    int ci = 0;
    for (const auto& c : cases->as_array()) {
      const j::Value* messages = c.find("messages");
      const j::Value* kwargs = c.find("kwargs");
      const j::Value* rendered = c.find("rendered");
      const j::Value* ids = c.find("ids");
      ZT_REQUIRE(messages && messages->is_array() && kwargs && kwargs->is_object());
      ZT_REQUIRE(rendered && rendered->is_string() && ids && ids->is_array());
      auto out = ct->render(*messages, *kwargs);
      if (!out) {
        ::zt::record_failure(__FILE__, __LINE__,
                             "chat spec " + spec_name + " case " + std::to_string(ci) + " render error: " + out.error().message);
        ++ci;
        continue;
      }
      ++total_cases;
      if (*out != rendered->as_string()) {
        ::zt::record_failure(__FILE__, __LINE__,
                             "chat render mismatch spec=" + spec_name + " case=" + std::to_string(ci) +
                                 " exp=[" + rendered->as_string() + "] got=[" + *out + "]");
      }
      auto enc = loaded->encode(*out, false);
      if (!enc) {
        ::zt::record_failure(__FILE__, __LINE__,
                             "chat spec " + spec_name + " case " + std::to_string(ci) + " encode error: " + enc.error().message);
        ++ci;
        continue;
      }
      const auto& got = enc->ids;
      const auto& exp = ids->as_array();
      bool same = got.size() == exp.size();
      if (same) {
        for (std::size_t i = 0; i < got.size(); ++i) {
          if (!exp[i].is_number() || got[i] != num_i64(exp[i].as_number())) { same = false; break; }
        }
      }
      if (!same) {
        std::vector<std::int64_t> exp_ids;
        for (const auto& e : exp) if (e.is_number()) exp_ids.push_back(num_i64(e.as_number()));
        ::zt::record_failure(__FILE__, __LINE__,
                             "chat ids mismatch spec=" + spec_name + " case=" + std::to_string(ci) +
                                 " exp=[" + ids_str(exp_ids) + "] got=[" + ids_str(got) + "]");
      }
      ++ci;
    }
  }
  if (ran_specs == 0) ZT_SKIP("no chat spec present under " + root.string());
  std::printf("[chat_parity] %d specs, %d cases rendered + encoded bit-for-bit\n", ran_specs, total_cases);
}

ZT_TEST(tokenizer, qwen_decode_never_returns_truncated_utf8) {
  // Byte-level BPE puts single UTF-8 bytes in tokens, so an answer cut by its token budget can end in
  // the middle of a character. Handing that tail on is what lost a Prompt+ result (Z-845): the core
  // wrote the bytes straight into the event's result_json, the gateway could not decode the frame, and
  // the job reported the user's own prompt as the enhancement with seconds 0 and tokens 0.
  const std::u32string dash = tk::to_byte_level(U"\u2014");  // em dash = E2 80 94, three byte tokens
  ZT_REQUIRE(dash.size() == 3);
  const std::string b1 = tk::unicode::encode_utf8(std::u32string_view(dash).substr(0, 1));
  const std::string b2 = tk::unicode::encode_utf8(std::u32string_view(dash).substr(1, 1));
  const std::string b3 = tk::unicode::encode_utf8(std::u32string_view(dash).substr(2, 1));
  const fs::path p = zt::scratch_dir() / "tiny_qwen_byte_level.json";
  write_text(p,
             std::string(R"JSON({"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[)JSON") +
             R"JSON({"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},)JSON" +
             R"JSON({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},"decoder":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},)JSON" +
             R"JSON("model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":{)JSON" +
             "\"x\":0," + json_string(b1) + ":1," + json_string(b2) + ":2," + json_string(b3) + ":3" +
             R"JSON(},"merges":[]}})JSON");
  auto loaded = tk::Tokenizer::from_file(p);
  ZT_REQUIRE_OK(loaded);
  auto dec = [&](std::initializer_list<std::int64_t> ids) {
    const std::vector<std::int64_t> v(ids);
    auto out = loaded->decode(v);
    ZT_REQUIRE_OK(out);
    return *out;
  };
  // Valid UTF-8 round-trips through the replacement decoder unchanged; a truncated tail does not.
  auto valid = [](const std::string& s) { return tk::unicode::encode_utf8(tk::unicode::decode_utf8(s)) == s; };

  const std::string em_dash = std::string("\xe2\x80\x94");
  ZT_CHECK_EQ(dec({1, 2, 3}), em_dash);            // a whole character decodes intact
  ZT_CHECK_EQ(dec({0, 1, 2, 3, 0}), "x" + em_dash + "x");
  const std::string cut = dec({0, 1, 2});          // the budget ran out mid-character
  ZT_CHECK(valid(cut));
  ZT_CHECK_EQ(cut, std::string("x"));              // the unfinished character is dropped, not shipped
  std::printf("[qwen_decode] byte-level cut returns valid UTF-8\n");
}
