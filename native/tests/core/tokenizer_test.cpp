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

}  // namespace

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