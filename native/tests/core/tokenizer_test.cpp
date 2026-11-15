// The native tokenizer (Z-839 Step 1b). Two layers:
//   * pure-host unit cases that always run (the ByteLevel map, the Qwen Split scanner on both regex
//     variants, the BPE merge loop on a tiny vocab, and the loader's refusals) — no checkpoint needed;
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
#include "zethus/tokenizers/pretokenizer.hpp"
#include "zethus/tokenizers/tokenizer.hpp"
#include "zethus/tokenizers/unicode.hpp"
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
  // A non-BPE model is refused.
  ZT_CHECK_ERR(load_str("unigram.json",
                        R"({"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
                        R"({"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},)"
                        R"({"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},)"
                        R"("model":{"type":"Unigram","vocab":[]}})"),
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