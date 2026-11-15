#include "zethus/tokenizers/tokenizer.hpp"

#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

#include "zethus/formats/json.hpp"
#include "zethus/tokenizers/bpe.hpp"
#include "zethus/tokenizers/byte_level.hpp"
#include "zethus/tokenizers/pretokenizer.hpp"
#include "zethus/tokenizers/unicode.hpp"

namespace zethus::tokenizers {
namespace {

namespace j = zethus::json;

// The exact Qwen2 / Qwen3 Split regexes. Matching one verbatim is what lets split_qwen stand in for a
// general regex engine; any other pattern is refused rather than approximated. Qwen3-VL keeps marks
// out of the letter run; Qwen3.5 absorbs combining marks into it (marks_in_word).
constexpr const char* kQwenSplitPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
    "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
constexpr const char* kQwen35SplitPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| "
    "?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

struct AddedToken {
  std::u32string content;
  std::int64_t id{0};
  bool normalized{false};
};

Result<std::string> read_file(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return make_error(Errc::Io, "tokenizer: cannot open " + p.string());
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::int64_t num_to_i64(const j::Number& n) {
  if (n.fits_u64) return static_cast<std::int64_t>(n.u64);
  return static_cast<std::int64_t>(n.f64);
}

}  // namespace

struct Tokenizer::Impl {
  enum class Norm { None, NFC, NFKC };
  Norm norm{Norm::None};
  bool marks_in_word{false};
  BpeModel bpe;
  std::vector<AddedToken> added;

  std::u32string normalize(std::u32string_view cps) const {
    switch (norm) {
      case Norm::NFC: return unicode::normalize_nfc(cps);
      case Norm::NFKC: return unicode::normalize_nfkc(cps);
      default: return std::u32string(cps);
    }
  }
};

Tokenizer::Tokenizer() : impl_(std::make_shared<Impl>()) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(const Tokenizer&) = default;
Tokenizer& Tokenizer::operator=(const Tokenizer&) = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

Result<Tokenizer> Tokenizer::from_file(const std::filesystem::path& path) {
  auto text = read_file(path);
  if (!text) return std::move(text).take_error();

  j::ParseLimits limits;
  limits.max_depth = 64;
  limits.max_nodes = 8'000'000;  // Gemma's vocab+merges exceed the default 2M node cap.
  auto parsed = j::parse(*text, limits);
  if (!parsed) return std::move(parsed).take_error();
  const j::Value& root = *parsed;
  if (!root.is_object()) return make_error(Errc::Corrupt, "tokenizer: root is not an object");

  Tokenizer tk;
  Impl& impl = *tk.impl_;

  // normalizer
  if (const j::Value* nz = root.find("normalizer"); nz && !nz->is_null()) {
    if (!nz->is_object()) return make_error(Errc::Corrupt, "tokenizer: normalizer not an object");
    const j::Value* ty = nz->find("type");
    if (!ty || !ty->is_string()) return make_error(Errc::Corrupt, "tokenizer: normalizer missing type");
    const std::string& t = ty->as_string();
    if (t == "NFC") impl.norm = Impl::Norm::NFC;
    else if (t == "NFKC") impl.norm = Impl::Norm::NFKC;
    else return make_error(Errc::Unsupported, "tokenizer: normalizer '" + t + "' not implemented");
  }

  // pre_tokenizer: Sequence[Split(Qwen regex, Isolated, invert=false), ByteLevel]
  {
    const j::Value* pt = root.find("pre_tokenizer");
    if (!pt || pt->is_null()) return make_error(Errc::Unsupported, "tokenizer: missing pre_tokenizer");
    if (!pt->is_object()) return make_error(Errc::Corrupt, "tokenizer: pre_tokenizer not an object");
    const j::Value* ty = pt->find("type");
    if (!ty || !ty->is_string() || ty->as_string() != "Sequence")
      return make_error(Errc::Unsupported, "tokenizer: only Sequence pre_tokenizer implemented");
    const j::Value* seq = pt->find("pretokenizers");
    if (!seq || !seq->is_array() || seq->as_array().size() != 2)
      return make_error(Errc::Unsupported, "tokenizer: expected a 2-stage pre_tokenizer");
    const auto& arr = seq->as_array();

    const j::Value& s = arr[0];
    const j::Value* st = s.find("type");
    if (!st || !st->is_string() || st->as_string() != "Split")
      return make_error(Errc::Unsupported, "tokenizer: pre_tokenizer[0] must be Split");
    const j::Value* pat = s.find("pattern");
    if (!pat || !pat->is_object()) return make_error(Errc::Corrupt, "tokenizer: Split pattern missing");
    const j::Value* rx = pat->find("Regex");
    if (!rx || !rx->is_string())
      return make_error(Errc::Unsupported, "tokenizer: only the Qwen Split regex is implemented");
    if (rx->as_string() == kQwenSplitPattern) {
      impl.marks_in_word = false;
    } else if (rx->as_string() == kQwen35SplitPattern) {
      impl.marks_in_word = true;
    } else {
      return make_error(Errc::Unsupported, "tokenizer: only the Qwen Split regex is implemented");
    }
    const j::Value* beh = s.find("behavior");
    if (beh && beh->is_string() && beh->as_string() != "Isolated")
      return make_error(Errc::Unsupported, "tokenizer: Split behavior must be Isolated");
    const j::Value* inv = s.find("invert");
    if (inv && inv->is_bool() && inv->as_bool())
      return make_error(Errc::Unsupported, "tokenizer: invert Split not implemented");

    const j::Value& b = arr[1];
    const j::Value* bt = b.find("type");
    if (!bt || !bt->is_string() || bt->as_string() != "ByteLevel")
      return make_error(Errc::Unsupported, "tokenizer: pre_tokenizer[1] must be ByteLevel");
    const j::Value* aps = b.find("add_prefix_space");
    if (aps && aps->is_bool() && aps->as_bool())
      return make_error(Errc::Unsupported, "tokenizer: ByteLevel add_prefix_space not implemented");
    const j::Value* ur = b.find("use_regex");
    if (ur && ur->is_bool() && ur->as_bool())
      return make_error(Errc::Unsupported, "tokenizer: ByteLevel use_regex not implemented");
  }

  // model: BPE
  {
    const j::Value* m = root.find("model");
    if (!m || !m->is_object()) return make_error(Errc::Corrupt, "tokenizer: model missing");
    const j::Value* ty = m->find("type");
    if (!ty || !ty->is_string() || ty->as_string() != "BPE")
      return make_error(Errc::Unsupported, "tokenizer: only the BPE model is implemented");
    auto flag = [&](const char* key) {
      const j::Value* v = m->find(key);
      return v && v->is_bool() && v->as_bool();
    };
    if (flag("fuse_unk") || flag("byte_fallback") || flag("ignore_merges"))
      return make_error(Errc::Unsupported, "tokenizer: BPE fuse_unk/byte_fallback/ignore_merges not implemented");
    auto nonempty = [&](const char* key) {
      const j::Value* v = m->find(key);
      return v && v->is_string() && !v->as_string().empty();
    };
    if (nonempty("continuing_subword_prefix") || nonempty("end_of_word_suffix"))
      return make_error(Errc::Unsupported, "tokenizer: BPE subword prefix/suffix not implemented");
    const j::Value* unk = m->find("unk_token");
    if (unk && !unk->is_null())
      return make_error(Errc::Unsupported, "tokenizer: BPE unk_token not implemented");

    const j::Value* vocab = m->find("vocab");
    if (!vocab || !vocab->is_object()) return make_error(Errc::Corrupt, "tokenizer: BPE vocab missing");
    std::unordered_map<std::string, std::int64_t> vmap;
    vmap.reserve(vocab->as_object().size());
    for (const auto& mem : vocab->as_object()) {
      if (!mem.value.is_number()) return make_error(Errc::Corrupt, "tokenizer: vocab id not a number");
      vmap.emplace(mem.key, num_to_i64(mem.value.as_number()));
    }

    const j::Value* merges = m->find("merges");
    if (!merges || !merges->is_array()) return make_error(Errc::Corrupt, "tokenizer: BPE merges missing");
    std::unordered_map<std::string, std::int64_t> mmap;
    mmap.reserve(merges->as_array().size());
    std::int64_t rank = 0;
    for (const auto& el : merges->as_array()) {
      std::string a;
      std::string b;
      if (el.is_array()) {
        const auto& pair = el.as_array();
        if (pair.size() != 2 || !pair[0].is_string() || !pair[1].is_string())
          return make_error(Errc::Corrupt, "tokenizer: merge pair malformed");
        a = pair[0].as_string();
        b = pair[1].as_string();
      } else if (el.is_string()) {
        const std::string& s = el.as_string();
        const auto sp = s.find(' ');
        if (sp == std::string::npos) return make_error(Errc::Corrupt, "tokenizer: merge string malformed");
        a = s.substr(0, sp);
        b = s.substr(sp + 1);
      } else {
        return make_error(Errc::Corrupt, "tokenizer: merge entry malformed");
      }
      std::string key = a;
      key.push_back('\0');
      key += b;
      mmap.emplace(std::move(key), rank++);
    }
    impl.bpe = BpeModel(std::move(vmap), std::move(mmap));
  }

  // post_processor: ByteLevel (adds nothing on encode) or absent.
  if (const j::Value* pp = root.find("post_processor"); pp && !pp->is_null()) {
    if (!pp->is_object()) return make_error(Errc::Corrupt, "tokenizer: post_processor not an object");
    const j::Value* ty = pp->find("type");
    if (!ty || !ty->is_string() || ty->as_string() != "ByteLevel")
      return make_error(Errc::Unsupported, "tokenizer: only ByteLevel post_processor implemented");
  }

  // added_tokens (matched literally, longest first; Qwen's are all normalized=false).
  if (const j::Value* at = root.find("added_tokens"); at && !at->is_null()) {
    if (!at->is_array()) return make_error(Errc::Corrupt, "tokenizer: added_tokens not an array");
    for (const auto& el : at->as_array()) {
      if (!el.is_object()) return make_error(Errc::Corrupt, "tokenizer: added token not an object");
      const j::Value* content = el.find("content");
      const j::Value* id = el.find("id");
      if (!content || !content->is_string() || !id || !id->is_number())
        return make_error(Errc::Corrupt, "tokenizer: added token missing content/id");
      AddedToken tok;
      tok.content = unicode::decode_utf8(content->as_string());
      tok.id = num_to_i64(id->as_number());
      const j::Value* nm = el.find("normalized");
      tok.normalized = nm && nm->is_bool() && nm->as_bool();
      impl.added.push_back(std::move(tok));
    }
  }

  return tk;
}

Result<Encoding> Tokenizer::encode(std::string_view text, bool add_special_tokens) const {
  (void)add_special_tokens;  // Qwen's ByteLevel post-processor adds no special tokens.
  const Impl& impl = *impl_;
  const std::u32string raw = unicode::decode_utf8(text);
  Encoding enc;

  std::u32string run;
  auto flush_run = [&]() {
    if (run.empty()) return;
    const std::u32string norm = impl.normalize(run);
    for (const auto& piece : split_qwen(norm, impl.marks_in_word)) {
      const auto ids = impl.bpe.encode_word(to_byte_level(piece));
      enc.ids.insert(enc.ids.end(), ids.begin(), ids.end());
    }
    run.clear();
  };

  const std::size_t n = raw.size();
  std::size_t i = 0;
  while (i < n) {
    const AddedToken* best = nullptr;
    std::size_t best_len = 0;
    for (const auto& tok : impl.added) {
      const std::size_t len = tok.content.size();
      if (len > best_len && len <= n - i && raw.compare(i, len, tok.content) == 0) {
        best = &tok;
        best_len = len;
      }
    }
    if (best) {
      flush_run();
      enc.ids.push_back(best->id);
      i += best_len;
    } else {
      run.push_back(raw[i]);
      ++i;
    }
  }
  flush_run();
  return enc;
}

}  // namespace zethus::tokenizers