#include "zethus/tokenizers/tokenizer.hpp"

#include <algorithm>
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
#include "zethus/tokenizers/unigram.hpp"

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

// One normalizer step. Replace carries a literal String pattern (Gemma maps " " to U+2581).
// CollapseSpaces is the one implemented Regex pattern, UMT5's " {2,}"->" " (collapse runs of 2+ spaces);
// any other Regex is refused, never approximated.
struct NormStep {
  enum Kind { NFC, NFKC, Replace, CollapseSpaces } kind{NFC};
  std::u32string pattern;
  std::u32string content;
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

std::u32string replace_literal(std::u32string_view s, std::u32string_view pattern, std::u32string_view content) {
  if (pattern.empty()) return std::u32string(s);
  std::u32string out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    if (i + pattern.size() <= s.size() && s.compare(i, pattern.size(), pattern) == 0) {
      out.append(content);
      i += pattern.size();
    } else {
      out.push_back(s[i]);
      ++i;
    }
  }
  return out;
}

// UMT5's Replace regex " {2,}"->" ": a run of two or more U+0020 becomes one space; a lone space is
// unchanged. Collapsing every run of spaces to one is equivalent (a run of one stays one).
std::u32string collapse_spaces(std::u32string_view s) {
  std::u32string out;
  out.reserve(s.size());
  std::size_t i = 0;
  while (i < s.size()) {
    if (s[i] == U' ') {
      while (i < s.size() && s[i] == U' ') ++i;
      out.push_back(U' ');
    } else {
      out.push_back(s[i]);
      ++i;
    }
  }
  return out;
}

Result<std::vector<NormStep>> parse_normalizer(const j::Value& nz) {
  if (!nz.is_object()) return make_error(Errc::Corrupt, "tokenizer: normalizer not an object");
  const j::Value* ty = nz.find("type");
  if (!ty || !ty->is_string()) return make_error(Errc::Corrupt, "tokenizer: normalizer missing type");
  const std::string& t = ty->as_string();
  std::vector<NormStep> out;
  if (t == "Sequence") {
    const j::Value* seq = nz.find("normalizers");
    if (!seq || !seq->is_array()) return make_error(Errc::Corrupt, "tokenizer: Sequence normalizers missing");
    for (const auto& el : seq->as_array()) {
      auto sub = parse_normalizer(el);
      if (!sub) return std::move(sub).take_error();
      out.insert(out.end(), sub->begin(), sub->end());
    }
    return out;
  }
  NormStep step;
  if (t == "NFC") {
    step.kind = NormStep::NFC;
  } else if (t == "NFKC") {
    step.kind = NormStep::NFKC;
  } else if (t == "Replace") {
    const j::Value* pat = nz.find("pattern");
    if (!pat || !pat->is_object()) return make_error(Errc::Corrupt, "tokenizer: Replace pattern missing");
    const j::Value* content = nz.find("content");
    if (!content || !content->is_string()) return make_error(Errc::Corrupt, "tokenizer: Replace content missing");
    const j::Value* str = pat->find("String");
    const j::Value* rx = pat->find("Regex");
    if (str && str->is_string()) {
      step.kind = NormStep::Replace;
      step.pattern = unicode::decode_utf8(str->as_string());
      step.content = unicode::decode_utf8(content->as_string());
    } else if (rx && rx->is_string() && rx->as_string() == " {2,}" && content->as_string() == " ") {
      step.kind = NormStep::CollapseSpaces;
    } else {
      return make_error(Errc::Unsupported, "tokenizer: only Replace String and the \" {2,}\"->\" \" regex implemented");
    }
  } else {
    return make_error(Errc::Unsupported, "tokenizer: normalizer '" + t + "' not implemented");
  }
  out.push_back(std::move(step));
  return out;
}

// Byte-level BPE keeps one UTF-8 byte per token, so an answer cut by its token budget can end inside a
// multi-byte character. decode hands back the whole characters and drops the unfinished one: the tail
// bytes are not valid UTF-8, and the caller writes them into a JSON IPC payload the gateway must decode.
void drop_incomplete_tail(std::string& text) {
  for (std::size_t back = 1; back <= 4 && back <= text.size(); ++back) {
    const auto c = static_cast<unsigned char>(text[text.size() - back]);
    if ((c & 0xC0u) == 0x80u) continue;  // a continuation byte: the sequence started earlier
    const std::size_t width = c < 0x80u ? 1u : (c < 0xC0u ? 0u : (c < 0xE0u ? 2u : (c < 0xF0u ? 3u : 4u)));
    if (width > 0 && back < width) text.resize(text.size() - back);
    return;
  }
}

}  // namespace

struct Tokenizer::Impl {
  std::vector<NormStep> norm;

  enum class PreTok { Qwen, GemmaSplit, Metaspace } pretok{PreTok::Qwen};
  bool marks_in_word{false};
  std::u32string split_pattern;  // GemmaSplit literal pattern
  std::u32string metaspace_repl;  // Metaspace replacement (U+2581 for UMT5)
  bool metaspace_prefix{false};   // Metaspace add_prefix_space

  enum class ModelKind { Bpe, Unigram } model_kind{ModelKind::Bpe};
  BpeModel bpe;
  UnigramModel unigram;

  // TemplateProcessing single-sequence template: special tokens interleaved with the encoded text (A).
  struct TplPart {
    bool special{false};
    std::int64_t id{0};
  };
  bool has_template{false};
  std::vector<TplPart> single;

  std::vector<AddedToken> added;

  std::u32string normalize(std::u32string_view cps) const {
    std::u32string s(cps);
    for (const auto& step : norm) {
      switch (step.kind) {
        case NormStep::NFC: s = unicode::normalize_nfc(s); break;
        case NormStep::NFKC: s = unicode::normalize_nfkc(s); break;
        case NormStep::Replace: s = replace_literal(s, step.pattern, step.content); break;
        case NormStep::CollapseSpaces: s = collapse_spaces(s); break;
      }
    }
    return s;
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

  // normalizer: NFC (Qwen), Replace (Gemma), or a Sequence of these. Absent/null is the identity.
  if (const j::Value* nz = root.find("normalizer"); nz && !nz->is_null()) {
    auto steps = parse_normalizer(*nz);
    if (!steps) return std::move(steps).take_error();
    impl.norm = std::move(*steps);
  }

  // pre_tokenizer: Qwen Sequence[Split(Qwen regex, Isolated), ByteLevel], or Gemma Split(String,
  // MergedWithPrevious). Metaspace (UMT5) lands in a later sub-increment.
  {
    const j::Value* pt = root.find("pre_tokenizer");
    if (!pt || pt->is_null()) return make_error(Errc::Unsupported, "tokenizer: missing pre_tokenizer");
    if (!pt->is_object()) return make_error(Errc::Corrupt, "tokenizer: pre_tokenizer not an object");
    const j::Value* ty = pt->find("type");
    if (!ty || !ty->is_string()) return make_error(Errc::Corrupt, "tokenizer: pre_tokenizer missing type");
    const std::string& ptype = ty->as_string();

    if (ptype == "Sequence") {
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
      impl.pretok = Impl::PreTok::Qwen;
    } else if (ptype == "Split") {
      const j::Value* pat = pt->find("pattern");
      if (!pat || !pat->is_object()) return make_error(Errc::Corrupt, "tokenizer: Split pattern missing");
      const j::Value* str = pat->find("String");
      if (!str || !str->is_string())
        return make_error(Errc::Unsupported, "tokenizer: only the String Split pattern is implemented");
      impl.split_pattern = unicode::decode_utf8(str->as_string());
      const j::Value* beh = pt->find("behavior");
      if (!beh || !beh->is_string() || beh->as_string() != "MergedWithPrevious")
        return make_error(Errc::Unsupported, "tokenizer: only MergedWithPrevious Split behavior implemented");
      const j::Value* inv = pt->find("invert");
      if (inv && inv->is_bool() && inv->as_bool())
        return make_error(Errc::Unsupported, "tokenizer: invert Split not implemented");
      impl.pretok = Impl::PreTok::GemmaSplit;
    } else if (ptype == "Metaspace") {
      const j::Value* repl = pt->find("replacement");
      if (!repl || !repl->is_string()) return make_error(Errc::Corrupt, "tokenizer: Metaspace replacement missing");
      impl.metaspace_repl = unicode::decode_utf8(repl->as_string());
      const j::Value* scheme = pt->find("prepend_scheme");
      if (scheme && scheme->is_string() && scheme->as_string() != "first")
        return make_error(Errc::Unsupported, "tokenizer: Metaspace prepend_scheme other than first not implemented");
      const j::Value* aps = pt->find("add_prefix_space");
      impl.metaspace_prefix = aps && aps->is_bool() && aps->as_bool();
      impl.pretok = Impl::PreTok::Metaspace;
    } else {
      return make_error(Errc::Unsupported, "tokenizer: pre_tokenizer '" + ptype + "' not implemented");
    }
  }

  // model: BPE (Qwen plain; Gemma SentencePiece with byte_fallback/fuse_unk/unk_token).
  {
    const j::Value* m = root.find("model");
    if (!m || !m->is_object()) return make_error(Errc::Corrupt, "tokenizer: model missing");
    const j::Value* ty = m->find("type");
    if (!ty || !ty->is_string()) return make_error(Errc::Corrupt, "tokenizer: model missing type");
    const std::string& mtype = ty->as_string();
    if (mtype == "BPE") {
      auto flag = [&](const char* key) {
        const j::Value* v = m->find(key);
        return v && v->is_bool() && v->as_bool();
      };
      auto nonempty = [&](const char* key) {
        const j::Value* v = m->find(key);
        return v && v->is_string() && !v->as_string().empty();
      };
      if (flag("ignore_merges"))
        return make_error(Errc::Unsupported, "tokenizer: BPE ignore_merges not implemented");
      if (nonempty("continuing_subword_prefix") || nonempty("end_of_word_suffix"))
        return make_error(Errc::Unsupported, "tokenizer: BPE subword prefix/suffix not implemented");
      const j::Value* drop = m->find("dropout");
      if (drop && !drop->is_null())
        return make_error(Errc::Unsupported, "tokenizer: BPE dropout not implemented");

      BpeConfig cfg;
      cfg.byte_fallback = flag("byte_fallback");
      cfg.fuse_unk = flag("fuse_unk");
      const j::Value* unk = m->find("unk_token");
      if (unk && !unk->is_null()) {
        if (!unk->is_string()) return make_error(Errc::Corrupt, "tokenizer: BPE unk_token not a string");
        cfg.unk_token = unk->as_string();
      }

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
      impl.bpe = BpeModel(std::move(vmap), std::move(mmap), std::move(cfg));
      impl.model_kind = Impl::ModelKind::Bpe;
    } else if (mtype == "Unigram") {
      const j::Value* bf = m->find("byte_fallback");
      if (bf && bf->is_bool() && bf->as_bool())
        return make_error(Errc::Unsupported, "tokenizer: Unigram byte_fallback not implemented");
      const j::Value* vocab = m->find("vocab");
      if (!vocab || !vocab->is_array()) return make_error(Errc::Corrupt, "tokenizer: Unigram vocab missing");
      std::unordered_map<std::string, UnigramModel::Entry> vmap;
      vmap.reserve(vocab->as_array().size());
      double min_score = 0.0;
      std::int64_t idx = 0;
      for (const auto& el : vocab->as_array()) {
        if (!el.is_array()) return make_error(Errc::Corrupt, "tokenizer: Unigram vocab entry not an array");
        const auto& pair = el.as_array();
        if (pair.size() != 2 || !pair[0].is_string() || !pair[1].is_number())
          return make_error(Errc::Corrupt, "tokenizer: Unigram vocab entry malformed");
        const double score = pair[1].as_number().f64;
        vmap.emplace(pair[0].as_string(), UnigramModel::Entry{idx, score});
        min_score = std::min(min_score, score);
        ++idx;
      }
      std::int64_t unk_id = -1;
      const j::Value* unk = m->find("unk_id");
      if (unk && !unk->is_null()) {
        if (!unk->is_number()) return make_error(Errc::Corrupt, "tokenizer: Unigram unk_id not a number");
        unk_id = num_to_i64(unk->as_number());
      }
      // HF's Unigram unk penalty is min_score - 10; an unknown character has no alternative segmentation.
      impl.unigram = UnigramModel(std::move(vmap), unk_id, min_score - 10.0);
      impl.model_kind = Impl::ModelKind::Unigram;
    } else {
      return make_error(Errc::Unsupported, "tokenizer: model '" + mtype + "' not implemented");
    }
  }

  // post_processor: ByteLevel (adds nothing on encode) or TemplateProcessing (Gemma BOS / UMT5 EOS).
  if (const j::Value* pp = root.find("post_processor"); pp && !pp->is_null()) {
    if (!pp->is_object()) return make_error(Errc::Corrupt, "tokenizer: post_processor not an object");
    const j::Value* ty = pp->find("type");
    if (!ty || !ty->is_string()) return make_error(Errc::Corrupt, "tokenizer: post_processor missing type");
    const std::string& pptype = ty->as_string();
    if (pptype == "ByteLevel") {
      // adds no special tokens on encode
    } else if (pptype == "TemplateProcessing") {
      const j::Value* special = pp->find("special_tokens");
      const j::Value* single = pp->find("single");
      if (!single || !single->is_array())
        return make_error(Errc::Corrupt, "tokenizer: TemplateProcessing single missing");
      for (const auto& part : single->as_array()) {
        if (!part.is_object()) return make_error(Errc::Corrupt, "tokenizer: template part not an object");
        if (const j::Value* sp = part.find("SpecialToken"); sp && sp->is_object()) {
          const j::Value* name = sp->find("id");
          if (!name || !name->is_string()) return make_error(Errc::Corrupt, "tokenizer: SpecialToken id missing");
          const j::Value* entry = special && special->is_object() ? special->find(name->as_string()) : nullptr;
          if (!entry || !entry->is_object())
            return make_error(Errc::Corrupt, "tokenizer: special_tokens entry missing for " + name->as_string());
          const j::Value* ids = entry->find("ids");
          if (!ids || !ids->is_array() || ids->as_array().size() != 1 || !ids->as_array()[0].is_number())
            return make_error(Errc::Unsupported, "tokenizer: special token must map to exactly one id");
          impl.single.push_back({true, num_to_i64(ids->as_array()[0].as_number())});
        } else if (const j::Value* sq = part.find("Sequence"); sq && sq->is_object()) {
          const j::Value* seqid = sq->find("id");
          if (!seqid || !seqid->is_string() || seqid->as_string() != "A")
            return make_error(Errc::Unsupported, "tokenizer: only Sequence A in the single template");
          impl.single.push_back({false, 0});
        } else {
          return make_error(Errc::Corrupt, "tokenizer: template part must be SpecialToken or Sequence");
        }
      }
      impl.has_template = true;
    } else {
      return make_error(Errc::Unsupported, "tokenizer: post_processor '" + pptype + "' not implemented");
    }
  }

  // added_tokens (matched literally, longest first; Qwen's and Gemma's are all normalized=false).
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
  const Impl& impl = *impl_;
  const std::u32string raw = unicode::decode_utf8(text);
  Encoding enc;

  std::u32string run;
  auto flush_run = [&]() {
    if (run.empty()) return;
    const std::u32string norm = impl.normalize(run);
    std::vector<std::u32string> pieces;
    switch (impl.pretok) {
      case Impl::PreTok::Qwen: pieces = split_qwen(norm, impl.marks_in_word); break;
      case Impl::PreTok::GemmaSplit: pieces = split_merged_with_previous(norm, impl.split_pattern); break;
      case Impl::PreTok::Metaspace:
        pieces = split_metaspace(norm, impl.metaspace_repl, impl.metaspace_prefix);
        break;
    }
    for (const auto& piece : pieces) {
      std::vector<std::int64_t> ids;
      if (impl.model_kind == Impl::ModelKind::Unigram) {
        ids = impl.unigram.encode_word(piece);
      } else if (impl.pretok == Impl::PreTok::Qwen) {
        ids = impl.bpe.encode_word(to_byte_level(piece));
      } else {
        ids = impl.bpe.encode_word(piece);
      }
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

  // TemplateProcessing wraps the whole encoded sequence (A) with special tokens when requested.
  if (add_special_tokens && impl.has_template) {
    std::vector<std::int64_t> out;
    out.reserve(enc.ids.size() + impl.single.size());
    for (const auto& part : impl.single) {
      if (part.special) {
        out.push_back(part.id);
      } else {
        out.insert(out.end(), enc.ids.begin(), enc.ids.end());
      }
    }
    enc.ids = std::move(out);
  }
  return enc;
}

Result<std::string> Tokenizer::decode(std::span<const std::int64_t> ids) const {
  const Impl& impl = *impl_;
  std::string out;
  std::u32string pending;
  auto flush = [&]() {
    if (pending.empty()) return;
    if (impl.pretok == Impl::PreTok::Qwen) {
      out += from_byte_level(pending);
    } else {
      out += unicode::encode_utf8(pending);
    }
    pending.clear();
  };
  for (std::int64_t id : ids) {
    std::string token;
    if (impl.model_kind == Impl::ModelKind::Bpe) {
      token = impl.bpe.token_for(id);
    }
    if (token.empty()) {
      // Added tokens are stored as UTF-8 text; special tokens decode to their literal form.
      for (const auto& t : impl.added) {
        if (t.id == id) { token = unicode::encode_utf8(t.content); break; }
      }
    }
    if (token.empty()) continue;
    if (impl.pretok == Impl::PreTok::Qwen && impl.model_kind == Impl::ModelKind::Bpe) {
      const auto cps = unicode::decode_utf8(token);
      pending.insert(pending.end(), cps.begin(), cps.end());
    } else {
      flush();
      out += token;
    }
  }
  flush();
  drop_incomplete_tail(out);
  return out;
}

}  // namespace zethus::tokenizers