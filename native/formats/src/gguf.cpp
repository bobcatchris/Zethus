#include "zethus/formats/gguf.hpp"

#include <algorithm>
#include <cstring>

#include "zethus/formats/json.hpp"
#include "zethus/formats/utf8.hpp"
#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/paths.hpp"

namespace zethus {

const char* gguf_type_name(std::uint32_t code) noexcept {
  switch (code) {
    case 0: return "F32";
    case 1: return "F16";
    case 2: return "Q4_0";
    case 3: return "Q4_1";
    case 6: return "Q5_0";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "I8";
    case 17: return "I16";
    case 18: return "I32";
    case 19: return "I64";
    case 20: return "F64";
    case 30: return "BF16";
    default: return "unknown";
  }
}

bool gguf_type_supported(std::uint32_t code) noexcept {
  return code == static_cast<std::uint32_t>(GgufType::F32) || code == static_cast<std::uint32_t>(GgufType::F16) ||
         code == static_cast<std::uint32_t>(GgufType::BF16) || code == static_cast<std::uint32_t>(GgufType::Q4_K) ||
         code == static_cast<std::uint32_t>(GgufType::Q6_K);
}

namespace {

Error corrupt(const std::string& what) { return make_error(Errc::Corrupt, "gguf: " + what); }

std::string shown(std::string_view name) {
  constexpr std::size_t kMax = 96;
  if (name.size() <= kMax) return json::escape(name);
  std::size_t cut = kMax;
  while (cut > 0 && (static_cast<unsigned char>(name[cut]) & 0xc0u) == 0x80u) --cut;  // do not split a code point
  return json::escape(name.substr(0, cut)) + "...";
}

unsigned long long ull(std::uint64_t v) { return static_cast<unsigned long long>(v); }

struct Cursor {
  std::span<const std::byte> bytes;
  std::uint64_t pos{0};
  std::uint64_t file_size{0};

  Result<std::span<const std::byte>> take(std::uint64_t n, const char* what) {
    if (!checked::range_within(pos, n, bytes.size())) {
      // When the prefix is the whole file, running out of bytes is corruption; when the caller
      // supplied only part of a larger file, it is the caller's mistake.
      if (bytes.size() >= file_size) return corrupt(strf("the file ends inside %s", what));
      return make_error(Errc::InvalidArgument, strf("gguf: the prefix ends inside %s", what));
    }
    auto out = bytes.subspan(static_cast<std::size_t>(pos), static_cast<std::size_t>(n));
    pos += n;
    return out;
  }
  template <class T>
  Result<T> integer(const char* what) {
    auto raw = take(sizeof(T), what);
    if (!raw) return std::move(raw).take_error();
    T v{};
    std::memcpy(&v, raw.value().data(), sizeof(T));
    return v;
  }
  Result<std::string> string(const GgufLimits& limits, const char* what) {
    auto len = integer<std::uint64_t>(what);
    if (!len) return std::move(len).take_error();
    if (len.value() > limits.max_string_bytes) {
      return make_error(Errc::LimitExceeded,
                        strf("gguf: a %s of %llu bytes exceeds the limit of %llu", what, ull(len.value()),
                             ull(limits.max_string_bytes)));
    }
    auto raw = take(len.value(), what);
    if (!raw) return std::move(raw).take_error();
    std::string out(reinterpret_cast<const char*>(raw.value().data()), raw.value().size());
    if (!is_valid_utf8(out)) return corrupt(strf("a %s is not valid UTF-8", what));
    return out;
  }
};

Result<void> skip_metadata_value(Cursor& cur, GgufMetadataType type, const GgufLimits& limits, int depth);

Result<void> skip_array_elements(Cursor& cur, GgufMetadataType elem, std::uint64_t count, const GgufLimits& limits,
                                 int depth) {
  if (count > limits.max_array_elements) {
    return make_error(Errc::LimitExceeded, strf("gguf: a metadata array of %llu elements exceeds the limit of %llu",
                                                ull(count), ull(limits.max_array_elements)));
  }
  for (std::uint64_t i = 0; i < count; ++i) {
    auto st = skip_metadata_value(cur, elem, limits, depth + 1);
    if (!st) return st;
  }
  return Status{};
}

Result<void> skip_metadata_value(Cursor& cur, GgufMetadataType type, const GgufLimits& limits, int depth) {
  if (depth > 8) return corrupt("metadata arrays are nested too deeply");
  switch (type) {
    case GgufMetadataType::UInt8:
    case GgufMetadataType::Int8:
    case GgufMetadataType::Bool: {
      auto r = cur.take(1, "a metadata value");
      return r ? Status{} : std::move(r).take_error();
    }
    case GgufMetadataType::UInt16:
    case GgufMetadataType::Int16: {
      auto r = cur.take(2, "a metadata value");
      return r ? Status{} : std::move(r).take_error();
    }
    case GgufMetadataType::UInt32:
    case GgufMetadataType::Int32:
    case GgufMetadataType::Float32: {
      auto r = cur.take(4, "a metadata value");
      return r ? Status{} : std::move(r).take_error();
    }
    case GgufMetadataType::UInt64:
    case GgufMetadataType::Int64:
    case GgufMetadataType::Float64: {
      auto r = cur.take(8, "a metadata value");
      return r ? Status{} : std::move(r).take_error();
    }
    case GgufMetadataType::String: {
      auto s = cur.string(limits, "metadata string");
      return s ? Status{} : std::move(s).take_error();
    }
    case GgufMetadataType::Array: {
      auto elem = cur.integer<std::uint32_t>("a metadata array element type");
      if (!elem) return std::move(elem).take_error();
      if (elem.value() > static_cast<std::uint32_t>(GgufMetadataType::Float64)) {
        return corrupt(strf("a metadata array has element type %u", elem.value()));
      }
      auto count = cur.integer<std::uint64_t>("a metadata array length");
      if (!count) return std::move(count).take_error();
      return skip_array_elements(cur, static_cast<GgufMetadataType>(elem.value()), count.value(), limits, depth);
    }
    default:
      return corrupt(strf("a metadata value has type %u", static_cast<std::uint32_t>(type)));
  }
}

Result<GgufMetadataValue> read_metadata_value(Cursor& cur, GgufMetadataType type, const GgufLimits& limits) {
  GgufMetadataValue v;
  v.type = type;
  switch (type) {
    case GgufMetadataType::UInt8: {
      auto r = cur.integer<std::uint8_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.u64 = r.value();
      return v;
    }
    case GgufMetadataType::Int8: {
      auto r = cur.integer<std::int8_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.i64 = r.value();
      v.u64 = static_cast<std::uint64_t>(r.value());
      return v;
    }
    case GgufMetadataType::UInt16: {
      auto r = cur.integer<std::uint16_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.u64 = r.value();
      return v;
    }
    case GgufMetadataType::Int16: {
      auto r = cur.integer<std::int16_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.i64 = r.value();
      v.u64 = static_cast<std::uint64_t>(r.value());
      return v;
    }
    case GgufMetadataType::UInt32: {
      auto r = cur.integer<std::uint32_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.u64 = r.value();
      return v;
    }
    case GgufMetadataType::Int32: {
      auto r = cur.integer<std::int32_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.i64 = r.value();
      v.u64 = static_cast<std::uint64_t>(r.value());
      return v;
    }
    case GgufMetadataType::Float32: {
      auto r = cur.integer<std::uint32_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      const std::uint32_t bits = r.value();
      float f;
      std::memcpy(&f, &bits, sizeof(f));
      v.f64 = f;
      return v;
    }
    case GgufMetadataType::Bool: {
      auto r = cur.integer<std::uint8_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      if (r.value() > 1) return corrupt("a bool metadata value is not 0 or 1");
      v.boolean = r.value() != 0;
      return v;
    }
    case GgufMetadataType::String: {
      auto s = cur.string(limits, "metadata string");
      if (!s) return std::move(s).take_error();
      v.text = std::move(s).value();
      return v;
    }
    case GgufMetadataType::UInt64: {
      auto r = cur.integer<std::uint64_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.u64 = r.value();
      return v;
    }
    case GgufMetadataType::Int64: {
      auto r = cur.integer<std::int64_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      v.i64 = r.value();
      v.u64 = static_cast<std::uint64_t>(r.value());
      return v;
    }
    case GgufMetadataType::Float64: {
      auto r = cur.integer<std::uint64_t>("a metadata value");
      if (!r) return std::move(r).take_error();
      const std::uint64_t bits = r.value();
      double d;
      std::memcpy(&d, &bits, sizeof(d));
      v.f64 = d;
      return v;
    }
    case GgufMetadataType::Array: {
      auto elem = cur.integer<std::uint32_t>("a metadata array element type");
      if (!elem) return std::move(elem).take_error();
      if (elem.value() > static_cast<std::uint32_t>(GgufMetadataType::Float64)) {
        return corrupt(strf("a metadata array has element type %u", elem.value()));
      }
      auto count = cur.integer<std::uint64_t>("a metadata array length");
      if (!count) return std::move(count).take_error();
      v.array_type = static_cast<GgufMetadataType>(elem.value());
      v.array_length = count.value();
      // Array payloads (tokenizer tables and the like) are skipped, not materialized: the engine
      // reads scalar and string metadata only.
      auto st = skip_array_elements(cur, v.array_type, count.value(), limits, 0);
      if (!st) return std::move(st).take_error();
      return v;
    }
    default:
      return corrupt(strf("a metadata value has type %u", static_cast<std::uint32_t>(type)));
  }
}

}  // namespace

// ------------------------------------------------------------------------------------------ index

const GgufTensorInfo* GgufIndex::find(std::string_view name) const {
  const auto it = by_name.find(name);
  return it == by_name.end() ? nullptr : &tensors[it->second];
}

const GgufMetadataValue* GgufIndex::find_metadata(std::string_view key) const {
  const auto it = metadata_by_key.find(key);
  return it == metadata_by_key.end() ? nullptr : &metadata[it->second].second;
}

std::optional<std::string_view> GgufIndex::metadata_string(std::string_view key) const {
  const GgufMetadataValue* v = find_metadata(key);
  if (v == nullptr || v->type != GgufMetadataType::String) return std::nullopt;
  return v->text;
}

std::optional<std::uint32_t> GgufIndex::metadata_u32(std::string_view key) const {
  const GgufMetadataValue* v = find_metadata(key);
  if (v == nullptr) return std::nullopt;
  switch (v->type) {
    case GgufMetadataType::UInt8:
    case GgufMetadataType::UInt16:
    case GgufMetadataType::UInt32:
    case GgufMetadataType::UInt64:
      if (v->u64 > 0xffffffffull) return std::nullopt;
      return static_cast<std::uint32_t>(v->u64);
    case GgufMetadataType::Int8:
    case GgufMetadataType::Int16:
    case GgufMetadataType::Int32:
    case GgufMetadataType::Int64:
      if (v->i64 < 0 || v->i64 > 0xffffffffll) return std::nullopt;
      return static_cast<std::uint32_t>(v->i64);
    default:
      return std::nullopt;
  }
}

// ---------------------------------------------------------------------------------------- parsing

Result<GgufIndex> parse_gguf_header(std::span<const std::byte> prefix, std::uint64_t file_size,
                                    const GgufLimits& limits) {
  Cursor cur{prefix, 0, file_size};
  auto magic = cur.take(4, "the magic");
  if (!magic) return std::move(magic).take_error();
  if (std::memcmp(magic.value().data(), "GGUF", 4) != 0) return corrupt("the magic is not 'GGUF'");

  auto version = cur.integer<std::uint32_t>("the version");
  if (!version) return std::move(version).take_error();
  if (version.value() != 2 && version.value() != 3) {
    return make_error(Errc::Unsupported, strf("gguf: version %u, which this loader does not read", version.value()));
  }
  auto tensor_count = cur.integer<std::uint64_t>("the tensor count");
  if (!tensor_count) return std::move(tensor_count).take_error();
  auto kv_count = cur.integer<std::uint64_t>("the metadata count");
  if (!kv_count) return std::move(kv_count).take_error();
  if (tensor_count.value() > limits.max_tensors) {
    return make_error(Errc::LimitExceeded, strf("gguf: %llu tensors exceeds the limit of %u", ull(tensor_count.value()),
                                                limits.max_tensors));
  }
  if (kv_count.value() > limits.max_metadata) {
    return make_error(Errc::LimitExceeded, strf("gguf: %llu metadata entries exceeds the limit of %u",
                                                ull(kv_count.value()), limits.max_metadata));
  }

  GgufIndex index;
  index.file_size = file_size;
  index.version = version.value();
  index.metadata.reserve(static_cast<std::size_t>(kv_count.value()));
  for (std::uint64_t i = 0; i < kv_count.value(); ++i) {
    auto key = cur.string(limits, "metadata key");
    if (!key) return std::move(key).take_error();
    if (key.value().empty()) return corrupt("a metadata key is empty");
    auto type_code = cur.integer<std::uint32_t>("a metadata value type");
    if (!type_code) return std::move(type_code).take_error();
    if (type_code.value() > static_cast<std::uint32_t>(GgufMetadataType::Float64)) {
      return corrupt(strf("metadata '%s' has value type %u", shown(key.value()).c_str(), type_code.value()));
    }
    auto value = read_metadata_value(cur, static_cast<GgufMetadataType>(type_code.value()), limits);
    if (!value) return std::move(value).take_error();
    if (index.metadata_by_key.count(key.value()) != 0) {
      return corrupt(strf("duplicate metadata key '%s'", shown(key.value()).c_str()));
    }
    index.metadata_by_key.emplace(key.value(), static_cast<std::uint32_t>(index.metadata.size()));
    index.metadata.emplace_back(std::move(key).value(), std::move(value).value());
  }

  if (const auto alignment = index.metadata_u32("general.alignment")) {
    if (*alignment == 0 || (*alignment & (*alignment - 1)) != 0 || *alignment > (1u << 20)) {
      return corrupt(strf("general.alignment is %u, not a power of two up to 1 MiB", *alignment));
    }
    index.alignment = *alignment;
  }

  index.tensors.reserve(static_cast<std::size_t>(tensor_count.value()));
  for (std::uint64_t i = 0; i < tensor_count.value(); ++i) {
    auto name = cur.string(limits, "tensor name");
    if (!name) return std::move(name).take_error();
    if (name.value().empty()) return corrupt("a tensor has an empty name");
    if (name.value().size() > limits.max_name_bytes) {
      return make_error(Errc::LimitExceeded, strf("gguf: a tensor name of %zu bytes exceeds the limit of %u",
                                                  name.value().size(), limits.max_name_bytes));
    }
    if (name.value().find('\0') != std::string::npos) {
      return corrupt(strf("tensor '%s' has a NUL byte in its name", shown(name.value()).c_str()));
    }
    auto n_dims = cur.integer<std::uint32_t>("a tensor dimension count");
    if (!n_dims) return std::move(n_dims).take_error();
    if (n_dims.value() > kMaxTensorRank) {
      return make_error(Errc::LimitExceeded, strf("gguf: tensor '%s' has rank %u, above the limit of %zu",
                                                  shown(name.value()).c_str(), n_dims.value(), kMaxTensorRank));
    }
    GgufTensorInfo t;
    t.name = std::move(name).value();
    t.rank = n_dims.value();
    for (std::uint32_t d = 0; d < n_dims.value(); ++d) {
      auto dim = cur.integer<std::uint64_t>("a tensor dimension");
      if (!dim) return std::move(dim).take_error();
      t.dims[d] = dim.value();
    }
    auto type_code = cur.integer<std::uint32_t>("a tensor type");
    if (!type_code) return std::move(type_code).take_error();
    if (!gguf_type_supported(type_code.value())) {
      return make_error(Errc::Unsupported,
                        strf("gguf: tensor '%s' has ggml type %s (%u), which this loader does not read",
                             shown(t.name).c_str(), gguf_type_name(type_code.value()), type_code.value()));
    }
    t.type = static_cast<GgufType>(type_code.value());
    auto offset = cur.integer<std::uint64_t>("a tensor offset");
    if (!offset) return std::move(offset).take_error();
    t.data_offset = offset.value();

    const auto count = checked::product(t.ne());
    if (!count) return corrupt(strf("tensor '%s': the shape overflows 64 bits", shown(t.name).c_str()));
    t.element_count = *count;
    if (t.type == GgufType::Q4_K || t.type == GgufType::Q6_K) {
      const bool q4 = t.type == GgufType::Q4_K;
      const std::uint64_t block_elems = q4 ? kQ4KBlockElements : kQ6KBlockElements;
      const std::uint64_t block_bytes = q4 ? kQ4KBlockBytes : kQ6KBlockBytes;
      const char* block_name = q4 ? "Q4_K" : "Q6_K";
      if (t.element_count % block_elems != 0) {
        return corrupt(strf("tensor '%s': %llu elements is not a whole number of 256-element %s blocks",
                            shown(t.name).c_str(), ull(t.element_count), block_name));
      }
      const auto bytes = checked::mul(t.element_count / block_elems, block_bytes);
      if (!bytes) return corrupt(strf("tensor '%s': the byte size overflows 64 bits", shown(t.name).c_str()));
      t.nbytes = *bytes;
    } else {
      // ggml type codes are not ABI dtype codes; map explicitly.
      const DType plain = t.type == GgufType::F32 ? DType::F32 : t.type == GgufType::F16 ? DType::F16 : DType::BF16;
      const auto bytes = checked::mul(t.element_count, dtype_size(plain));
      if (!bytes) return corrupt(strf("tensor '%s': the byte size overflows 64 bits", shown(t.name).c_str()));
      t.nbytes = *bytes;
    }
    index.tensors.push_back(std::move(t));
  }

  index.header_end = cur.pos;
  const auto data_offset = checked::align_up(cur.pos, index.alignment);
  if (!data_offset || *data_offset > file_size) {
    return corrupt(strf("the aligned data start %llu is beyond the file size %llu",
                        data_offset ? ull(*data_offset) : 0ull, ull(file_size)));
  }
  index.data_offset = *data_offset;
  index.data_size = file_size - *data_offset;

  std::sort(index.tensors.begin(), index.tensors.end(), [](const GgufTensorInfo& a, const GgufTensorInfo& b) {
    if (a.data_offset != b.data_offset) return a.data_offset < b.data_offset;
    if (a.nbytes != b.nbytes) return a.nbytes < b.nbytes;
    return a.name < b.name;
  });

  std::uint64_t expected_free = 0;
  const GgufTensorInfo* prev = nullptr;
  for (GgufTensorInfo& t : index.tensors) {
    const auto end = checked::add(t.data_offset, t.nbytes);
    if (!end || *end > index.data_size) {
      return corrupt(strf("tensor '%s' ends at data offset %llu, beyond the data region of %llu bytes",
                          shown(t.name).c_str(), end ? ull(*end) : 0ull, ull(index.data_size)));
    }
    if (t.data_offset < expected_free && t.nbytes != 0) {
      return corrupt(strf("tensor '%s' at data offset %llu overlaps tensor '%s'", shown(t.name).c_str(),
                          ull(t.data_offset), prev != nullptr ? shown(prev->name).c_str() : "?"));
    }
    expected_free = std::max(expected_free, *end);
    const auto file_offset = checked::add(index.data_offset, t.data_offset);
    if (!file_offset) return corrupt(strf("tensor '%s': the file offset overflows 64 bits", shown(t.name).c_str()));
    t.file_offset = *file_offset;
    prev = &t;
  }

  index.by_name.reserve(index.tensors.size());
  for (std::size_t i = 0; i < index.tensors.size(); ++i) {
    if (!index.by_name.emplace(index.tensors[i].name, static_cast<std::uint32_t>(i)).second) {
      return corrupt(strf("duplicate tensor name '%s'", shown(index.tensors[i].name).c_str()));
    }
  }
  return index;
}

// ----------------------------------------------------------------------------------------- Q6_K

namespace {

// One 210-byte block: ql[128] (low nibbles), qh[64] (high bit pairs), scales[16] (int8), d (fp16).
// The reconstruction follows ggml's dequantize_row_q6_K exactly, in float32 throughout:
//   for each 128-weight half, for l in [0,32):
//     q1 = (ql[l]    & 0xF) | ((qh[l] >> 0) & 3) << 4     -> y[l +  0], scale[l / 16 + 0]
//     q2 = (ql[l+32] & 0xF) | ((qh[l] >> 2) & 3) << 4     -> y[l + 32], scale[l / 16 + 2]
//     q3 = (ql[l]    >>  4) | ((qh[l] >> 4) & 3) << 4     -> y[l + 64], scale[l / 16 + 4]
//     q4 = (ql[l+32] >>  4) | ((qh[l] >> 6) & 3) << 4     -> y[l + 96], scale[l / 16 + 6]
//   y = (d * sc) * (q - 32), no FMA contraction into a different rounding.
template <class Out, class Convert>
Status dequantize_q6_k_impl(std::span<const std::byte> blocks, std::span<Out> out, Convert convert) {
  if (blocks.size() % kQ6KBlockBytes != 0) {
    return make_error(Errc::InvalidArgument,
                      strf("dequantize_q6_k: %zu bytes is not a whole number of 210-byte blocks", blocks.size()));
  }
  const std::uint64_t block_count = blocks.size() / kQ6KBlockBytes;
  if (out.size() != block_count * kQ6KBlockElements) {
    return make_error(Errc::InvalidArgument,
                      strf("dequantize_q6_k: %llu blocks need %llu outputs, got %zu", ull(block_count),
                           ull(block_count * kQ6KBlockElements), out.size()));
  }
  const std::uint8_t* base = reinterpret_cast<const std::uint8_t*>(blocks.data());
  for (std::uint64_t b = 0; b < block_count; ++b) {
    const std::uint8_t* block = base + b * kQ6KBlockBytes;
    const std::uint8_t* ql = block;
    const std::uint8_t* qh = block + 128;
    const auto* sc = reinterpret_cast<const std::int8_t*>(block + 192);
    std::uint16_t d_bits;
    std::memcpy(&d_bits, block + 208, sizeof(d_bits));
    const float d = f16_to_f32(d_bits);
    Out* y = out.data() + b * kQ6KBlockElements;
    for (int half = 0; half < 2; ++half) {
      const std::uint8_t* hql = ql + half * 64;
      const std::uint8_t* hqh = qh + half * 32;
      const std::int8_t* hsc = sc + half * 8;
      Out* hy = y + half * 128;
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const std::int32_t q1 = (hql[l] & 0x0f) | (((hqh[l] >> 0) & 0x03) << 4);
        const std::int32_t q2 = (hql[l + 32] & 0x0f) | (((hqh[l] >> 2) & 0x03) << 4);
        const std::int32_t q3 = (hql[l] >> 4) | (((hqh[l] >> 4) & 0x03) << 4);
        const std::int32_t q4 = (hql[l + 32] >> 4) | (((hqh[l] >> 6) & 0x03) << 4);
        hy[l + 0] = convert((d * static_cast<float>(hsc[is + 0])) * static_cast<float>(q1 - 32));
        hy[l + 32] = convert((d * static_cast<float>(hsc[is + 2])) * static_cast<float>(q2 - 32));
        hy[l + 64] = convert((d * static_cast<float>(hsc[is + 4])) * static_cast<float>(q3 - 32));
        hy[l + 96] = convert((d * static_cast<float>(hsc[is + 6])) * static_cast<float>(q4 - 32));
      }
    }
  }
  return Status{};
}

}  // namespace

Status dequantize_q6_k(std::span<const std::byte> blocks, std::span<float> out) {
  return dequantize_q6_k_impl(blocks, out, [](float v) { return v; });
}

Status dequantize_q6_k_bf16(std::span<const std::byte> blocks, std::span<std::uint16_t> out) {
  return dequantize_q6_k_impl(blocks, out, [](float v) { return f32_to_bf16(v); });
}

Status dequantize_q6_k_f16(std::span<const std::byte> blocks, std::span<std::uint16_t> out) {
  return dequantize_q6_k_impl(blocks, out, [](float v) { return f32_to_f16(v); });
}

// ----------------------------------------------------------------------------------------- Q4_K

namespace {

// ggml's get_scale_min_k4: the 12 packed bytes hold eight 6-bit (scale, min) pairs. This is the
// same unpack the reference dequantize_row_q4_K uses; the bit positions below are its exact ones.
void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) noexcept {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// One 144-byte block: fp16 d (offset 0), fp16 dmin (offset 2), scales[12] (offset 4), qs[128]
// (offset 16). Four 64-weight super-blocks, each using two unpacked (scale, min) pairs:
//   w[l] = d * sc * nibble - dmin * mn, computed in float32 with no intermediate rounding.
template <class Out, class Convert>
Status dequantize_q4_k_impl(std::span<const std::byte> blocks, std::span<Out> out, Convert convert) {
  if (blocks.size() % kQ4KBlockBytes != 0) {
    return make_error(Errc::InvalidArgument,
                      strf("dequantize_q4_k: %zu bytes is not a whole number of 144-byte blocks", blocks.size()));
  }
  const std::uint64_t block_count = blocks.size() / kQ4KBlockBytes;
  if (out.size() != block_count * kQ4KBlockElements) {
    return make_error(Errc::InvalidArgument,
                      strf("dequantize_q4_k: %llu blocks need %llu outputs, got %zu", ull(block_count),
                           ull(block_count * kQ4KBlockElements), out.size()));
  }
  const auto* base = reinterpret_cast<const std::uint8_t*>(blocks.data());
  for (std::uint64_t b = 0; b < block_count; ++b) {
    const std::uint8_t* block = base + b * kQ4KBlockBytes;
    std::uint16_t d_bits, min_bits;
    std::memcpy(&d_bits, block, sizeof(d_bits));
    std::memcpy(&min_bits, block + 2, sizeof(min_bits));
    const float d = f16_to_f32(d_bits);
    const float min = f16_to_f32(min_bits);
    const std::uint8_t* scales = block + 4;
    const std::uint8_t* q = block + 16;
    Out* y = out.data() + b * kQ4KBlockElements;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
      std::uint8_t sc, m;
      get_scale_min_k4(is + 0, scales, sc, m);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = min * static_cast<float>(m);
      get_scale_min_k4(is + 1, scales, sc, m);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = min * static_cast<float>(m);
      for (int l = 0; l < 32; ++l) y[j + l] = convert(d1 * static_cast<float>(q[l] & 0x0f) - m1);
      for (int l = 0; l < 32; ++l) y[j + 32 + l] = convert(d2 * static_cast<float>(q[l] >> 4) - m2);
      q += 32;
      is += 2;
    }
  }
  return Status{};
}

}  // namespace

Status dequantize_q4_k(std::span<const std::byte> blocks, std::span<float> out) {
  return dequantize_q4_k_impl(blocks, out, [](float v) { return v; });
}

Status dequantize_q4_k_bf16(std::span<const std::byte> blocks, std::span<std::uint16_t> out) {
  return dequantize_q4_k_impl(blocks, out, [](float v) { return f32_to_bf16(v); });
}

Status dequantize_q4_k_f16(std::span<const std::byte> blocks, std::span<std::uint16_t> out) {
  return dequantize_q4_k_impl(blocks, out, [](float v) { return f32_to_f16(v); });
}

// ------------------------------------------------------------------------------------------- file

Result<GgufFile> GgufFile::open(const std::filesystem::path& path, const GgufLimits& limits) {
  auto mapped = MappedFile::open(path);
  if (!mapped) return std::move(mapped).take_error();
  std::shared_ptr<const MappedFile> file = std::move(mapped).value();
  auto index = parse_gguf_header(file->bytes(), file->size(), limits);
  if (!index) {
    Error e = std::move(index).take_error();
    e.message = path_to_utf8(path) + ": " + e.message;
    return e;
  }
  return GgufFile(std::move(file), std::move(index).value());
}

Result<std::span<const std::byte>> GgufFile::tensor_bytes(const GgufTensorInfo& tensor) const {
  if (!file_) return make_error(Errc::Internal, "the checkpoint mapping is closed; no tensor is read from it");
  const GgufTensorInfo* indexed = index_.find(tensor.name);
  if (indexed == nullptr || indexed->file_offset != tensor.file_offset || indexed->nbytes != tensor.nbytes) {
    return make_error(Errc::InvalidArgument, strf("tensor '%s' is not a tensor of %s", shown(tensor.name).c_str(),
                                                  path_to_utf8(path()).c_str()));
  }
  if (!checked::range_within(indexed->file_offset, indexed->nbytes, file_->size())) {
    return make_error(Errc::Internal, "tensor extent lies outside the mapping");
  }
  return file_->bytes().subspan(static_cast<std::size_t>(indexed->file_offset),
                                static_cast<std::size_t>(indexed->nbytes));
}

Status GgufFile::copy_tensor_range(const GgufTensorInfo& tensor, std::uint64_t offset, std::span<std::byte> dst) const {
  auto bytes = tensor_bytes(tensor);
  if (!bytes) return std::move(bytes).take_error();
  if (!checked::range_within(offset, dst.size(), bytes.value().size())) {
    return make_error(Errc::InvalidArgument,
                      strf("range [%llu, +%zu) is outside tensor '%s' of %zu bytes", ull(offset), dst.size(),
                           shown(tensor.name).c_str(), bytes.value().size()));
  }
  if (!dst.empty()) std::memcpy(dst.data(), bytes.value().data() + offset, dst.size());
  return Status{};
}

}  // namespace zethus
