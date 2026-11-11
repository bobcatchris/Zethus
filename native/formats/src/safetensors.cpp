#include "zethus/formats/safetensors.hpp"

#include <algorithm>
#include <cstring>

#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus {

namespace {

constexpr std::uint64_t kMaxChunkRanges = 1ull << 22;

Error corrupt(const std::string& what) { return make_error(Errc::Corrupt, "safetensors: " + what); }

// A name for an error message: escaped, and cut so a hostile 4 KiB name cannot flood a log.
std::string shown(std::string_view name) {
  constexpr std::size_t kMax = 96;
  if (name.size() <= kMax) return json::escape(name);
  std::size_t cut = kMax;
  while (cut > 0 && (static_cast<unsigned char>(name[cut]) & 0xc0u) == 0x80u) --cut;  // do not split a code point
  return json::escape(name.substr(0, cut)) + "...";
}

unsigned long long ull(std::uint64_t v) { return static_cast<unsigned long long>(v); }

Result<TensorInfo> parse_tensor_entry(const std::string& name, const json::Value& value,
                                      const SafetensorsLimits& limits) {
  if (name.empty()) return corrupt("a tensor has an empty name");
  if (name.size() > limits.max_name_bytes) {
    return make_error(Errc::LimitExceeded, strf("safetensors: a tensor name of %zu bytes exceeds the limit of %u",
                                                name.size(), limits.max_name_bytes));
  }
  if (name.find('\0') != std::string::npos) {
    return corrupt(strf("tensor '%s' has a NUL byte in its name", shown(name).c_str()));
  }
  if (!value.is_object()) return corrupt(strf("entry '%s' is not an object", shown(name).c_str()));

  const json::Value* dtype = nullptr;
  const json::Value* shape = nullptr;
  const json::Value* offsets = nullptr;
  for (const json::Member& field : value.as_object()) {
    if (field.key == "dtype") {
      dtype = &field.value;
    } else if (field.key == "shape") {
      shape = &field.value;
    } else if (field.key == "data_offsets") {
      offsets = &field.value;
    } else {
      return corrupt(strf("tensor '%s' has the unexpected field '%s'", shown(name).c_str(), shown(field.key).c_str()));
    }
  }
  if (dtype == nullptr || shape == nullptr || offsets == nullptr) {
    return corrupt(strf("tensor '%s' must have the fields dtype, shape and data_offsets", shown(name).c_str()));
  }
  if (!dtype->is_string()) return corrupt(strf("tensor '%s': dtype is not a string", shown(name).c_str()));
  if (!shape->is_array()) return corrupt(strf("tensor '%s': shape is not an array", shown(name).c_str()));
  if (!offsets->is_array() || offsets->as_array().size() != 2) {
    return corrupt(strf("tensor '%s': data_offsets must be an array of two integers", shown(name).c_str()));
  }

  TensorInfo t;
  t.name = name;
  const auto parsed_dtype = dtype_from_name(dtype->as_string());
  if (!parsed_dtype) {
    return make_error(Errc::Unsupported, strf("safetensors: tensor '%s' has dtype '%s', which this loader does not read",
                                              shown(name).c_str(), shown(dtype->as_string()).c_str()));
  }
  t.dtype = *parsed_dtype;

  const auto& dims = shape->as_array();
  if (dims.size() > kMaxTensorRank) {
    return make_error(Errc::LimitExceeded, strf("safetensors: tensor '%s' has rank %zu, above the limit of %zu",
                                                shown(name).c_str(), dims.size(), kMaxTensorRank));
  }
  t.rank = static_cast<std::uint32_t>(dims.size());
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (!dims[i].is_number() || !dims[i].as_number().fits_u64) {
      return corrupt(strf("tensor '%s': shape entry %zu is not a non-negative integer", shown(name).c_str(), i));
    }
    t.dims[i] = dims[i].as_number().u64;
  }

  const auto count = checked::product(t.shape());
  if (!count) return corrupt(strf("tensor '%s': the shape overflows 64 bits", shown(name).c_str()));
  t.element_count = *count;
  const auto bytes = checked::mul(t.element_count, dtype_size(t.dtype));
  if (!bytes) return corrupt(strf("tensor '%s': the byte size overflows 64 bits", shown(name).c_str()));
  t.nbytes = *bytes;

  const auto& off = offsets->as_array();
  for (std::size_t i = 0; i < 2; ++i) {
    if (!off[i].is_number() || !off[i].as_number().fits_u64) {
      return corrupt(strf("tensor '%s': data_offsets entry %zu is not a non-negative integer", shown(name).c_str(), i));
    }
  }
  t.data_begin = off[0].as_number().u64;
  t.data_end = off[1].as_number().u64;
  if (t.data_end < t.data_begin) {
    return corrupt(strf("tensor '%s': data_offsets [%llu, %llu] are reversed", shown(name).c_str(), ull(t.data_begin),
                        ull(t.data_end)));
  }
  if (t.data_end - t.data_begin != t.nbytes) {
    return corrupt(strf("tensor '%s': data_offsets span %llu bytes but its shape and dtype need %llu",
                        shown(name).c_str(), ull(t.data_end - t.data_begin), ull(t.nbytes)));
  }
  return t;
}

}  // namespace

// ------------------------------------------------------------------------------------------ index

const TensorInfo* SafetensorsIndex::find(std::string_view name) const {
  const auto it = by_name.find(name);
  return it == by_name.end() ? nullptr : &tensors[it->second];
}

const std::string* SafetensorsIndex::find_metadata(std::string_view key) const {
  for (const auto& kv : metadata) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

bool SafetensorsIndex::is_naturally_aligned(const TensorInfo& t) const noexcept {
  const std::size_t size = dtype_size(t.dtype);
  return size == 0 || t.file_offset % size == 0;
}

// ---------------------------------------------------------------------------------------- parsing

Result<SafetensorsIndex> parse_safetensors_header(std::span<const std::byte> prefix, std::uint64_t file_size,
                                                  const SafetensorsLimits& limits) {
  if (file_size < 8) {
    return corrupt(strf("the file is %llu bytes, shorter than the 8-byte header length", ull(file_size)));
  }
  if (prefix.size() < 8) return make_error(Errc::InvalidArgument, "safetensors: fewer than 8 bytes supplied");

  std::uint64_t header_len = 0;
  for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | static_cast<std::uint8_t>(prefix[static_cast<std::size_t>(i)]);
  if (header_len == 0) return corrupt("the header length is 0");
  if (header_len > limits.max_header_bytes) {
    return make_error(Errc::LimitExceeded, strf("safetensors: the header claims %llu bytes, above the limit of %llu",
                                                ull(header_len), ull(limits.max_header_bytes)));
  }
  const auto data_offset = checked::add(8, header_len);
  if (!data_offset || *data_offset > file_size) {
    return corrupt(strf("the header claims %llu bytes but the file has only %llu", ull(header_len), ull(file_size)));
  }
  if (*data_offset > prefix.size()) {
    return make_error(Errc::InvalidArgument,
                      strf("safetensors: %zu bytes supplied but the header ends at byte %llu", prefix.size(), ull(*data_offset)));
  }

  const std::string_view text(reinterpret_cast<const char*>(prefix.data()) + 8, static_cast<std::size_t>(header_len));
  if (text.front() != '{') return corrupt("the header does not start with '{'");
  auto doc = json::parse(text, limits.json);
  if (!doc) {
    Error e = std::move(doc).take_error();
    e.message = "safetensors: header " + e.message;
    return e;
  }
  if (!doc.value().is_object()) return corrupt("the header is not a JSON object");

  SafetensorsIndex index;
  index.file_size = file_size;
  index.header_length = header_len;
  index.data_offset = *data_offset;
  index.data_size = file_size - *data_offset;

  const auto& members = doc.value().as_object();
  index.tensors.reserve(members.size());
  for (const json::Member& m : members) {
    if (m.key == "__metadata__") {
      if (m.value.is_null()) continue;
      if (!m.value.is_object()) return corrupt("__metadata__ must be an object of strings");
      for (const json::Member& kv : m.value.as_object()) {
        if (!kv.value.is_string()) {
          return corrupt(strf("__metadata__ entry '%s' is not a string", shown(kv.key).c_str()));
        }
        index.metadata.emplace_back(kv.key, kv.value.as_string());
      }
      continue;
    }
    if (index.tensors.size() >= limits.max_tensors) {
      return make_error(Errc::LimitExceeded, strf("safetensors: more than %u tensors", limits.max_tensors));
    }
    auto t = parse_tensor_entry(m.key, m.value, limits);
    if (!t) return std::move(t).take_error();
    index.tensors.push_back(std::move(t).value());
  }

  std::sort(index.tensors.begin(), index.tensors.end(), [](const TensorInfo& a, const TensorInfo& b) {
    if (a.data_begin != b.data_begin) return a.data_begin < b.data_begin;
    if (a.data_end != b.data_end) return a.data_end < b.data_end;
    return a.name < b.name;
  });

  std::uint64_t expected = 0;
  const TensorInfo* prev = nullptr;
  for (TensorInfo& t : index.tensors) {
    if (t.data_end > index.data_size) {
      return corrupt(strf("tensor '%s' ends at data offset %llu, beyond the data region of %llu bytes",
                          shown(t.name).c_str(), ull(t.data_end), ull(index.data_size)));
    }
    if (t.data_begin < expected) {
      return corrupt(strf("tensor '%s' [%llu, %llu) overlaps tensor '%s' [%llu, %llu)", shown(t.name).c_str(),
                          ull(t.data_begin), ull(t.data_end), prev != nullptr ? shown(prev->name).c_str() : "?",
                          prev != nullptr ? ull(prev->data_begin) : 0ull, prev != nullptr ? ull(prev->data_end) : 0ull));
    }
    if (t.data_begin > expected) {
      return corrupt(strf("a gap of %llu bytes before tensor '%s' at data offset %llu: the data region must be fully "
                          "described by the header",
                          ull(t.data_begin - expected), shown(t.name).c_str(), ull(t.data_begin)));
    }
    expected = t.data_end;
    t.file_offset = index.data_offset + t.data_begin;
    prev = &t;
  }
  if (expected != index.data_size) {
    return corrupt(strf("%llu trailing bytes of the data region are not described by any tensor", ull(index.data_size - expected)));
  }

  index.by_name.reserve(index.tensors.size());
  for (std::size_t i = 0; i < index.tensors.size(); ++i) {
    index.by_name.emplace(index.tensors[i].name, static_cast<std::uint32_t>(i));
  }
  return index;
}

Result<std::vector<ByteRange>> plan_chunks(const TensorInfo& tensor, std::uint64_t max_chunk_bytes, std::uint64_t unit_bytes) {
  const std::uint64_t unit = unit_bytes != 0 ? unit_bytes : dtype_size(tensor.dtype);
  if (unit == 0) return make_error(Errc::InvalidArgument, "plan_chunks: the tensor has no element size");
  if (tensor.nbytes % unit != 0) {
    return make_error(Errc::InvalidArgument, strf("plan_chunks: %llu bytes are not a whole number of %llu-byte units",
                                                  ull(tensor.nbytes), ull(unit)));
  }
  if (max_chunk_bytes < unit) {
    return make_error(Errc::InvalidArgument, strf("plan_chunks: a chunk limit of %llu bytes is smaller than one %llu-byte unit",
                                                  ull(max_chunk_bytes), ull(unit)));
  }
  const std::uint64_t chunk = max_chunk_bytes - (max_chunk_bytes % unit);
  const std::uint64_t count = tensor.nbytes / chunk + (tensor.nbytes % chunk != 0 ? 1 : 0);
  if (count > kMaxChunkRanges) {
    return make_error(Errc::LimitExceeded, strf("plan_chunks: %llu bytes in chunks of %llu would need %llu ranges",
                                                ull(tensor.nbytes), ull(chunk), ull(count)));
  }
  std::vector<ByteRange> ranges;
  ranges.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t offset = 0; offset < tensor.nbytes; offset += chunk) {
    ranges.push_back({offset, std::min(chunk, tensor.nbytes - offset)});
  }
  return ranges;
}

// ------------------------------------------------------------------------------------------- file

Result<SafetensorsFile> SafetensorsFile::open(const std::filesystem::path& path, const SafetensorsLimits& limits) {
  auto mapped = MappedFile::open(path);
  if (!mapped) return std::move(mapped).take_error();
  std::shared_ptr<const MappedFile> file = std::move(mapped).value();
  auto index = parse_safetensors_header(file->bytes(), file->size(), limits);
  if (!index) {
    Error e = std::move(index).take_error();
    e.message = path_to_utf8(path) + ": " + e.message;
    return e;
  }
  return SafetensorsFile(std::move(file), std::move(index).value());
}

Result<std::span<const std::byte>> SafetensorsFile::tensor_bytes(const TensorInfo& tensor) const {
  if (!file_) return make_error(Errc::Internal, "the checkpoint mapping is closed; no tensor is read from it");
  const TensorInfo* indexed = index_.find(tensor.name);
  if (indexed == nullptr || indexed->file_offset != tensor.file_offset || indexed->nbytes != tensor.nbytes) {
    return make_error(Errc::InvalidArgument, strf("tensor '%s' is not a tensor of %s", shown(tensor.name).c_str(),
                                                  path_to_utf8(path()).c_str()));
  }
  if (!checked::range_within(indexed->file_offset, indexed->nbytes, file_->size())) {
    return make_error(Errc::Internal, "tensor extent lies outside the mapping");
  }
  return file_->bytes().subspan(static_cast<std::size_t>(indexed->file_offset), static_cast<std::size_t>(indexed->nbytes));
}

Status SafetensorsFile::copy_tensor_range(const TensorInfo& tensor, std::uint64_t offset, std::span<std::byte> dst) const {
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
