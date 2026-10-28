// Builders for synthetic safetensors files. Real checkpoints are far too large to commit (and are
// gitignored), so every format test generates its input.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"

namespace fixtures {

struct XorShift {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<std::uint32_t>(s >> 16);
  }
  std::uint32_t below(std::uint32_t n) { return n == 0 ? 0 : next() % n; }
};

inline std::vector<std::uint8_t> pattern(std::size_t n, std::uint32_t seed) {
  std::vector<std::uint8_t> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<std::uint8_t>((i * 131u + seed * 17u + (i >> 8)) & 0xffu);
  return v;
}

struct Tensor {
  std::string name;
  zethus::DType dtype{zethus::DType::F32};
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> data;
};

// A tensor whose data is a deterministic pattern of exactly the size its shape and dtype need.
inline Tensor make_tensor(std::string name, zethus::DType dtype, std::vector<std::uint64_t> shape, std::uint32_t seed = 1) {
  std::uint64_t count = 1;
  for (auto d : shape) count *= d;
  Tensor t;
  t.name = std::move(name);
  t.dtype = dtype;
  t.shape = std::move(shape);
  t.data = pattern(static_cast<std::size_t>(count * zethus::dtype_size(dtype)), seed);
  return t;
}

using Metadata = std::vector<std::pair<std::string, std::string>>;

inline std::string dims_text(const std::vector<std::uint64_t>& shape) {
  std::string out;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(shape[i]);
  }
  return out;
}

// Header JSON for tensors laid out back to back in the given order.
inline std::string header_json(const std::vector<Tensor>& tensors, const Metadata& meta = {}) {
  std::string h = "{";
  bool first = true;
  if (!meta.empty()) {
    h += "\"__metadata__\":{";
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (i) h += ",";
      h += "\"" + zethus::json::escape(meta[i].first) + "\":\"" + zethus::json::escape(meta[i].second) + "\"";
    }
    h += "}";
    first = false;
  }
  std::uint64_t off = 0;
  for (const Tensor& t : tensors) {
    if (!first) h += ",";
    first = false;
    h += "\"" + zethus::json::escape(t.name) + "\":{\"dtype\":\"" + zethus::dtype_name(t.dtype) + "\",\"shape\":[" +
         dims_text(t.shape) + "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
    off += t.data.size();
  }
  h += "}";
  return h;
}

inline void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
}

// [u64 length][header, padded with spaces to a multiple of 8][data]
inline std::vector<std::uint8_t> assemble(std::string header, std::span<const std::uint8_t> data, bool pad_to_8 = true) {
  while (pad_to_8 && header.size() % 8 != 0) header.push_back(' ');
  std::vector<std::uint8_t> out;
  append_u64_le(out, header.size());
  out.insert(out.end(), header.begin(), header.end());
  out.insert(out.end(), data.begin(), data.end());
  return out;
}

inline std::vector<std::uint8_t> concat_data(const std::vector<Tensor>& tensors) {
  std::vector<std::uint8_t> data;
  for (const Tensor& t : tensors) data.insert(data.end(), t.data.begin(), t.data.end());
  return data;
}

inline std::vector<std::uint8_t> build_file(const std::vector<Tensor>& tensors, const Metadata& meta = {}) {
  return assemble(header_json(tensors, meta), concat_data(tensors));
}

inline std::span<const std::byte> as_bytes(const std::vector<std::uint8_t>& v) {
  return {reinterpret_cast<const std::byte*>(v.data()), v.size()};
}

}  // namespace fixtures
