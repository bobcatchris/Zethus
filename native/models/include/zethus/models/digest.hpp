// Content-independent and content digests used to pin a checkpoint file in a manifest.
//
//   tensor_table_digest   SHA-256 over the file's tensor table: for every tensor in byte-wise name
//                         order, u32le(len(name)) name u8(len(dtype)) dtype u8(rank) rank x u64le(dim)
//                         u64le(nbytes). It proves the structure (names, types, shapes, sizes) without
//                         reading the weights, so it is cheap for a 20 GB file.
//   binding_table_digest  SHA-256 over the binding a key rule produced: for every binding in target
//                         order, u32le(len(target)) target u32le(len(source)) source.
//   file_digest           SHA-256 of the whole file, streamed in bounded blocks.
//
// The two table digests are specified byte for byte so an independent implementation (the Python
// oracle in native/tests/oracle) can reproduce them from the safetensors header alone.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

#include "zethus/formats/gguf.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/models/binding.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::models {

std::string tensor_table_digest(const SafetensorsIndex& index);
std::string binding_table_digest(const BindingSet& bindings, const SafetensorsIndex& index);

// The GGUF twins. The tensor table digest follows the same byte layout, with the ggml type name
// where the dtype name goes and the dimensions in row-major order (the order the loader reads
// them; a GGUF header stores them fastest-first). The binding is the identity binding the GGUF
// loader applies: every tensor under its own name, except the ones `skipped` counts (the
// embeddings connectors embedded in the file, which the family loads from their own files).
std::string gguf_tensor_table_digest(const GgufIndex& index);
std::string gguf_binding_table_digest(const GgufIndex& index, std::uint32_t& binding_count, std::uint32_t& skipped);

// progress is called with (bytes hashed so far, total bytes) after every block; it may be empty.
using ProgressFn = std::function<void(std::uint64_t done, std::uint64_t total)>;
Result<std::string> file_digest(const std::filesystem::path& path, const ProgressFn& progress = {});

}  // namespace zethus::models
