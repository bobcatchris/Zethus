#include "zethus/models/digest.hpp"

#include <algorithm>
#include <cstdio>
#include <vector>

#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::models {

namespace {

void put_text(Sha256& h, const std::string& s) { h.update(s.data(), s.size()); }

}  // namespace

std::string tensor_table_digest(const SafetensorsIndex& index) {
  std::vector<const TensorInfo*> sorted;
  sorted.reserve(index.tensors.size());
  for (const TensorInfo& t : index.tensors) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(), [](const TensorInfo* a, const TensorInfo* b) { return a->name < b->name; });

  Sha256 h;
  for (const TensorInfo* t : sorted) {
    h.update_u32_le(static_cast<std::uint32_t>(t->name.size()));
    put_text(h, t->name);
    const std::string dtype = dtype_name(t->dtype);
    h.update_u8(static_cast<std::uint8_t>(dtype.size()));
    put_text(h, dtype);
    h.update_u8(static_cast<std::uint8_t>(t->rank));
    for (std::uint32_t d = 0; d < t->rank; ++d) h.update_u64_le(t->dims[d]);
    h.update_u64_le(t->nbytes);
  }
  return digest_hex(h.finish());
}

std::string binding_table_digest(const BindingSet& bindings, const SafetensorsIndex& index) {
  Sha256 h;
  for (const Binding& b : bindings.bindings) {
    const std::string& source = index.tensors[b.tensor].name;
    h.update_u32_le(static_cast<std::uint32_t>(b.target.size()));
    put_text(h, b.target);
    h.update_u32_le(static_cast<std::uint32_t>(source.size()));
    put_text(h, source);
  }
  return digest_hex(h.finish());
}

std::string gguf_tensor_table_digest(const GgufIndex& index) {
  std::vector<const GgufTensorInfo*> sorted;
  sorted.reserve(index.tensors.size());
  for (const GgufTensorInfo& t : index.tensors) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(), [](const GgufTensorInfo* a, const GgufTensorInfo* b) { return a->name < b->name; });

  Sha256 h;
  for (const GgufTensorInfo* t : sorted) {
    h.update_u32_le(static_cast<std::uint32_t>(t->name.size()));
    put_text(h, t->name);
    const std::string dtype = gguf_type_name(static_cast<std::uint32_t>(t->type));
    h.update_u8(static_cast<std::uint8_t>(dtype.size()));
    put_text(h, dtype);
    h.update_u8(static_cast<std::uint8_t>(t->rank));
    for (std::uint32_t d = 0; d < t->rank; ++d) h.update_u64_le(t->row_major_dim(d));
    h.update_u64_le(t->nbytes);
  }
  return digest_hex(h.finish());
}

namespace {

// The tensors of a GGUF transformer the loader does not bind: the two embeddings connectors the
// file embeds, which the family loads from their own int8 ConvRot files.
bool gguf_tensor_skipped(const GgufTensorInfo& t) {
  return t.name.starts_with("video_embeddings_connector.") || t.name.starts_with("audio_embeddings_connector.");
}

}  // namespace

std::string gguf_binding_table_digest(const GgufIndex& index, std::uint32_t& binding_count, std::uint32_t& skipped) {
  std::vector<const GgufTensorInfo*> bound;
  bound.reserve(index.tensors.size());
  skipped = 0;
  for (const GgufTensorInfo& t : index.tensors) {
    if (gguf_tensor_skipped(t)) {
      ++skipped;
    } else {
      bound.push_back(&t);
    }
  }
  std::sort(bound.begin(), bound.end(), [](const GgufTensorInfo* a, const GgufTensorInfo* b) { return a->name < b->name; });
  binding_count = static_cast<std::uint32_t>(bound.size());

  Sha256 h;
  for (const GgufTensorInfo* t : bound) {
    h.update_u32_le(static_cast<std::uint32_t>(t->name.size()));
    put_text(h, t->name);
    h.update_u32_le(static_cast<std::uint32_t>(t->name.size()));
    put_text(h, t->name);
  }
  return digest_hex(h.finish());
}

Result<std::string> file_digest(const std::filesystem::path& path, const ProgressFn& progress) {
  std::error_code ec;
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) {
    return make_error(ec == std::errc::no_such_file_or_directory ? Errc::NotFound : Errc::Io,
                      strf("cannot read the size of '%s': %s", path_to_utf8(path).c_str(), ec.message().c_str()));
  }

  std::FILE* f = nullptr;
#if defined(_WIN32)
  if (_wfopen_s(&f, path.c_str(), L"rb") != 0) f = nullptr;
#else
  f = std::fopen(path.c_str(), "rb");
#endif
  if (f == nullptr) {
    return make_error(Errc::Io, strf("cannot open '%s' for reading: %s", path_to_utf8(path).c_str(),
                                     os_error_text(last_os_error()).c_str()));
  }

  std::vector<std::uint8_t> block(8u << 20);
  Sha256 h;
  std::uint64_t done = 0;
  for (;;) {
    const std::size_t got = std::fread(block.data(), 1, block.size(), f);
    if (got > 0) {
      h.update(block.data(), got);
      done += got;
      if (progress) progress(done, size);
    }
    if (got < block.size()) {
      const bool failed = std::ferror(f) != 0;
      std::fclose(f);
      if (failed) {
        return make_error(Errc::Io, strf("reading '%s' failed after %s", path_to_utf8(path).c_str(),
                                         human_bytes(done).c_str()));
      }
      break;
    }
  }
  if (done != size) {
    return make_error(Errc::Io, strf("'%s' changed while it was read (%s of %s)", path_to_utf8(path).c_str(),
                                     human_bytes(done).c_str(), human_bytes(size).c_str()));
  }
  return digest_hex(h.finish());
}

}  // namespace zethus::models
