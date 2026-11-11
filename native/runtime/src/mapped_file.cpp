#include "zethus/runtime/mapped_file.hpp"

#include <cerrno>
#include <limits>
#include <utility>

#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace zethus {

namespace {

Error io_error(const std::filesystem::path& path, const char* what, unsigned long code) {
  const bool missing =
#if defined(_WIN32)
      code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
#else
      code == ENOENT;
#endif
  return make_error(missing ? Errc::NotFound : Errc::Io,
                    strf("%s '%s': %s (os error %lu)", what, path_to_utf8(path).c_str(),
                         os_error_text(code).c_str(), code));
}

}  // namespace

#if defined(_WIN32)

Result<std::shared_ptr<const MappedFile>> MappedFile::open(const std::filesystem::path& path) {
  // Share mode READ only: a writer on the same file makes this open fail, which is the point.
  // Z-819 / Z-820: FILE_FLAG_RANDOM_ACCESS hints cache manager to avoid speculative page-in of 20+ GB checkpoints.
  HANDLE file = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
  if (file == INVALID_HANDLE_VALUE) return io_error(path, "cannot open", ::GetLastError());

  std::shared_ptr<MappedFile> out(new MappedFile());
  out->path_ = path;
  out->file_handle_ = file;  // owned from here on; the destructor closes it on every path below

  LARGE_INTEGER size{};
  if (!::GetFileSizeEx(file, &size) || size.QuadPart < 0) {
    return io_error(path, "cannot query the size of", ::GetLastError());
  }
  if (static_cast<unsigned long long>(size.QuadPart) >
      static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
    return make_error(Errc::LimitExceeded, strf("'%s' is too large to map on this platform", path_to_utf8(path).c_str()));
  }
  out->size_ = static_cast<std::uint64_t>(size.QuadPart);
  if (out->size_ == 0) return std::shared_ptr<const MappedFile>(std::move(out));

  HANDLE mapping = ::CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (mapping == nullptr) return io_error(path, "cannot create a file mapping for", ::GetLastError());

  void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
  const DWORD map_err = ::GetLastError();
  // Z-819 / Z-820: Section handle closed immediately after view creation.
  // Windows maintains the section object referenced by the active mapped view until UnmapViewOfFile,
  // freeing kernel handle table entries immediately and dropping SectionObject pointers.
  ::CloseHandle(mapping);
  out->mapping_handle_ = nullptr;
  if (view == nullptr) return io_error(path, "cannot map", map_err);
  out->data_ = static_cast<const std::byte*>(view);
  return std::shared_ptr<const MappedFile>(std::move(out));
}

MappedFile::~MappedFile() {
  if (data_ != nullptr) ::UnmapViewOfFile(data_);
  if (mapping_handle_ != nullptr) ::CloseHandle(static_cast<HANDLE>(mapping_handle_));
  if (file_handle_ != nullptr && file_handle_ != INVALID_HANDLE_VALUE) {
    ::CloseHandle(static_cast<HANDLE>(file_handle_));
  }
}

#else  // POSIX

Result<std::shared_ptr<const MappedFile>> MappedFile::open(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return io_error(path, "cannot open", static_cast<unsigned long>(errno));

  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const unsigned long code = static_cast<unsigned long>(errno);
    ::close(fd);
    return io_error(path, "cannot query the size of", code);
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    return make_error(Errc::InvalidArgument, strf("'%s' is not a regular file", path_to_utf8(path).c_str()));
  }

  std::shared_ptr<MappedFile> out(new MappedFile());
  out->path_ = path;
  out->size_ = static_cast<std::uint64_t>(st.st_size);
  if (out->size_ == 0) {
    ::close(fd);
    return std::shared_ptr<const MappedFile>(std::move(out));
  }
  if (out->size_ > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    ::close(fd);
    return make_error(Errc::LimitExceeded, strf("'%s' is too large to map on this platform", path_to_utf8(path).c_str()));
  }

  void* view = ::mmap(nullptr, static_cast<std::size_t>(out->size_), PROT_READ, MAP_PRIVATE, fd, 0);
  const unsigned long code = static_cast<unsigned long>(errno);
  ::close(fd);
  if (view == MAP_FAILED) return io_error(path, "cannot map", code);
  out->data_ = static_cast<const std::byte*>(view);
  return std::shared_ptr<const MappedFile>(std::move(out));
}

MappedFile::~MappedFile() {
  if (data_ != nullptr) ::munmap(const_cast<std::byte*>(data_), static_cast<std::size_t>(size_));
}

#endif

}  // namespace zethus
