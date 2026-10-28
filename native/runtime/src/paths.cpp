#include "zethus/runtime/paths.hpp"

#include <cerrno>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace zethus {

std::string path_to_utf8(const std::filesystem::path& p) {
  const std::u8string u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path path_from_utf8(std::string_view utf8) {
  return std::filesystem::path(
      std::u8string(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}

std::filesystem::path executable_path() {
#if defined(_WIN32)
  std::vector<wchar_t> buf(512);
  for (;;) {
    const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size()) return std::filesystem::path(std::wstring(buf.data(), n));
    if (buf.size() > 32768) return {};
    buf.resize(buf.size() * 2);
  }
#else
  std::vector<char> buf(512);
  for (;;) {
    const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size());
    if (n < 0) return {};
    if (static_cast<std::size_t>(n) < buf.size()) return std::filesystem::path(std::string(buf.data(), static_cast<std::size_t>(n)));
    if (buf.size() > 32768) return {};
    buf.resize(buf.size() * 2);
  }
#endif
}

std::filesystem::path executable_dir() {
  const auto exe = executable_path();
  return exe.empty() ? std::filesystem::path{} : exe.parent_path();
}

unsigned long last_os_error() noexcept {
#if defined(_WIN32)
  return static_cast<unsigned long>(::GetLastError());
#else
  return static_cast<unsigned long>(errno);
#endif
}

unsigned long current_process_id() noexcept {
#if defined(_WIN32)
  return static_cast<unsigned long>(::GetCurrentProcessId());
#else
  return static_cast<unsigned long>(::getpid());
#endif
}

std::string os_error_text(unsigned long code) {
#if defined(_WIN32)
  wchar_t* wide = nullptr;
  const DWORD n = ::FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                       FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, static_cast<DWORD>(code), 0, reinterpret_cast<LPWSTR>(&wide), 0,
                                   nullptr);
  std::string text;
  if (n != 0 && wide != nullptr) {
    std::size_t len = n;
    while (len > 0 && (wide[len - 1] == L'\r' || wide[len - 1] == L'\n' || wide[len - 1] == L' ' ||
                       wide[len - 1] == L'.')) {
      --len;
    }
    const int needed = ::WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(len), nullptr, 0, nullptr, nullptr);
    if (needed > 0) {
      text.resize(static_cast<std::size_t>(needed));
      ::WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(len), text.data(), needed, nullptr, nullptr);
    }
  }
  if (wide != nullptr) ::LocalFree(wide);
  return text.empty() ? std::string("unknown error") : text;
#else
  return std::string(std::strerror(static_cast<int>(code)));
#endif
}

}  // namespace zethus
