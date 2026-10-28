// Paths and operating-system error text, with UTF-8 as the only text encoding at API edges.
#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace zethus {

std::string path_to_utf8(const std::filesystem::path& p);
std::filesystem::path path_from_utf8(std::string_view utf8);

// The running executable and its directory; empty when the operating system cannot say.
std::filesystem::path executable_path();
std::filesystem::path executable_dir();

// Text for an operating-system error code: GetLastError() on Windows, errno elsewhere.
std::string os_error_text(unsigned long code);
unsigned long last_os_error() noexcept;

// The id of this process, as the operating system reports it to a peer (GetCurrentProcessId, getpid).
unsigned long current_process_id() noexcept;

}  // namespace zethus
