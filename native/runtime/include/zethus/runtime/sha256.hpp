// SHA-256 (FIPS 180-4). Used to pin model files and tensor tables in manifests, so that a file the
// loader opens is provably the one the manifest describes.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace zethus {

class Sha256 {
 public:
  static constexpr std::size_t kDigestSize = 32;
  using Digest = std::array<std::uint8_t, kDigestSize>;

  Sha256() noexcept { reset(); }

  void reset() noexcept;
  void update(std::span<const std::uint8_t> data) noexcept;
  void update(std::span<const std::byte> data) noexcept {
    update(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(data.data()), data.size()));
  }
  void update(const void* data, std::size_t size) noexcept {
    update(std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(data), size));
  }
  void update_u8(std::uint8_t v) noexcept { update(&v, 1); }
  void update_u32_le(std::uint32_t v) noexcept;
  void update_u64_le(std::uint64_t v) noexcept;

  // Completes the hash. The object must be reset() before it is reused.
  Digest finish() noexcept;

 private:
  void process_block(const std::uint8_t* block) noexcept;

  std::array<std::uint32_t, 8> state_{};
  std::array<std::uint8_t, 64> buffer_{};
  std::uint64_t total_bytes_{0};
  std::size_t buffered_{0};
};

std::string sha256_hex(std::span<const std::uint8_t> data);
std::string sha256_hex(std::string_view text);
std::string digest_hex(const Sha256::Digest& digest);

}  // namespace zethus
