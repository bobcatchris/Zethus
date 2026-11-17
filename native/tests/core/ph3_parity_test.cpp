#include "zt_test.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "zethus/core/ph3_text.hpp"
#include "zethus/core/ph3_vae.hpp"

namespace {

std::string env_or(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  return value != nullptr && *value != '\0' ? std::string(value) : fallback;
}

}  // namespace

ZT_TEST(ph3_native, text_parity_dump) {
  const std::string dir = env_or("ZETHUS_PH3_CKPT_DIR", "S:\\Zethus\\ckpts\\ph3_image");
  const std::string qwen = env_or("ZETHUS_QWEN_DIR", "S:\\Zethus\\ckpts\\Qwen3-VL-4B-Instruct");
  const std::filesystem::path checkpoint = env_or("ZETHUS_PH3_TE", dir + "\\p-h3-image_text_encoder_int8_convrot.safetensors");
  const std::filesystem::path tokenizer = std::filesystem::path(qwen) / "tokenizer.json";
  const std::filesystem::path config = std::filesystem::path(qwen) / "config.json";
  if (!std::filesystem::exists(checkpoint) || !std::filesystem::exists(tokenizer)) ZT_SKIP("PH3 text checkpoint absent");
  auto encoder = zethus::core::ph3::Ph3TextEncoder::load(checkpoint, tokenizer, config);
  ZT_REQUIRE_OK(encoder);
  const std::string prompt = env_or("ZETHUS_PH3_PROMPT", "a red apple on a white table");
  auto output = encoder.value()->encode(prompt);
  ZT_REQUIRE_OK(output);
  const auto& result = output.value();
  ZT_CHECK_EQ(result.hidden_size, 5120u);
  ZT_CHECK(result.num_tokens > 0);
  std::ofstream out("S:\\Zethus\\Temp\\ph3_native_text.bin", std::ios::binary | std::ios::trunc);
  ZT_REQUIRE(out.good());
  const std::uint32_t tokens = result.num_tokens;
  const std::uint32_t width = result.hidden_size;
  out.write(reinterpret_cast<const char*>(&tokens), sizeof(tokens));
  out.write(reinterpret_cast<const char*>(&width), sizeof(width));
  out.write(reinterpret_cast<const char*>(result.token_ids.data()), tokens * sizeof(std::int64_t));
  out.write(reinterpret_cast<const char*>(result.hidden_states.data()),
            static_cast<std::streamsize>(result.hidden_states.size() * sizeof(float)));
  ZT_CHECK(out.good());
}

ZT_TEST(ph3_native, vae_decode_parity_dump) {
  const std::string dir = env_or("ZETHUS_PH3_CKPT_DIR", "S:\\Zethus\\ckpts\\ph3_image");
  const std::filesystem::path checkpoint = env_or("ZETHUS_PH3_VAE", dir + "\\p-h3-image_vae_int8_convrot.safetensors");
  if (!std::filesystem::exists(checkpoint)) ZT_SKIP("PH3 VAE checkpoint absent");
  auto vae = zethus::core::ph3::Ph3VideoVae::load(checkpoint);
  ZT_REQUIRE_OK(vae);
  const std::uint32_t n = static_cast<std::uint32_t>(std::strtoul(env_or("ZETHUS_PH3_VAE_LATENT", "4").c_str(), nullptr, 10));
  const std::uint32_t frames = 1;
  const std::uint32_t height = n;
  const std::uint32_t width = n;
  std::vector<float> latent(static_cast<std::size_t>(24) * frames * height * width);
  for (std::size_t i = 0; i < latent.size(); ++i) {
    latent[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.017) * 0.25);
  }
  auto decoded = vae.value()->decode(latent, frames, height, width);
  ZT_REQUIRE_OK(decoded);
  ZT_CHECK_EQ(decoded.value().size(), static_cast<std::size_t>(3) * 16 * n * 16 * n);
  std::ofstream out("S:\\Zethus\\Temp\\ph3_native_vae.bin", std::ios::binary | std::ios::trunc);
  ZT_REQUIRE(out.good());
  const std::uint32_t channels = 3;
  const std::uint32_t h = 16 * n;
  const std::uint32_t w = 16 * n;
  out.write(reinterpret_cast<const char*>(&channels), sizeof(channels));
  out.write(reinterpret_cast<const char*>(&frames), sizeof(frames));
  out.write(reinterpret_cast<const char*>(&h), sizeof(h));
  out.write(reinterpret_cast<const char*>(&w), sizeof(w));
  out.write(reinterpret_cast<const char*>(decoded.value().data()),
            static_cast<std::streamsize>(decoded.value().size()));
  ZT_CHECK(out.good());
}
