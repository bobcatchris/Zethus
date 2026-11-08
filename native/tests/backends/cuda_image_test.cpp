// The plugin's compiled device code, read as a file and never loaded: the GPU kernels of the ABI operations as the build
// produced them for each architecture in ZETHUS_CUDA_OFFLOAD_ARCH.
//
// No GPU, no vendor library and no plugin is involved: the build hands this test the path of every cubin, and the test
// parses the ELF. It answers the questions that would otherwise only show up on a device, as a failed cuModuleGetFunction:
// is each image really an NVIDIA GPU cubin for the architecture it is filed under, and does it define exactly the kernels
// the plugin's runner goes looking for.
//
// The kernel names below are written out here on purpose. The runner builds them from the operation's kind and types
// (zethus_<operation>_<activation>_<vector type>, an operation without a vector uses f32 in the last position); this
// list is the contract they have to meet, and it shares no code with the runner. It is checked both ways: every name
// listed is defined, and every global kernel the image defines is listed, so a kernel added to the .cu file without a
// name here (and so without a runner and a test) fails this test.
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "zt_test.hpp"

namespace {

#define IMAGE_CHECK(cond, message)                                                       \
  do {                                                                                   \
    if (!(cond)) ::zt::record_failure(__FILE__, __LINE__, std::string("CHECK failed: ") + (message)); \
  } while (0)

#define IMAGE_REQUIRE(cond, message)                                                     \
  do {                                                                                   \
    if (!(cond)) ::zt::fatal(__FILE__, __LINE__, std::string("REQUIRE failed: ") + (message)); \
  } while (0)

struct Image {
  std::string architecture;
  std::string path;
};

std::vector<Image> images_of(const char* spec) {
  std::vector<Image> out;
  std::string rest = spec;  // "sm_120=<path>|sm_89=<path>"
  while (!rest.empty()) {
    const std::size_t cut = rest.find('|');
    const std::string entry = rest.substr(0, cut);
    const std::size_t equals = entry.find('=');
    if (equals != std::string::npos) out.push_back({entry.substr(0, equals), entry.substr(equals + 1)});
    if (cut == std::string::npos) break;
    rest.erase(0, cut + 1);
  }
  return out;
}

// Little-endian reads with bounds checks: a short or damaged file is a failure, not a crash.
class Bytes {
 public:
  explicit Bytes(std::vector<std::uint8_t> data) : data_(std::move(data)) {}
  std::size_t size() const { return data_.size(); }
  bool has(std::uint64_t offset, std::uint64_t length) const { return offset <= data_.size() && length <= data_.size() - offset; }
  std::uint8_t byte(std::uint64_t offset) const { return has(offset, 1) ? data_[static_cast<std::size_t>(offset)] : std::uint8_t{0}; }
  std::uint64_t read(std::uint64_t offset, int width) const {
    std::uint64_t value = 0;
    if (!has(offset, static_cast<std::uint64_t>(width))) return 0;
    for (int i = width - 1; i >= 0; --i) value = (value << 8) | data_[static_cast<std::size_t>(offset) + static_cast<std::size_t>(i)];
    return value;
  }
  std::string cstring(std::uint64_t offset, std::uint64_t limit) const {
    std::string text;
    for (std::uint64_t at = offset; at < limit && has(at, 1) && byte(at) != 0; ++at) text.push_back(static_cast<char>(byte(at)));
    return text;
  }

 private:
  std::vector<std::uint8_t> data_;
};

constexpr std::uint16_t kMachineCuda = 190;  // EM_CUDA
constexpr std::uint32_t kSectionSymtab = 2;
constexpr std::uint8_t kSymbolFunction = 2;  // STT_FUNC
constexpr std::uint8_t kBindGlobal = 1;      // STB_GLOBAL

// The global function symbols of the image's symbol table: the kernels a module can be asked for by name (the local ones are the device
// functions the compiler kept out of line).
std::set<std::string> kernel_symbols(const Bytes& file) {
  std::set<std::string> names;
  const std::uint64_t section_table = file.read(40, 8);  // e_shoff
  const std::uint64_t section_size = file.read(58, 2);   // e_shentsize
  const std::uint64_t section_count = file.read(60, 2);  // e_shnum
  if (section_table == 0 || section_size < 64 || section_count == 0) return names;
  for (std::uint64_t i = 0; i < section_count; ++i) {
    const std::uint64_t header = section_table + i * section_size;
    if (!file.has(header, 64)) break;
    const std::uint32_t type = static_cast<std::uint32_t>(file.read(header + 4, 4));
    if (type != kSectionSymtab) continue;
    const std::uint64_t offset = file.read(header + 24, 8);
    const std::uint64_t size = file.read(header + 32, 8);
    const std::uint32_t link = static_cast<std::uint32_t>(file.read(header + 40, 4));
    const std::uint64_t entry = file.read(header + 56, 8);
    if (entry < 24 || link >= section_count) continue;
    const std::uint64_t strings = section_table + link * section_size;
    if (!file.has(strings, 64)) continue;
    const std::uint64_t strings_offset = file.read(strings + 24, 8);
    const std::uint64_t strings_size = file.read(strings + 32, 8);
    if (!file.has(strings_offset, strings_size) || !file.has(offset, size)) continue;
    for (std::uint64_t at = 0; at + entry <= size; at += entry) {
      const std::uint64_t name = file.read(offset + at, 4);
      const std::uint8_t info = file.byte(offset + at + 4);
      if (name == 0 || name >= strings_size) continue;
      if ((info & 0xf) != kSymbolFunction || (info >> 4) != kBindGlobal) continue;
      names.insert(file.cstring(strings_offset + name, strings_offset + strings_size));
    }
  }
  return names;
}

// "sm_120" -> 120 ("sm_90a" -> 90): the number the cubin records.
unsigned architecture_number(const std::string& architecture) {
  unsigned value = 0;
  bool any = false;
  for (std::size_t i = 3; i < architecture.size() && architecture[i] >= '0' && architecture[i] <= '9'; ++i) {
    value = value * 10 + static_cast<unsigned>(architecture[i] - '0');
    any = true;
  }
  return any ? value : 0;
}

std::vector<std::string> expected_kernels() {
  std::vector<std::string> names;
  const char* const types[] = {"f32", "bf16"};
  for (const char* activation : types) {
    for (const char* vector : types) {
      // row_norm_wave is ROW_NORM of at most 256 columns, one warp a row (the same operation as row_norm, to the bit); head_rope is ABI 1.11's norm
      // and partial rotation of a head, one warp a (token, head) row; conv, conv_transpose and snake are named for the activations and for the
      // type of the filter (or bias, or alpha); conv_depthwise and conv_transpose_depthwise are the same two operations for a request with one channel
      // to a group (the vocoder's anti-aliasing filters).
      for (const char* operation : {"row_norm", "row_norm_wave", "bias_add", "heads_split", "heads_merge", "gated_residual", "conv", "conv_transpose",
                                    "conv_depthwise", "conv_transpose_depthwise", "snake", "head_rope"}) {
        names.push_back(std::string("zethus_") + operation + "_" + activation + "_" + vector);
      }
      // SOFTMAX_ROWS with OUTPUT_AUX is named for its input and its output type; CONVERT_ROWS for the type it reads and the type it writes (AFFINE is
      // a flag, not a kernel).
    }
    for (const char* output : types) {
      names.push_back(std::string("zethus_softmax_rows_") + activation + "_to_" + output);
      names.push_back(std::string("zethus_convert_rows_") + activation + "_to_" + output);
    }
    // The operations that take no vector name f32 in the last position (a vector of scales is float32 in the ones that have them).
    for (const char* operation : {"gelu_tanh", "softmax_rows", "add", "depth_to_space", "clamp", "mul", "sqrt", "log", "dequant_int8", "dequant_q6_k", "dequant_nvfp4",
                                  "quant_nvfp4", "dequant_acc", "swiglu_acc"}) {
      names.push_back(std::string("zethus_") + operation + "_" + activation + "_f32");
    }
    names.push_back(std::string("zethus_quant_nvfp4_amax_") + activation);
  }
  // ABI 1.19: QUANT_NVFP4 is four launches: two kernels that do not read the activation (begin, finish) and two that do (amax, and the quantizer named like
  // the operations above), one of each per activation type.
  names.push_back("zethus_quant_nvfp4_begin");
  names.push_back("zethus_quant_nvfp4_finish");
  // ABI 1.20: DEQUANT_W4A8 reads bytes and a float32 codebook and writes int8, so there is one kernel and its name carries no activation.
  names.push_back("zethus_dequant_w4a8");
  // ABI 1.13: VSA_SELECT reads float32 scores and writes int32 tables, so there is one kernel and its name carries no activation.
  names.push_back("zethus_vsa_select_f32");
  // ABI 1.9: ROTATE_QUANT_INT8, bf16 in and float32 scales, one entry point a row width (the wide one takes its shared memory dynamically).
  names.push_back("zethus_rotate_quant_int8_bf16_f32");
  names.push_back("zethus_rotate_quant_int8_bf16_f32_wide");
  // The matrix-core convolutions (bf16 activations, filter and bias; the same CONV and CONV_TRANSPOSE, selected by the runner when the shape and
  // the addresses allow it, ZETHUS_CONV_KERNEL=float32 forces the FMA kernels above).
  names.push_back("zethus_conv_mma_bf16_bf16");
  names.push_back("zethus_conv_transpose_mma_bf16_bf16");
  return names;
}

std::vector<Image> images() { return images_of(ZETHUS_CUDA_OPS_IMAGES); }
std::vector<Image> veda_images() { return images_of(ZETHUS_CUDA_VEDA_IMAGES); }
std::vector<Image> attn_images() { return images_of(ZETHUS_CUDA_ATTN_IMAGES); }

Bytes load(const Image& image) {
  Bytes file(::zt::read_file(std::filesystem::path(image.path)));
  IMAGE_REQUIRE(file.size() > 1024, "the image for " + image.architecture + " is missing or tiny: " + image.path);
  return file;
}

}  // namespace

ZT_TEST(cuda_image, the_build_produced_an_image_for_every_architecture_asked_for) {
  const std::vector<Image> built = images();
  ZT_REQUIRE(!built.empty());
  for (const Image& image : built) {
    ZT_CHECK(!image.architecture.empty());
    ZT_CHECK(image.architecture.rfind("sm_", 0) == 0);
    ZT_CHECK(architecture_number(image.architecture) != 0);
    (void)load(image);
  }
}

// The ELF checks every image has to pass, whichever module it is.
void check_cubins(const std::vector<Image>& built) {
  for (const Image& image : built) {
    const Bytes file = load(image);
    IMAGE_CHECK(file.read(0, 4) == 0x464c457fu, image.architecture + ": not an ELF file");
    IMAGE_CHECK(file.byte(4) == 2 && file.byte(5) == 1, image.architecture + ": not a 64-bit little-endian ELF");
    IMAGE_CHECK(file.read(18, 2) == kMachineCuda, image.architecture + ": the ELF machine is not EM_CUDA");
    // e_flags carries the SM version in bits 8 to 15 (0x78 for sm_120): the architecture this native code runs on, and no other.
    const std::uint64_t flags = file.read(48, 4);
    IMAGE_CHECK(((flags >> 8) & 0xff) == architecture_number(image.architecture),
                image.architecture + ": the cubin's SM version is " + std::to_string((flags >> 8) & 0xff) + ", not the one it is filed under");
  }
}

ZT_TEST(cuda_image, every_image_is_an_nvidia_cubin_for_its_architecture) { check_cubins(images()); }

ZT_TEST(cuda_image, every_image_defines_every_kernel_the_runner_launches_and_no_other) {
  const std::vector<std::string> wanted = expected_kernels();
  // Written out: activations f32 and bf16 over vectors f32 and bf16 for ten operations (40: the ROW_NORM pair, BIAS_ADD, HEADS_SPLIT and MERGE,
  // GATED_RESIDUAL, CONV, CONV_TRANSPOSE, SNAKE, HEAD_ROPE); the four input and output pairs of SOFTMAX_ROWS with an output type and of
  // CONVERT_ROWS (8); fourteen operations that take no vector over two activations (28: DEQUANT_Q6_K, DEQUANT_NVFP4 and QUANT_NVFP4 are among them);
  // QUANT_NVFP4's amax pass over two activations (2) and its begin and finish kernels (2); VSA_SELECT (1); ROTATE_QUANT_INT8's two widths (2); the two
  // matrix-core convolutions (2); the depthwise CONV and CONV_TRANSPOSE over the four type pairs (8); DEQUANT_W4A8 (1).
  ZT_CHECK_EQ(wanted.size(), 94u);
  const std::set<std::string> listed(wanted.begin(), wanted.end());
  ZT_CHECK_EQ(listed.size(), wanted.size());  // no name twice
  for (const Image& image : images()) {
    const std::set<std::string> defined = kernel_symbols(load(image));
    IMAGE_CHECK(!defined.empty(), image.architecture + ": no symbol table found");
    for (const std::string& name : wanted) IMAGE_CHECK(defined.count(name) == 1, image.architecture + ": no kernel '" + name + "'");
    for (const std::string& name : defined) {
      IMAGE_CHECK(listed.count(name) == 1, image.architecture + ": the image defines '" + name + "', which this test and the runner do not know");
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------- the Veda tile-order image
// zethus_veda_kernels.cu: the kernels zethus_veda_cuda.cpp launches by name, written out here with no code shared with the runner.
std::vector<std::string> expected_veda_kernels() {
  return {"zethus_gather_tiles_bf16",       "zethus_scatter_tiles_bf16",   "zethus_scatter_gated_bf16", "zethus_trip_pool_bf16",
          "zethus_veda_tile_rotate_f32",    "zethus_veda_tile_hat_f32",    "zethus_veda_tile_scores_f32"};
}

ZT_TEST(cuda_image_veda, the_build_produced_a_cubin_for_every_architecture_asked_for) {
  const std::vector<Image> built = veda_images();
  ZT_REQUIRE(!built.empty());
  ZT_CHECK_EQ(built.size(), images().size());
  check_cubins(built);
}

ZT_TEST(cuda_image_veda, the_image_defines_every_tile_order_kernel_the_runner_launches_and_no_other) {
  const std::vector<std::string> wanted = expected_veda_kernels();
  ZT_CHECK_EQ(wanted.size(), 7u);
  const std::set<std::string> listed(wanted.begin(), wanted.end());
  ZT_CHECK_EQ(listed.size(), wanted.size());
  for (const Image& image : veda_images()) {
    const std::set<std::string> defined = kernel_symbols(load(image));
    IMAGE_CHECK(!defined.empty(), image.architecture + ": no symbol table found");
    for (const std::string& name : wanted) IMAGE_CHECK(defined.count(name) == 1, image.architecture + ": no kernel '" + name + "'");
    for (const std::string& name : defined) {
      IMAGE_CHECK(listed.count(name) == 1, image.architecture + ": the Veda image defines '" + name + "', which this test and the runner do not know");
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------- the attention image
// zethus_attn_kernels.cu: the kernels zethus_attn_cuda.cpp launches by name, written out here with no code shared with the runner. FLASH_ATTN's dense
// forward for heads of 128 and, since ABI 1.17, for heads of 64 (the H3 video VAE's), and VEDA_SPARSE_ATTN's block-sparse forward (proven bit for bit
// against the cubin Triton emits for this hardware: cuda_veda_oracle_test).
std::vector<std::string> expected_attn_kernels() { return {"zethus_flash_fwd_bf16", "zethus_flash_fwd_d64_bf16", "zethus_veda_fwd_bf16"}; }

ZT_TEST(cuda_image_attn, the_build_produced_a_cubin_for_every_architecture_asked_for) {
  const std::vector<Image> built = attn_images();
  ZT_REQUIRE(!built.empty());
  ZT_CHECK_EQ(built.size(), images().size());
  check_cubins(built);
}

ZT_TEST(cuda_image_attn, the_image_defines_the_attention_kernels_the_runner_launches_and_no_other) {
  const std::vector<std::string> wanted = expected_attn_kernels();
  const std::set<std::string> listed(wanted.begin(), wanted.end());
  ZT_CHECK_EQ(listed.size(), wanted.size());
  for (const Image& image : attn_images()) {
    const std::set<std::string> defined = kernel_symbols(load(image));
    IMAGE_CHECK(!defined.empty(), image.architecture + ": no symbol table found");
    for (const std::string& name : wanted) IMAGE_CHECK(defined.count(name) == 1, image.architecture + ": no kernel '" + name + "'");
    for (const std::string& name : defined) {
      IMAGE_CHECK(listed.count(name) == 1, image.architecture + ": the attention image defines '" + name + "', which this test and the runner do not know");
    }
  }
}
