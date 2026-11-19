// The plugin's compiled device code, read as a file and never loaded: the GPU kernels of the ABI 1.1 and 1.2 operations as
// the build produced them for each architecture in ZETHUS_HIP_OFFLOAD_ARCH.
//
// No GPU, no vendor library and no plugin is involved: the build hands this test the path of every code object, and the
// test parses the ELF. It answers the questions that would otherwise only show up on a device, as a failed
// hipModuleGetFunction: is each image really an AMD GPU code object for the architecture it is filed under, and does it
// define every kernel the plugin's runner goes looking for.
//
// The kernel names below are written out here on purpose. The runner builds them from the operation's kind and types
// (zethus_<operation>_<activation>_<vector type>, an operation without a vector uses f32 in the last position); this
// list is the contract they have to meet, and it shares no code with the runner.
#include <cstdint>
#include <cstdio>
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

// A list as the build writes it: "gfx1100=<path>|gfx1201=<path>".
std::vector<Image> parse_images(std::string rest) {
  std::vector<Image> out;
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

// The operation kernels, which every architecture the plugin is built for has.
std::vector<Image> images() { return parse_images(ZETHUS_HIP_OPS_IMAGES); }

// All three families of code objects the build makes (operation kernels, attention kernels, Veda tile-order kernels).
std::vector<Image> every_family_of_image() {
  std::vector<Image> out = parse_images(ZETHUS_HIP_OPS_IMAGES);
  for (const Image& image : parse_images(ZETHUS_HIP_ATTN_IMAGES)) out.push_back(image);
  for (const Image& image : parse_images(ZETHUS_HIP_VEDA_IMAGES)) out.push_back(image);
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
  bool contains(const std::string& text) const {
    const std::string haystack(data_.begin(), data_.end());
    return haystack.find(text) != std::string::npos;
  }
  std::string cstring(std::uint64_t offset, std::uint64_t limit) const {
    std::string text;
    for (std::uint64_t at = offset; at < limit && has(at, 1) && byte(at) != 0; ++at) text.push_back(static_cast<char>(byte(at)));
    return text;
  }

 private:
  std::vector<std::uint8_t> data_;
};

constexpr std::uint16_t kMachineAmdgpu = 224;  // EM_AMDGPU
constexpr std::uint32_t kSectionSymtab = 2;
constexpr std::uint32_t kSectionDynsym = 11;

// Every symbol name of the image's symbol tables (.dynsym and .symtab), from the section headers.
std::set<std::string> symbol_names(const Bytes& file) {
  std::set<std::string> names;
  const std::uint64_t section_table = file.read(40, 8);  // e_shoff
  const std::uint64_t section_size = file.read(58, 2);   // e_shentsize
  const std::uint64_t section_count = file.read(60, 2);  // e_shnum
  if (section_table == 0 || section_size < 64 || section_count == 0) return names;
  for (std::uint64_t i = 0; i < section_count; ++i) {
    const std::uint64_t header = section_table + i * section_size;
    if (!file.has(header, 64)) break;
    const std::uint32_t type = static_cast<std::uint32_t>(file.read(header + 4, 4));
    if (type != kSectionSymtab && type != kSectionDynsym) continue;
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
      if (name == 0 || name >= strings_size) continue;
      names.insert(file.cstring(strings_offset + name, strings_offset + strings_size));
    }
  }
  return names;
}

std::vector<std::string> expected_kernels() {
  std::vector<std::string> names;
  for (const char* activation : {"f32", "bf16"}) {
    for (const char* vector : {"f32", "bf16"}) {
      // row_norm_wave is ROW_NORM of at most 256 columns, one group of 32 lanes a row (the same operation as row_norm, to the bit); head_rope
      // is ABI 1.11's norm and partial rotation of a head, one group of 32 lanes a (token, head) row
      for (const char* operation : {"row_norm", "row_norm_wave", "head_rope", "bias_add", "heads_split", "heads_merge", "gated_residual"}) {
        names.push_back(std::string("zethus_") + operation + "_" + activation + "_" + vector);
      }
    }
    names.push_back(std::string("zethus_gelu_tanh_") + activation + "_f32");
    names.push_back(std::string("zethus_softmax_rows_") + activation + "_f32");
    // SOFTMAX_ROWS with OUTPUT_AUX is named for its input and its output type.
    for (const char* output : {"f32", "bf16"}) names.push_back(std::string("zethus_softmax_rows_") + activation + "_to_" + output);
    // ABI 1.2: ADD and DEPTH_TO_SPACE take no vector; CONV is named for the type of its activations and of its filter and bias.
    names.push_back(std::string("zethus_add_") + activation + "_f32");
    names.push_back(std::string("zethus_depth_to_space_") + activation + "_f32");
    for (const char* filter : {"f32", "bf16"}) names.push_back(std::string("zethus_conv_") + activation + "_" + filter);
    // ABI 1.12: SWIGLU_ACC takes float32 scales (the last name position, as the operations that take no vector).
    names.push_back(std::string("zethus_swiglu_acc_") + activation + "_f32");
  }
  // ABI 1.13: VSA_SELECT reads float32 scores and writes int32 tables, so there is one kernel and its name carries no activation.
  names.push_back("zethus_vsa_select_f32");
  // ABI 1.14: CONVERT_ROWS is named for the type it reads and the type it writes, over the four pairs (AFFINE is a flag, not a kernel).
  for (const char* from : {"f32", "bf16"}) {
    for (const char* to : {"f32", "bf16"}) names.push_back(std::string("zethus_convert_rows_") + from + "_to_" + to);
  }
  return names;
}

Bytes load(const Image& image) {
  Bytes file(::zt::read_file(std::filesystem::path(image.path)));
  IMAGE_REQUIRE(file.size() > 1024, "the image for " + image.architecture + " is missing or tiny: " + image.path);
  return file;
}

}  // namespace

ZT_TEST(hip_image, the_build_produced_an_image_for_every_architecture_asked_for) {
  const std::vector<Image> built = images();
  ZT_REQUIRE(!built.empty());
  for (const Image& image : built) {
    ZT_CHECK(!image.architecture.empty());
    ZT_CHECK(image.architecture.rfind("gfx", 0) == 0);
    (void)load(image);
  }
}

ZT_TEST(hip_image, every_image_is_an_amd_gpu_code_object_for_its_architecture) {
  for (const Image& image : images()) {
    const Bytes file = load(image);
    IMAGE_CHECK(file.read(0, 4) == 0x464c457fu, image.architecture + ": not an ELF file (a clang offload bundle starts differently)");
    IMAGE_CHECK(file.byte(4) == 2 && file.byte(5) == 1, image.architecture + ": not a 64-bit little-endian ELF");
    IMAGE_CHECK(file.read(18, 2) == kMachineAmdgpu, image.architecture + ": the ELF machine is not EM_AMDGPU");
    // The code object records the target it was built for in its metadata note.
    IMAGE_CHECK(file.contains("amdgcn-amd-amdhsa--" + image.architecture), image.architecture + ": the metadata does not name this target");
  }
}

// The code object version is the one thing in an image that the card's runtime can refuse without a word about the kernels in it,
// and it only shows on the first load on the card. A ROCm 7 clang writes version 6 by default; the ROCm 6.3 stack on the RX 9070 XT
// machine calls version 6 "still in development", so the gfx12 images are built as version 5 (ZETHUS_HIP_GFX12_CODE_OBJECT_VERSION in
// native/backends/hip/CMakeLists.txt), which every runtime from ROCm 5.5 on reads. The version is e_ident[EI_ABIVERSION]: 2 is v4,
// 3 is v5, 4 is v6. The gfx11 images are not looked at: they take no flag, so they are whatever the compiler writes, as they always were.
ZT_TEST(hip_image, every_gfx12_image_has_the_code_object_version_the_build_asked_for) {
  const std::string asked = ZETHUS_HIP_GFX12_CODE_OBJECT_VERSION;
  if (asked == "default") return;   // the compiler's own choice: nothing to hold the images to
  const int version = std::stoi(asked);
  ZT_REQUIRE(version >= 4 && version <= 6);
  constexpr std::uint8_t kOsAbiAmdgpuHsa = 64;   // e_ident[EI_OSABI]
  std::size_t seen = 0;
  for (const Image& image : every_family_of_image()) {
    if (image.architecture.rfind("gfx12", 0) != 0) continue;
    ++seen;
    const Bytes file = load(image);
    IMAGE_CHECK(file.byte(7) == kOsAbiAmdgpuHsa, image.path + ": the OS ABI is not AMDGPU HSA");
    IMAGE_CHECK(file.byte(8) == static_cast<std::uint8_t>(version - 2),
                image.path + ": code object version " + std::to_string(static_cast<int>(file.byte(8)) + 2) + ", the build asked for " + asked);
  }
  std::fprintf(stderr, "[hip_image] %zu gfx12 image(s) held to code object version %d\n", seen, version);
}

ZT_TEST(hip_image, every_image_defines_every_kernel_the_runner_launches) {
  const std::vector<std::string> wanted = expected_kernels();
  // seven operations over four type pairs (28: the five of ABI 1.1, the wave-a-row ROW_NORM and ABI 1.11's HEAD_ROPE), two without a vector over two activations (4),
  // SOFTMAX_ROWS with an output type over the four pairs of input and output types (4); of ABI 1.2, two without a vector over two
  // activations (4) and CONV over the four pairs of activation and filter types (4); of ABI 1.12, SWIGLU_ACC over two activations (2); of ABI 1.13,
  // VSA_SELECT (1); of ABI 1.14, CONVERT_ROWS over the four pairs of source and result types (4)
  ZT_CHECK_EQ(wanted.size(), 51u);
  for (const Image& image : images()) {
    const std::set<std::string> defined = symbol_names(load(image));
    IMAGE_CHECK(!defined.empty(), image.architecture + ": no symbol table found");
    for (const std::string& name : wanted) {
      // hipModuleGetFunction resolves a kernel through its descriptor symbol, <name>.kd, beside the code symbol.
      IMAGE_CHECK(defined.count(name) == 1, image.architecture + ": no symbol '" + name + "'");
      IMAGE_CHECK(defined.count(name + ".kd") == 1, image.architecture + ": no kernel descriptor '" + name + ".kd'");
    }
  }
}
