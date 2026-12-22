// The IPC wire codec and message layer: protobuf primitives, the CRC, every message round-trip, hostile
// input, and the golden frames the gateway's own codec wrote (backend/app/engine/ipc/proto/golden_frames.json).
// A frame that this codec decodes and encodes again to the identical bytes is a frame the gateway will read.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/core/ipc/messages.hpp"
#include "zethus/core/ipc/wire.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ipc;

namespace {

using Bytes = std::vector<std::uint8_t>;

Bytes from_hex(std::string_view hex) {
  Bytes out;
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    const int hi = nibble(hex[i]);
    const int lo = nibble(hex[i + 1]);
    if (hi < 0 || lo < 0) return {};
    out.push_back(static_cast<std::uint8_t>(hi * 16 + lo));
  }
  return out;
}

Bytes bytes_of(std::string_view text) {
  const auto view = byte_view(text);
  return Bytes(view.begin(), view.end());
}

// What a Writer produced, as hex, so an expected encoding reads as the bytes it is.
std::string hex_of(const wire::Writer& w) { return hex_encode(w.bytes()); }

// A fixed pseudo-random sequence: the same garbage on every run.
struct Xorshift {
  std::uint64_t state;
  std::uint64_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
};

// -------------------------------------------------------------------------------------------- golden file

struct GoldenEntry {
  std::string name;
  std::string message;  // "Hello", "HelloOk", "Command", "Event", "Reject"
  Bytes frame;
  Bytes envelope;
  Bytes payload;
  std::uint32_t crc{0};
};

std::vector<GoldenEntry> load_golden() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "backend" / "app" / "engine" /
                                     "ipc" / "proto" / "golden_frames.json";
  const Bytes raw = zt::read_file(path);
  if (raw.empty()) zt::fatal(__FILE__, __LINE__, "cannot read " + path.string());
  const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
  const Result<json::Value> doc = json::parse(text);
  if (!doc.ok()) zt::fatal(__FILE__, __LINE__, "golden_frames.json does not parse: " + zt::error_text(doc));

  std::vector<GoldenEntry> out;
  for (const json::Member& member : doc->as_object()) {
    if (starts_with(member.key, "_")) continue;
    auto text_of = [&](const char* key) -> std::string {
      const json::Value* v = member.value.find(key);
      if (v == nullptr || !v->is_string()) zt::fatal(__FILE__, __LINE__, member.key + " has no string field " + key);
      return v->as_string();
    };
    GoldenEntry e;
    e.name = member.key;
    e.message = text_of("payload_message");
    e.frame = from_hex(text_of("frame_hex"));
    e.envelope = from_hex(text_of("envelope_hex"));
    e.payload = from_hex(text_of("payload_hex"));
    e.crc = static_cast<std::uint32_t>(std::strtoul(text_of("payload_crc32").c_str(), nullptr, 16));
    out.push_back(std::move(e));
  }
  return out;
}

const GoldenEntry& golden(const std::vector<GoldenEntry>& entries, std::string_view name) {
  for (const GoldenEntry& e : entries) {
    if (e.name == name) return e;
  }
  zt::fatal(__FILE__, __LINE__, "golden_frames.json has no entry named " + std::string(name));
}

template <class T>
bool decodes_or_is_corrupt(const Result<T>& r) {
  return r.ok() || r.error().code == Errc::Corrupt;
}

// Every decoder on one buffer: none may crash, read out of bounds or fail with anything but Corrupt.
bool every_decoder_survives(const Bytes& bytes) {
  return decodes_or_is_corrupt(decode_envelope(bytes)) && decodes_or_is_corrupt(decode_hello(bytes)) &&
         decodes_or_is_corrupt(decode_hello_ok(bytes)) && decodes_or_is_corrupt(decode_reject(bytes)) &&
         decodes_or_is_corrupt(decode_command(bytes)) && decodes_or_is_corrupt(decode_event(bytes));
}

}  // namespace

// =============================================================================================== crc-32

ZT_TEST(ipc_wire, crc32_matches_the_published_check_values) {
  ZT_CHECK_EQ(wire::crc32({}), 0u);
  ZT_CHECK_EQ(wire::crc32(byte_view("123456789")), 0xCBF43926u);  // the CRC-32/ISO-HDLC check value
  ZT_CHECK_EQ(wire::crc32(byte_view("The quick brown fox jumps over the lazy dog")), 0x414FA339u);
  const Bytes zeros(32, 0);
  ZT_CHECK_EQ(wire::crc32(zeros), 0x190A55ADu);  // 32 zero bytes (a standard test vector)
}

// ============================================================================================== writer

ZT_TEST(ipc_wire, scalars_are_omitted_at_their_default_and_written_otherwise) {
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(1, 0)), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(1, 1)), std::string("0801"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(1, 127)), std::string("087f"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(1, 128)), std::string("088001"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(2, 300)), std::string("10ac02"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(1, std::numeric_limits<std::uint64_t>::max())),
              std::string("08ffffffffffffffffff01"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_int(1, 0)), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_int(1, -1)), std::string("08ffffffffffffffffff01"));  // ten bytes
  ZT_CHECK_EQ(hex_of(wire::Writer().put_bool(3, true)), std::string("1801"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_bool(3, false)), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_string(1, "")), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_string(1, "a")), std::string("0a0161"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_bytes(1, {})), std::string(""));
  // The largest field number and a two-byte tag.
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(15, 1)), std::string("7801"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_uint(16, 1)), std::string("800101"));
}

ZT_TEST(ipc_wire, doubles_follow_proto3_presence_rules) {
  ZT_CHECK_EQ(hex_of(wire::Writer().put_double(1, 0.0)), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_double(1, 1.0)), std::string("09000000000000f03f"));
  // Negative zero is not the all-zero default: it is written, as protobuf's own C++ does.
  ZT_CHECK_EQ(hex_of(wire::Writer().put_double(1, -0.0)), std::string("090000000000000080"));
  // `optional double`: set means written, even at 0.0 (the spill reading the guard judges).
  ZT_CHECK_EQ(hex_of(wire::Writer().put_double_if_set(7, 0.0)), std::string("390000000000000000"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_double_if_set(7, std::nullopt)), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_double_if_set(3, 0.25)), std::string("19000000000000d03f"));
}

ZT_TEST(ipc_wire, floats_follow_proto3_presence_rules_and_are_read_from_either_fixed_width) {
  ZT_CHECK_EQ(hex_of(wire::Writer().put_float(1, 0.0F)), std::string(""));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_float(1, 1.0F)), std::string("0d0000803f"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_float(29, 0.5F)), std::string("ed010000003f"));  // GenerateSpec.attention_sparsity
  ZT_CHECK_EQ(hex_of(wire::Writer().put_float(1, -0.0F)), std::string("0d00000080"));

  const auto read_one = [](const wire::Writer& w) {
    wire::Reader r(w.bytes());
    wire::Field f;
    const Result<bool> more = r.next(&f);
    ZT_REQUIRE_OK(more);
    return f;
  };

  // The schema's own width.
  const wire::Writer narrow = wire::Writer().put_float(29, 0.3F);
  ZT_CHECK_EQ(wire::as_float(read_one(narrow)).value(), 0.3F);

  // The gateway's encoder spells the field a double (backend/app/engine/ipc/messages.py, kind "d"): that is read too, narrowed.
  const wire::Writer wide = wire::Writer().put_double(29, 0.5);
  ZT_CHECK_EQ(wire::as_float(read_one(wide)).value(), 0.5F);
  const wire::Writer wide_inexact = wire::Writer().put_double(29, 0.3);
  ZT_CHECK_EQ(wire::as_float(read_one(wide_inexact)).value(), static_cast<float>(0.3));

  // A double that no float holds is refused; the values with no magnitude to lose keep their meaning.
  const wire::Writer too_big = wire::Writer().put_double(29, 1e300);
  ZT_CHECK_ERR_MSG(wire::as_float(read_one(too_big)), Errc::Corrupt, "does not fit");
  const wire::Writer infinite = wire::Writer().put_double(29, std::numeric_limits<double>::infinity());
  ZT_CHECK(std::isinf(wire::as_float(read_one(infinite)).value()));
  const wire::Writer not_a_number = wire::Writer().put_double(29, std::numeric_limits<double>::quiet_NaN());
  ZT_CHECK(std::isnan(wire::as_float(read_one(not_a_number)).value()));
  const wire::Writer fixed32_nan = wire::Writer().put_float(29, std::numeric_limits<float>::quiet_NaN());
  ZT_CHECK(std::isnan(wire::as_float(read_one(fixed32_nan)).value()));

  // Any other wire type is not a float.
  const wire::Writer varint = wire::Writer().put_uint(29, 3);
  ZT_CHECK_ERR_MSG(wire::as_float(read_one(varint)), Errc::Corrupt, "field 29");
  const wire::Writer text = wire::Writer().put_string(29, "0.5");
  ZT_CHECK_ERR(wire::as_float(read_one(text)), Errc::Corrupt);
}

ZT_TEST(ipc_wire, an_embedded_message_is_written_even_when_empty) {
  // Its presence is what selects a oneof member, so `ping {}` has to say so.
  ZT_CHECK_EQ(hex_of(wire::Writer().put_message(8, std::span<const std::uint8_t>{})), std::string("4200"));
  ZT_CHECK_EQ(hex_of(wire::Writer().put_message(1, wire::Writer().put_uint(1, 7))), std::string("0a020807"));
}

// ============================================================================================== reader

ZT_TEST(ipc_wire, reader_reads_back_what_the_writer_wrote) {
  wire::Writer w;
  w.put_uint(1, 300).put_int(2, -5).put_bool(3, true).put_double(4, 2.5).put_string(5, "héllo").put_bytes(6, from_hex("00ff"));
  wire::Reader r(w.bytes());
  wire::Field f;

  ZT_REQUIRE_OK(r.next(&f));
  ZT_CHECK_EQ(f.number, 1u);
  ZT_CHECK_EQ(wire::as_u32(f).value(), 300u);
  ZT_REQUIRE_OK(r.next(&f));
  ZT_CHECK_EQ(wire::as_i64(f).value(), std::int64_t{-5});
  ZT_REQUIRE_OK(r.next(&f));
  ZT_CHECK(wire::as_bool(f).value());
  ZT_REQUIRE_OK(r.next(&f));
  ZT_CHECK_EQ(wire::as_double(f).value(), 2.5);
  ZT_REQUIRE_OK(r.next(&f));
  ZT_CHECK_EQ(wire::as_string(f).value(), std::string("héllo"));
  ZT_REQUIRE_OK(r.next(&f));
  ZT_CHECK_EQ(hex_encode(wire::as_bytes(f).value()), std::string("00ff"));
  const Result<bool> end = r.next(&f);
  ZT_REQUIRE_OK(end);
  ZT_CHECK(!end.value());
}

ZT_TEST(ipc_wire, malformed_fields_are_refused_with_corrupt) {
  auto fails = [](std::string_view hex) {
    const Bytes bytes = from_hex(hex);
    wire::Reader r(bytes);
    wire::Field f;
    for (;;) {
      const Result<bool> more = r.next(&f);
      if (!more.ok()) return more.error().code == Errc::Corrupt;
      if (!more.value()) return false;  // read to the end without an error
    }
  };
  ZT_CHECK(fails("08"));                        // a tag with no value
  ZT_CHECK(fails("0880"));                      // a varint that never ends
  ZT_CHECK(fails("0a05616263"));                // a length that runs past the input
  ZT_CHECK(fails("0a"));                        // a length-delimited field with no length
  ZT_CHECK(fails("090000"));                    // a short fixed64
  ZT_CHECK(fails("0d0000"));                    // a short fixed32
  ZT_CHECK(fails("0000"));                      // field number zero
  ZT_CHECK(fails("0b"));                        // wire type 3 (start group)
  ZT_CHECK(fails("0c"));                        // wire type 4 (end group)
  ZT_CHECK(fails("0e"));                        // wire type 6
  ZT_CHECK(fails("0f"));                        // wire type 7
  ZT_CHECK(fails("0880808080808080808080" "01"));  // eleven bytes of varint
  ZT_CHECK(fails("08ffffffffffffffffff02"));    // ten bytes, but the tenth carries more than one bit
  ZT_CHECK(fails("ffffffffff7f08"));            // a tag whose field number is above 2^29 - 1
  ZT_CHECK(!fails("08ffffffffffffffffff01"));   // the largest varint is fine
}

ZT_TEST(ipc_wire, typed_accessors_check_the_wire_type_and_the_value) {
  wire::Field varint;
  varint.number = 4;
  varint.type = wire::WireType::Varint;
  varint.scalar = 0x1'0000'0000ull;
  ZT_CHECK_ERR_MSG(wire::as_u32(varint), Errc::Corrupt, "32 bits");
  ZT_CHECK_ERR_MSG(wire::as_string(varint), Errc::Corrupt, "field 4");
  ZT_CHECK_ERR(wire::as_double(varint), Errc::Corrupt);
  ZT_CHECK_ERR(wire::as_bytes(varint), Errc::Corrupt);
  ZT_CHECK_ERR(wire::as_message(varint), Errc::Corrupt);
  ZT_CHECK_EQ(wire::as_u64(varint).value(), 0x1'0000'0000ull);

  const Bytes bad_utf8 = from_hex("c328");
  wire::Field text;
  text.number = 5;
  text.type = wire::WireType::Len;
  text.payload = bad_utf8;
  ZT_CHECK_ERR_MSG(wire::as_string(text), Errc::Corrupt, "UTF-8");
  ZT_CHECK_OK(wire::as_bytes(text));  // bytes are bytes
  ZT_CHECK_ERR(wire::as_u64(text), Errc::Corrupt);
}

// ============================================================================================= messages

ZT_TEST(ipc_messages, handshake_messages_round_trip) {
  Hello hello;
  hello.implementation = "zethus-gateway";
  hello.major = 1;
  hello.minor = 0;
  hello.capabilities = {{"protocol", "1.0"}, {"empty", ""}, {"", ""}};
  hello.auth_token = "s3cret";
  const Bytes hello_bytes = encode_hello(hello);
  const Result<Hello> hello_back = decode_hello(hello_bytes);
  ZT_REQUIRE_OK(hello_back);
  ZT_CHECK_EQ(hello_back->implementation, hello.implementation);
  ZT_CHECK_EQ(hello_back->major, 1u);
  ZT_CHECK_EQ(hello_back->minor, 0u);
  ZT_CHECK_EQ(hello_back->auth_token, std::string("s3cret"));
  ZT_REQUIRE_EQ(hello_back->capabilities.size(), 3u);
  ZT_CHECK_EQ(hello_back->capabilities[0].key, std::string("protocol"));
  ZT_CHECK_EQ(hello_back->capabilities[1].value, std::string(""));
  ZT_CHECK(encode_hello(*hello_back) == hello_bytes);

  HelloOk ok;
  ok.major = 1;
  ok.minor = 2;
  ok.capability_epoch = 9;
  ok.capabilities = {{"engine_kind", "native_core"}};
  const Result<HelloOk> ok_back = decode_hello_ok(encode_hello_ok(ok));
  ZT_REQUIRE_OK(ok_back);
  ZT_CHECK_EQ(ok_back->minor, 2u);
  ZT_CHECK_EQ(ok_back->capability_epoch, 9u);
  ZT_CHECK(find_capability(ok_back->capabilities, "engine_kind").value_or("") == "native_core");
  ZT_CHECK(!find_capability(ok_back->capabilities, "absent").has_value());

  Reject reject;
  reject.code = static_cast<std::uint32_t>(RejectCode::PayloadCrcMismatch);
  reject.detail = "payload crc mismatch";
  reject.offending_sequence = 77;
  const Result<Reject> reject_back = decode_reject(encode_reject(reject));
  ZT_REQUIRE_OK(reject_back);
  ZT_CHECK_EQ(reject_back->code, 4u);
  ZT_CHECK_EQ(reject_back->detail, reject.detail);
  ZT_CHECK_EQ(reject_back->offending_sequence, std::uint64_t{77});
  ZT_CHECK_EQ(std::string(reject_code_name(4)), std::string("PAYLOAD_CRC_MISMATCH"));
  ZT_CHECK_EQ(std::string(reject_code_name(99)), std::string("UNKNOWN"));
}

ZT_TEST(ipc_messages, a_full_generate_command_round_trips_with_every_field) {
  GenerateSpec spec;
  spec.model_id = "ltx-2.5-22b-distilled";
  spec.prompt = "a lighthouse at dusk";
  spec.negative_prompt = "blurry";
  spec.steps = 8;
  spec.width = 640;
  spec.height = 384;
  spec.seed = -1;
  spec.cfg = 3.5;
  spec.denoising_strength = 0.75;
  spec.frames = 25;
  spec.format = "h264";
  spec.teacache = true;
  PayloadRef start;
  start.inline_bytes = from_hex("89504e47");
  spec.image_start = start;
  PayloadRef end;
  end.path = "/outputs/images/end.png";
  spec.image_end = end;
  PayloadRef frame0;
  frame0.inline_bytes = from_hex("ffd8");
  PayloadRef frame1;
  SharedRegion region;
  region.region_id = "zethus-shm-1";
  region.offset = 64;
  region.length = 4096;
  region.media_type = "image/webp";
  region.generation = 3;
  region.crc32 = 0xDEADBEEFu;
  frame1.region = region;
  spec.guide_frames = {frame0, frame1};
  spec.guide_mode = "VG";
  PayloadRef mask;
  mask.inline_bytes = Bytes{};  // present but empty: still a oneof member
  spec.mask = mask;
  spec.prompt_enhancer = "T";
  spec.rgba = true;

  Command command;
  command.body = spec;
  const Bytes encoded = encode_command(command);
  const Result<Command> back = decode_command(encoded);
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr);
  ZT_CHECK_EQ(got->model_id, spec.model_id);
  ZT_CHECK_EQ(got->prompt, spec.prompt);
  ZT_CHECK_EQ(got->negative_prompt, spec.negative_prompt);
  ZT_CHECK_EQ(got->steps, 8u);
  ZT_CHECK_EQ(got->width, 640u);
  ZT_CHECK_EQ(got->height, 384u);
  ZT_CHECK_EQ(got->seed, std::int64_t{-1});
  ZT_CHECK_EQ(got->cfg, 3.5);
  ZT_CHECK_EQ(got->denoising_strength, 0.75);
  ZT_CHECK_EQ(got->frames, 25u);
  ZT_CHECK_EQ(got->format, std::string("h264"));
  ZT_CHECK(got->teacache);
  ZT_REQUIRE(got->image_start.has_value() && got->image_start->inline_bytes.has_value());
  ZT_CHECK_EQ(hex_encode(*got->image_start->inline_bytes), std::string("89504e47"));
  ZT_REQUIRE(got->image_end.has_value());
  ZT_CHECK_EQ(got->image_end->path, std::string("/outputs/images/end.png"));
  ZT_CHECK(!got->image_end->inline_bytes.has_value());
  ZT_REQUIRE_EQ(got->guide_frames.size(), 2u);
  ZT_REQUIRE(got->guide_frames[1].region.has_value());
  ZT_CHECK_EQ(got->guide_frames[1].region->region_id, std::string("zethus-shm-1"));
  ZT_CHECK_EQ(got->guide_frames[1].region->offset, std::uint64_t{64});
  ZT_CHECK_EQ(got->guide_frames[1].region->length, std::uint64_t{4096});
  ZT_CHECK_EQ(got->guide_frames[1].region->generation, std::uint64_t{3});
  ZT_CHECK_EQ(got->guide_frames[1].region->crc32, 0xDEADBEEFu);
  ZT_CHECK_EQ(got->guide_mode, std::string("VG"));
  ZT_REQUIRE(got->mask.has_value());
  ZT_CHECK(got->mask->inline_bytes.has_value() && got->mask->inline_bytes->empty());
  ZT_CHECK(!got->base_image.has_value());
  ZT_CHECK_EQ(got->prompt_enhancer, std::string("T"));
  ZT_CHECK(got->rgba);
  ZT_CHECK(encode_command(*back) == encoded);
}

// ------------------------------------------------------------------------------------- protocol 1.2

namespace {

constexpr std::string_view kStage = "S:/Zethus/Temp/ipc_staging/job";

PayloadRef staged_file(std::string_view name) {
  PayloadRef ref;
  ref.path = std::string(kStage) + "/" + std::string(name);
  return ref;
}

// The H3 hybrid generate the way h3_hybrid.h3_prestage stages it for a short clip.
GenerateSpec h3_spec() {
  GenerateSpec spec;
  spec.model_id = "h3_fl2va";
  spec.prompt = "a heron lifts off a pond";
  spec.steps = 8;
  spec.width = 832;
  spec.height = 480;
  spec.seed = 1234;
  spec.frames = 22;
  spec.format = "h264";
  spec.text_hidden_states = staged_file("text_hidden_states.safetensors");
  spec.text_token_tags = staged_file("text_token_tags.safetensors");
  spec.initial_video_noise = staged_file("video_noise.safetensors");
  spec.initial_audio_noise = staged_file("audio_noise.safetensors");
  spec.first_frame_latent = staged_file("first_frame_latent.safetensors");
  spec.end_frame_latent = staged_file("end_frame_latent.safetensors");
  return spec;
}

// What backend/app/engine/ipc/messages.py (the gateway's codec) writes for h3_spec() with attention "veda" and sparsity 0.5, as
// wire.encode_message(REGISTRY, "Command", {"generate": ...}) printed it. Field 29 is a fixed64 double there.
constexpr std::string_view kGatewayH3Command =
    "0ac1030a0868335f666c327661121861206865726f6e206c69667473206f6666206120706f6e64200828c00630e00338d20950165a0468323634aa013f1a3d533a2f5a"
    "65746875732f54656d702f6970635f73746167696e672f6a6f622f746578745f68696464656e5f7374617465732e7361666574656e736f7273ca013c1a3a533a2f5a6574"
    "6875732f54656d702f6970635f73746167696e672f6a6f622f746578745f746f6b656e5f746167732e7361666574656e736f7273d201381a36533a2f5a65746875732f54"
    "656d702f6970635f73746167696e672f6a6f622f766964656f5f6e6f6973652e7361666574656e736f7273da01381a36533a2f5a65746875732f54656d702f6970635f"
    "73746167696e672f6a6f622f617564696f5f6e6f6973652e7361666574656e736f7273e2010476656461e901000000000000e03ff2013f1a3d533a2f5a65746875732f"
    "54656d702f6970635f73746167696e672f6a6f622f66697273745f6672616d655f6c6174656e742e7361666574656e736f7273fa013d1a3b533a2f5a65746875732f5465"
    "6d702f6970635f73746167696e672f6a6f622f656e645f6672616d655f6c6174656e742e7361666574656e736f7273";

// The same spec with the attention fields left at their defaults (empty mode, 0.0 sparsity): the bytes are the ones a C++ encoder gives.
constexpr std::string_view kGatewayH3CommandDefaultAttention =
    "0ab0030a0868335f666c327661121861206865726f6e206c69667473206f6666206120706f6e64200828c00630e00338d20950165a0468323634aa013f1a3d533a2f5a"
    "65746875732f54656d702f6970635f73746167696e672f6a6f622f746578745f68696464656e5f7374617465732e7361666574656e736f7273ca013c1a3a533a2f5a6574"
    "6875732f54656d702f6970635f73746167696e672f6a6f622f746578745f746f6b656e5f746167732e7361666574656e736f7273d201381a36533a2f5a65746875732f54"
    "656d702f6970635f73746167696e672f6a6f622f766964656f5f6e6f6973652e7361666574656e736f7273da01381a36533a2f5a65746875732f54656d702f6970635f"
    "73746167696e672f6a6f622f617564696f5f6e6f6973652e7361666574656e736f7273f2013f1a3d533a2f5a65746875732f54656d702f6970635f73746167696e672f"
    "6a6f622f66697273745f6672616d655f6c6174656e742e7361666574656e736f7273fa013d1a3b533a2f5a65746875732f54656d702f6970635f73746167696e672f6a"
    "6f622f656e645f6672616d655f6c6174656e742e7361666574656e736f7273";

// The job_completed event of that job as the gateway's codec writes it with both typed latent refs.
constexpr std::string_view kGatewayH3Completed =
    "0a0d6a6f625f636f6d706c6574656412036a6f621880ded9bce0a2c6f11822066e61746976656ac3010a0d6a6f625f636f6d706c6574656412337b22726573756c74223a"
    "7b22657865637574696f6e5f6d6f6465223a22687962726964227d2c2277616c6c5f73223a322e357d3100000000000004403a391a37533a2f5a65746875732f54656d70"
    "2f6970635f73746167696e672f6a6f622f766964656f5f6c6174656e742e7361666574656e736f727342391a37533a2f5a65746875732f54656d702f6970635f73746167"
    "696e672f6a6f622f617564696f5f6c6174656e742e7361666574656e736f7273";

}  // namespace

ZT_TEST(ipc_messages, the_h3_generate_of_protocol_1_2_round_trips_with_every_new_field) {
  GenerateSpec spec = h3_spec();
  spec.attention_mode = "veda";
  spec.attention_sparsity = 0.625F;
  Command command;
  command.body = spec;
  const Bytes encoded = encode_command(command);
  const Result<Command> back = decode_command(encoded);
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr);
  ZT_CHECK_EQ(got->model_id, std::string("h3_fl2va"));
  ZT_CHECK_EQ(got->steps, 8u);
  ZT_CHECK_EQ(got->seed, std::int64_t{1234});
  ZT_REQUIRE(got->text_hidden_states.has_value());
  ZT_REQUIRE(got->text_token_tags.has_value());
  ZT_CHECK_EQ(got->text_token_tags->path, std::string(kStage) + "/text_token_tags.safetensors");
  ZT_REQUIRE(got->initial_video_noise.has_value());
  ZT_CHECK_EQ(got->initial_video_noise->path, std::string(kStage) + "/video_noise.safetensors");
  ZT_REQUIRE(got->initial_audio_noise.has_value());
  ZT_CHECK_EQ(got->initial_audio_noise->path, std::string(kStage) + "/audio_noise.safetensors");
  ZT_CHECK_EQ(got->attention_mode, std::string("veda"));
  ZT_CHECK_EQ(got->attention_sparsity, 0.625F);
  ZT_REQUIRE(got->first_frame_latent.has_value());
  ZT_CHECK_EQ(got->first_frame_latent->path, std::string(kStage) + "/first_frame_latent.safetensors");
  ZT_REQUIRE(got->end_frame_latent.has_value());
  ZT_CHECK_EQ(got->end_frame_latent->path, std::string(kStage) + "/end_frame_latent.safetensors");
  ZT_CHECK(encode_command(*back) == encoded);

  // Where the sparsity is written as the schema says: fixed32, field 29 (tag ed01).
  ZT_CHECK(hex_encode(encoded).find("ed010000203f") != std::string::npos);

  // A spec without the new fields (every other family, and the H3 default attention) writes none of them.
  GenerateSpec plain;
  plain.model_id = "ltx25_distilled";
  plain.steps = 8;
  Command plain_command;
  plain_command.body = plain;
  const Result<Command> plain_back = decode_command(encode_command(plain_command));
  ZT_REQUIRE_OK(plain_back);
  const auto* plain_got = std::get_if<GenerateSpec>(&plain_back->body);
  ZT_REQUIRE(plain_got != nullptr);
  ZT_CHECK(!plain_got->text_token_tags.has_value() && !plain_got->initial_video_noise.has_value() &&
           !plain_got->initial_audio_noise.has_value() && !plain_got->first_frame_latent.has_value() &&
           !plain_got->end_frame_latent.has_value());
  ZT_CHECK(plain_got->attention_mode.empty() && plain_got->attention_sparsity == 0.0F);
}

ZT_TEST(ipc_messages, the_gateways_own_h3_generate_decodes_including_a_sparsity_it_wrote_as_a_double) {
  const Result<Command> command = decode_command(from_hex(kGatewayH3Command));
  ZT_REQUIRE_OK(command);
  const auto* spec = std::get_if<GenerateSpec>(&command->body);
  ZT_REQUIRE(spec != nullptr);
  ZT_CHECK_EQ(spec->model_id, std::string("h3_fl2va"));
  ZT_CHECK_EQ(spec->prompt, std::string("a heron lifts off a pond"));
  ZT_CHECK_EQ(spec->steps, 8u);
  ZT_CHECK_EQ(spec->width, 832u);
  ZT_CHECK_EQ(spec->height, 480u);
  ZT_CHECK_EQ(spec->seed, std::int64_t{1234});
  ZT_CHECK_EQ(spec->frames, 22u);
  ZT_CHECK_EQ(spec->format, std::string("h264"));
  ZT_REQUIRE(spec->text_hidden_states.has_value() && spec->text_token_tags.has_value() && spec->initial_video_noise.has_value() &&
             spec->initial_audio_noise.has_value() && spec->first_frame_latent.has_value() && spec->end_frame_latent.has_value());
  ZT_CHECK_EQ(spec->text_hidden_states->path, std::string(kStage) + "/text_hidden_states.safetensors");
  ZT_CHECK_EQ(spec->text_token_tags->path, std::string(kStage) + "/text_token_tags.safetensors");
  ZT_CHECK_EQ(spec->initial_video_noise->path, std::string(kStage) + "/video_noise.safetensors");
  ZT_CHECK_EQ(spec->initial_audio_noise->path, std::string(kStage) + "/audio_noise.safetensors");
  ZT_CHECK_EQ(spec->first_frame_latent->path, std::string(kStage) + "/first_frame_latent.safetensors");
  ZT_CHECK_EQ(spec->end_frame_latent->path, std::string(kStage) + "/end_frame_latent.safetensors");
  ZT_CHECK_EQ(spec->attention_mode, std::string("veda"));
  ZT_CHECK_EQ(spec->attention_sparsity, 0.5F);  // arrived as the fixed64 double 0.5

  // With the attention fields at their defaults the C++ encoder writes the gateway's bytes exactly.
  GenerateSpec plain = h3_spec();
  Command rebuilt;
  rebuilt.body = plain;
  ZT_CHECK(encode_command(rebuilt) == from_hex(kGatewayH3CommandDefaultAttention));
  const Result<Command> defaults = decode_command(from_hex(kGatewayH3CommandDefaultAttention));
  ZT_REQUIRE_OK(defaults);
  const auto* default_spec = std::get_if<GenerateSpec>(&defaults->body);
  ZT_REQUIRE(default_spec != nullptr);
  ZT_CHECK(default_spec->attention_mode.empty() && default_spec->attention_sparsity == 0.0F);
}

ZT_TEST(ipc_messages, the_h3_completion_carries_both_latents_typed_and_matches_the_gateways_bytes) {
  const Result<Event> event = decode_event(from_hex(kGatewayH3Completed));
  ZT_REQUIRE_OK(event);
  ZT_CHECK_EQ(event->name, std::string("job_completed"));
  ZT_CHECK_EQ(event->job_id, std::string("job"));
  ZT_CHECK_EQ(event->mode, std::string("native"));
  const auto* outcome = std::get_if<JobOutcome>(&event->body);
  ZT_REQUIRE(outcome != nullptr);
  ZT_CHECK_EQ(outcome->status, std::string("job_completed"));
  ZT_CHECK_EQ(outcome->wall_s, 2.5);
  ZT_REQUIRE(outcome->output_video_latent.has_value());
  ZT_CHECK_EQ(outcome->output_video_latent->path, std::string(kStage) + "/video_latent.safetensors");
  ZT_REQUIRE(outcome->output_audio_latent.has_value());
  ZT_CHECK_EQ(outcome->output_audio_latent->path, std::string(kStage) + "/audio_latent.safetensors");

  JobOutcome built;
  built.status = "job_completed";
  built.result_json = R"({"result":{"execution_mode":"hybrid"},"wall_s":2.5})";
  built.wall_s = 2.5;
  built.output_video_latent = staged_file("video_latent.safetensors");
  built.output_audio_latent = staged_file("audio_latent.safetensors");
  Event rebuilt;
  rebuilt.name = "job_completed";
  rebuilt.job_id = "job";
  rebuilt.ts_unix_ns = event->ts_unix_ns;
  rebuilt.mode = "native";
  rebuilt.body = built;
  ZT_CHECK(encode_event(rebuilt) == from_hex(kGatewayH3Completed));

  // An outcome that returns no latents writes neither field.
  JobOutcome bare;
  bare.status = "job_failed";
  Event bare_event;
  bare_event.name = "job_failed";
  bare_event.body = bare;
  const Result<Event> bare_back = decode_event(encode_event(bare_event));
  ZT_REQUIRE_OK(bare_back);
  const auto* bare_outcome = std::get_if<JobOutcome>(&bare_back->body);
  ZT_REQUIRE(bare_outcome != nullptr);
  ZT_CHECK(!bare_outcome->output_video_latent.has_value() && !bare_outcome->output_audio_latent.has_value());
}

ZT_TEST(ipc_messages, the_new_h3_fields_refuse_a_wrong_wire_type_instead_of_guessing) {
  const auto command_with = [](const wire::Writer& generate) {
    wire::Writer command;
    command.put_message(1, generate);
    return command;
  };
  wire::Writer tags_as_varint;
  tags_as_varint.put_uint(25, 7);
  ZT_CHECK_ERR_MSG(decode_command(command_with(tags_as_varint).bytes()), Errc::Corrupt, "field 25");
  wire::Writer mode_as_varint;
  mode_as_varint.put_uint(28, 1);
  ZT_CHECK_ERR_MSG(decode_command(command_with(mode_as_varint).bytes()), Errc::Corrupt, "field 28");
  wire::Writer sparsity_as_varint;
  sparsity_as_varint.put_uint(29, 1);
  ZT_CHECK_ERR_MSG(decode_command(command_with(sparsity_as_varint).bytes()), Errc::Corrupt, "field 29");
  wire::Writer sparsity_out_of_range;
  sparsity_out_of_range.put_double(29, 1e300);
  ZT_CHECK_ERR_MSG(decode_command(command_with(sparsity_out_of_range).bytes()), Errc::Corrupt, "does not fit");

  // Outcome fields 7 and 8 are messages.
  wire::Writer outcome;
  outcome.put_string(1, "job_completed").put_uint(7, 1);
  wire::Writer event;
  event.put_string(1, "job_completed").put_message(13, outcome);
  ZT_CHECK_ERR_MSG(decode_event(event.bytes()), Errc::Corrupt, "field 7");
}

// ------------------------------------------------------------------------------------- protocol 1.3

ZT_TEST(ipc_messages, the_adapter_descriptor_of_protocol_1_3_round_trips_with_every_field) {
  GenerateSpec spec;
  spec.model_id = "conformance";
  spec.steps = 2;
  LoraSpec full;
  full.name = "style.safetensors";
  full.strength = 0.8;
  full.path = "S:/Zethus/ckpts/loras/ltx2/style.safetensors";
  full.rank = 32;
  full.alpha = 16.0;
  LoraSpec negative;
  negative.name = "undo.safetensors";
  negative.strength = -0.25;
  negative.rank = 8;
  spec.loras = {full, negative};
  Command command;
  command.body = spec;
  const Bytes encoded = encode_command(command);
  const Result<Command> back = decode_command(encoded);
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr);
  ZT_REQUIRE_EQ(got->loras.size(), 2u);
  ZT_CHECK_EQ(got->loras[0].name, std::string("style.safetensors"));
  ZT_CHECK(got->loras[0].strength == 0.8);
  ZT_CHECK_EQ(got->loras[0].path, std::string("S:/Zethus/ckpts/loras/ltx2/style.safetensors"));
  ZT_CHECK_EQ(got->loras[0].rank, 32u);
  ZT_CHECK(got->loras[0].alpha == 16.0);
  ZT_CHECK_EQ(got->loras[1].name, std::string("undo.safetensors"));
  ZT_CHECK(got->loras[1].strength == -0.25);
  ZT_CHECK(got->loras[1].path.empty());  // proto3: what was not set stays at its default
  ZT_CHECK_EQ(got->loras[1].rank, 8u);
  ZT_CHECK(got->loras[1].alpha == 0.0);
  ZT_CHECK(encode_command(*back) == encoded);

  // The first entry laid out the way the schema says, spelled byte by byte and not through the Writer under test:
  // GenerateSpec.loras (field 24, 85 bytes) { name 1, strength 2 (0.8), path 3 (44 bytes), rank 4 (32), alpha 5 (16.0) }.
  const Bytes entry = from_hex("c20155"                                                  // tag 24 (len), length 85
                               "0a11" + hex_encode(byte_view("style.safetensors")) +     // 1: name
                               "119a9999999999e93f"                                      // 2: strength, the double 0.8
                               "1a2c" + hex_encode(byte_view("S:/Zethus/ckpts/loras/ltx2/style.safetensors")) +  // 3: path
                               "2020"                                                    // 4: rank 32
                               "290000000000003040");                                    // 5: alpha, the double 16.0
  ZT_REQUIRE_EQ(entry.size(), 88u);
  ZT_CHECK(std::search(encoded.begin(), encoded.end(), entry.begin(), entry.end()) != encoded.end());
}

ZT_TEST(ipc_messages, an_adapter_of_protocol_1_2_decodes_with_the_new_fields_unset_and_keeps_its_bytes) {
  // What a 1.2 gateway writes: name and strength only, inside GenerateSpec.loras (tag 24).
  wire::Writer lora;
  lora.put_string(1, "style.safetensors").put_double(2, 0.8);
  wire::Writer generate;
  generate.put_string(1, "ltx25_distilled").put_message(24, lora);
  wire::Writer command;
  command.put_message(1, generate);
  const Result<Command> back = decode_command(command.bytes());
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr);
  ZT_REQUIRE_EQ(got->loras.size(), 1u);
  ZT_CHECK_EQ(got->loras[0].name, std::string("style.safetensors"));
  ZT_CHECK(got->loras[0].strength == 0.8);
  ZT_CHECK(got->loras[0].path.empty() && got->loras[0].rank == 0u && got->loras[0].alpha == 0.0);
  // writing it back gives the 1.2 bytes: a core that echoes an adapter adds nothing the sender did not give
  ZT_CHECK(encode_command(*back) == Bytes(command.bytes().begin(), command.bytes().end()));
}

ZT_TEST(ipc_messages, the_adapter_descriptor_skips_unknown_fields_and_refuses_a_wrong_wire_type) {
  const auto command_with = [](const wire::Writer& lora) {
    wire::Writer generate;
    generate.put_message(24, lora);
    wire::Writer command;
    command.put_message(1, generate);
    return command;
  };

  // a newer peer's inner field (here 9, a string, and 12, a fixed64) is skipped; the known ones still arrive
  wire::Writer newer;
  newer.put_string(1, "a.safetensors").put_double(2, 1.0).put_string(9, "future").put_double(12, 2.5).put_uint(4, 16);
  const Result<Command> skipped = decode_command(command_with(newer).bytes());
  ZT_REQUIRE_OK(skipped);
  const auto* got = std::get_if<GenerateSpec>(&skipped->body);
  ZT_REQUIRE(got != nullptr && got->loras.size() == 1u);
  ZT_CHECK_EQ(got->loras[0].rank, 16u);

  wire::Writer path_as_varint;
  path_as_varint.put_uint(3, 5);
  ZT_CHECK_ERR_MSG(decode_command(command_with(path_as_varint).bytes()), Errc::Corrupt, "field 3");
  wire::Writer rank_as_string;
  rank_as_string.put_string(4, "32");
  ZT_CHECK_ERR_MSG(decode_command(command_with(rank_as_string).bytes()), Errc::Corrupt, "field 4");
  wire::Writer alpha_as_varint;
  alpha_as_varint.put_uint(5, 16);
  ZT_CHECK_ERR_MSG(decode_command(command_with(alpha_as_varint).bytes()), Errc::Corrupt, "field 5");
  wire::Writer rank_too_wide;
  rank_too_wide.put_uint(4, 0x1'0000'0000ull);  // rank is 32 bits
  ZT_CHECK_ERR_MSG(decode_command(command_with(rank_too_wide).bytes()), Errc::Corrupt, "32 bits");
  wire::Writer path_not_text;
  path_not_text.put_string(3, std::string("\xC3\x28", 2));
  ZT_CHECK_ERR_MSG(decode_command(command_with(path_not_text).bytes()), Errc::Corrupt, "UTF-8");
}

// ------------------------------------------------------------------------------------- protocol 1.4 and 1.5

// 1.9: EnhancePromptSpec.thinking_tokens (tag 7) carries a Prompt+ rewrite's reasoning allowance, written with explicit presence. The
// pin moved with the bump; the golden frames were regenerated with tools/ops/make_ipc_golden_frames.py.
ZT_TEST(ipc_messages, the_core_speaks_protocol_1_9) {
  ZT_CHECK_EQ(kProtocolMajor, 1u);
  ZT_CHECK_EQ(kProtocolMinor, 9u);
}

// 1.6: GenerateSpec.first_picture_rgb and last_picture_rgb (tags 36 and 37, PayloadRefs naming raw pixel files) hand an H3 job's pictures to the core's own picture
// stage. Absent reads unset, the two ride independently, tag 35 stays unassigned, and a 1.5 frame decodes with both unset.
ZT_TEST(ipc_messages, the_pictures_of_protocol_1_6_ride_tags_36_and_37_as_paths) {
  GenerateSpec spec;
  spec.model_id = "h3_eros";
  spec.first_picture_rgb = PayloadRef{std::nullopt, std::nullopt, "S:/Temp/ipc_staging/job/first_picture.rgb"};
  spec.last_picture_rgb = PayloadRef{std::nullopt, std::nullopt, "S:/Temp/ipc_staging/job/last_picture.rgb"};
  const Result<Command> back = decode_command(encode_command(Command{spec}));
  ZT_REQUIRE_OK(back);
  const auto* g = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(g != nullptr);
  ZT_REQUIRE(g->first_picture_rgb.has_value() && g->last_picture_rgb.has_value());
  ZT_CHECK_EQ(g->first_picture_rgb->path, std::string("S:/Temp/ipc_staging/job/first_picture.rgb"));
  ZT_CHECK_EQ(g->last_picture_rgb->path, std::string("S:/Temp/ipc_staging/job/last_picture.rgb"));
  ZT_CHECK(!g->first_picture_rgb->inline_bytes.has_value() && !g->last_picture_rgb->region.has_value());

  GenerateSpec only_first;
  only_first.model_id = "h3_eros";
  only_first.first_picture_rgb = PayloadRef{std::nullopt, std::nullopt, "first.rgb"};
  const Result<Command> one = decode_command(encode_command(Command{only_first}));
  ZT_REQUIRE_OK(one);
  const auto* f = std::get_if<GenerateSpec>(&one->body);
  ZT_REQUIRE(f != nullptr);
  ZT_CHECK(f->first_picture_rgb.has_value() && !f->last_picture_rgb.has_value());

  GenerateSpec plain;
  plain.model_id = "h3_eros";
  const Result<Command> unset = decode_command(encode_command(Command{plain}));
  ZT_REQUIRE_OK(unset);
  const auto* u = std::get_if<GenerateSpec>(&unset->body);
  ZT_REQUIRE(u != nullptr);
  ZT_CHECK(!u->first_picture_rgb.has_value() && !u->last_picture_rgb.has_value());

  wire::Writer old_frame;  // a 1.5 sender never wrote the fields
  old_frame.put_string(1, "h3_eros").put_uint(4, 20).put_bool(34, true);
  wire::Writer cmd;
  cmd.put_message(1, old_frame);
  const Result<Command> from_old = decode_command(cmd.bytes());
  ZT_REQUIRE_OK(from_old);
  const auto* o = std::get_if<GenerateSpec>(&from_old->body);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(!o->first_picture_rgb.has_value() && !o->last_picture_rgb.has_value() && o->decode_outputs);
}

ZT_TEST(ipc_messages, a_picture_reference_that_is_not_a_message_is_refused_by_field) {
  wire::Writer spec;
  spec.put_string(1, "h3_eros").put_uint(36, 7);  // a varint where the PayloadRef message belongs
  wire::Writer cmd;
  cmd.put_message(1, spec);
  ZT_CHECK_ERR_MSG(decode_command(cmd.bytes()), Errc::Corrupt, "field 36");
}

// 1.5: GenerateSpec.decode_outputs (tag 34, a bool) asks the core to decode an H3 clip itself. Absent reads false, and a 1.4 frame decodes with it unset.
ZT_TEST(ipc_messages, the_decode_request_of_protocol_1_5_rides_tag_34) {
  GenerateSpec spec;
  spec.model_id = "minimax_h3_eros";
  spec.decode_outputs = true;
  const Result<Command> back = decode_command(encode_command(Command{spec}));
  ZT_REQUIRE_OK(back);
  const auto* g = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(g != nullptr);
  ZT_CHECK(g->decode_outputs);
  GenerateSpec plain;
  plain.model_id = "minimax_h3_eros";
  const Result<Command> unset = decode_command(encode_command(Command{plain}));
  ZT_REQUIRE_OK(unset);
  const auto* u = std::get_if<GenerateSpec>(&unset->body);
  ZT_REQUIRE(u != nullptr);
  ZT_CHECK(!u->decode_outputs);
  wire::Writer old_frame;  // a 1.4 sender never wrote the field
  old_frame.put_string(1, "minimax_h3_eros").put_uint(4, 20);
  wire::Writer cmd;
  cmd.put_message(1, old_frame);
  const Result<Command> from_old = decode_command(cmd.bytes());
  ZT_REQUIRE_OK(from_old);
  const auto* o = std::get_if<GenerateSpec>(&from_old->body);
  ZT_REQUIRE(o != nullptr);
  ZT_CHECK(!o->decode_outputs);
  ZT_CHECK_EQ(o->steps, 20u);
}

// 1.4: GenerateSpec.text_token_ids (tag 33, a PayloadRef carrying int32 little endian ids inline) in place of the staged text states; tag 32
// stays unassigned.
ZT_TEST(ipc_messages, the_prompt_token_ids_of_protocol_1_4_ride_tag_33_as_an_inline_payload) {
  const std::vector<std::int32_t> ids = {2, 1000, 258884, 7};
  Bytes packed(ids.size() * 4);
  std::memcpy(packed.data(), ids.data(), packed.size());
  GenerateSpec spec;
  spec.model_id = "ltx25_distilled";
  spec.steps = 8;
  PayloadRef ref;
  ref.inline_bytes = packed;
  spec.text_token_ids = ref;
  Command command;
  command.body = spec;
  const Bytes encoded = encode_command(command);
  const Result<Command> back = decode_command(encoded);
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr);
  ZT_REQUIRE(got->text_token_ids.has_value());
  ZT_REQUIRE(got->text_token_ids->inline_bytes.has_value());
  ZT_CHECK(*got->text_token_ids->inline_bytes == packed);
  ZT_CHECK(got->text_token_ids->path.empty() && !got->text_token_ids->region.has_value());
  ZT_CHECK(!got->text_hidden_states.has_value());  // the staged states are another field entirely
  ZT_CHECK_EQ(got->model_id, std::string("ltx25_distilled"));
  ZT_CHECK_EQ(got->steps, 8u);
  ZT_CHECK(encode_command(*back) == encoded);

  // The field laid out the way the schema says, spelled byte by byte and not through the Writer under test: key (33 << 3 | 2) = 266 = 8a 02,
  // then PayloadRef { inline_bytes (1): the 16 bytes }, 18 bytes in all.
  const Bytes field = from_hex("8a0212" "0a10" + hex_encode(packed));
  ZT_CHECK(std::search(encoded.begin(), encoded.end(), field.begin(), field.end()) != encoded.end());

  // A spec that names none decodes with none, and writes nothing at tag 33.
  GenerateSpec plain;
  plain.model_id = "ltx25_distilled";
  Command plain_command;
  plain_command.body = plain;
  const Bytes plain_bytes = encode_command(plain_command);
  const Result<Command> plain_back = decode_command(plain_bytes);
  ZT_REQUIRE_OK(plain_back);
  ZT_CHECK(!std::get<GenerateSpec>(plain_back->body).text_token_ids.has_value());
  const Bytes key = from_hex("8a02");
  ZT_CHECK(std::search(plain_bytes.begin(), plain_bytes.end(), key.begin(), key.end()) == plain_bytes.end());
}

ZT_TEST(ipc_messages, the_prompt_token_ids_refuse_a_wrong_wire_type_and_a_file_path_survives_the_codec) {
  const auto command_with = [](const wire::Writer& generate) {
    wire::Writer command;
    command.put_message(1, generate);
    return command;
  };
  wire::Writer as_varint;
  as_varint.put_uint(33, 5);
  ZT_CHECK_ERR_MSG(decode_command(command_with(as_varint).bytes()), Errc::Corrupt, "field 33");
  wire::Writer as_string;
  as_string.put_string(33, "ids");  // the right wire type, but the bytes are not a PayloadRef: cut short inside a field
  ZT_CHECK_ERR(decode_command(command_with(as_string).bytes()), Errc::Corrupt);

  // A path in place of the inline bytes is a payload the door refuses by name (ipc_engine_test); the codec carries it as it carries any other.
  GenerateSpec spec;
  PayloadRef ref;
  ref.path = "ids.bin";
  spec.text_token_ids = ref;
  Command command;
  command.body = spec;
  const Result<Command> back = decode_command(encode_command(command));
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr && got->text_token_ids.has_value());
  ZT_CHECK_EQ(got->text_token_ids->path, std::string("ids.bin"));
  ZT_CHECK(!got->text_token_ids->inline_bytes.has_value());
}

// ------------------------------------------------------------------------------------- protocol 1.7

// 1.7: GenerateSpec.first_frame_pixels (tag 38) and end_frame_pixels (tag 39), each a PayloadRef whose path names a file of prepared float32 pixels (the
// core's own picture stage, in place of the encoder's staged latents at tags 30 and 31).
ZT_TEST(ipc_messages, the_picture_pixels_of_protocol_1_7_ride_tags_38_and_39_as_file_paths) {
  GenerateSpec spec;
  spec.model_id = "ltx25_distilled";
  spec.steps = 8;
  spec.denoising_strength = 0.75;
  PayloadRef start_ref;
  start_ref.path = "/s/first.safetensors";
  PayloadRef end_ref;
  end_ref.path = "/s/end.safetensors";
  spec.first_frame_pixels = start_ref;
  spec.end_frame_pixels = end_ref;
  Command command;
  command.body = spec;
  const Bytes encoded = encode_command(command);
  const Result<Command> back = decode_command(encoded);
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr);
  ZT_REQUIRE(got->first_frame_pixels.has_value() && got->end_frame_pixels.has_value());
  ZT_CHECK_EQ(got->first_frame_pixels->path, std::string("/s/first.safetensors"));
  ZT_CHECK_EQ(got->end_frame_pixels->path, std::string("/s/end.safetensors"));
  ZT_CHECK(!got->first_frame_pixels->inline_bytes.has_value() && !got->first_frame_pixels->region.has_value());
  ZT_CHECK(!got->first_frame_latent.has_value() && !got->end_frame_latent.has_value());  // the staged latents are other fields entirely
  ZT_CHECK(!got->image_start.has_value() && !got->image_end.has_value());                  // and the pictures' own refs are not implied
  ZT_CHECK_EQ(got->model_id, std::string("ltx25_distilled"));
  ZT_CHECK_EQ(got->steps, 8u);
  ZT_CHECK_EQ(got->denoising_strength, 0.75);
  ZT_CHECK(encode_command(*back) == encoded);

  // The fields laid out the way the schema says, spelled byte by byte and not through the Writer under test: key (38 << 3 | 2) = 306 = b2 02 and
  // (39 << 3 | 2) = 314 = ba 02, then PayloadRef { path (3): the string }: 22 bytes for the 20 of the first path (key 1a, length 14), 20 for the 18 of the second.
  ZT_CHECK_EQ(start_ref.path.size(), std::size_t{20});
  ZT_CHECK_EQ(end_ref.path.size(), std::size_t{18});
  const Bytes first_field = from_hex("b202" "16" "1a14" + hex_encode(Bytes(start_ref.path.begin(), start_ref.path.end())));
  const Bytes end_field = from_hex("ba02" "14" "1a12" + hex_encode(Bytes(end_ref.path.begin(), end_ref.path.end())));
  ZT_CHECK(std::search(encoded.begin(), encoded.end(), first_field.begin(), first_field.end()) != encoded.end());
  ZT_CHECK(std::search(encoded.begin(), encoded.end(), end_field.begin(), end_field.end()) != encoded.end());

  // One picture alone: only its own tag is written, and the other decodes as none.
  GenerateSpec only_start = spec;
  only_start.end_frame_pixels.reset();
  Command only_start_command;
  only_start_command.body = only_start;
  const Bytes only_start_bytes = encode_command(only_start_command);
  const Result<Command> only_start_back = decode_command(only_start_bytes);
  ZT_REQUIRE_OK(only_start_back);
  ZT_CHECK(std::get<GenerateSpec>(only_start_back->body).first_frame_pixels.has_value());
  ZT_CHECK(!std::get<GenerateSpec>(only_start_back->body).end_frame_pixels.has_value());
  ZT_CHECK(std::search(only_start_bytes.begin(), only_start_bytes.end(), first_field.begin(), first_field.end()) != only_start_bytes.end());
  const Bytes end_key = from_hex("ba02");
  ZT_CHECK(std::search(only_start_bytes.begin(), only_start_bytes.end(), end_key.begin(), end_key.end()) == only_start_bytes.end());

  // A spec that names none (the shape of every 1.4 frame) decodes with none, and writes nothing at tags 38 and 39.
  GenerateSpec plain;
  plain.model_id = "ltx25_distilled";
  Command plain_command;
  plain_command.body = plain;
  const Bytes plain_bytes = encode_command(plain_command);
  const Result<Command> plain_back = decode_command(plain_bytes);
  ZT_REQUIRE_OK(plain_back);
  ZT_CHECK(!std::get<GenerateSpec>(plain_back->body).first_frame_pixels.has_value());
  ZT_CHECK(!std::get<GenerateSpec>(plain_back->body).end_frame_pixels.has_value());
  const Bytes first_key = from_hex("b202");
  ZT_CHECK(std::search(plain_bytes.begin(), plain_bytes.end(), first_key.begin(), first_key.end()) == plain_bytes.end());
  ZT_CHECK(std::search(plain_bytes.begin(), plain_bytes.end(), end_key.begin(), end_key.end()) == plain_bytes.end());
}

ZT_TEST(ipc_messages, the_picture_pixels_refuse_a_wrong_wire_type_and_keep_the_staged_latent_fields_apart) {
  const auto command_with = [](const wire::Writer& generate) {
    wire::Writer command;
    command.put_message(1, generate);
    return command;
  };
  for (const std::uint32_t tag : {38u, 39u}) {
    wire::Writer as_varint;
    as_varint.put_uint(tag, 5);
    ZT_CHECK_ERR_MSG(decode_command(command_with(as_varint).bytes()), Errc::Corrupt, "field " + std::to_string(tag));
    wire::Writer as_string;
    as_string.put_string(tag, "pixels");  // the right wire type, but the bytes are not a PayloadRef: cut short inside a field
    ZT_CHECK_ERR(decode_command(command_with(as_string).bytes()), Errc::Corrupt);
  }

  // A 1.4 frame with a staged latent for each picture (tags 30 and 31) and a 1.7 frame with pixels for each (38 and 39) decode into their own fields,
  // and a frame that names both keeps both: the door, not the codec, refuses a picture given twice (ipc_engine_test).
  GenerateSpec spec;
  PayloadRef latent;
  latent.path = "first_frame_latent.safetensors";
  PayloadRef pixels;
  pixels.path = "first_frame_pixels.safetensors";
  spec.first_frame_latent = latent;
  spec.first_frame_pixels = pixels;
  Command command;
  command.body = spec;
  const Result<Command> back = decode_command(encode_command(command));
  ZT_REQUIRE_OK(back);
  const auto* got = std::get_if<GenerateSpec>(&back->body);
  ZT_REQUIRE(got != nullptr && got->first_frame_latent.has_value() && got->first_frame_pixels.has_value());
  ZT_CHECK_EQ(got->first_frame_latent->path, std::string("first_frame_latent.safetensors"));
  ZT_CHECK_EQ(got->first_frame_pixels->path, std::string("first_frame_pixels.safetensors"));
  ZT_CHECK(!got->end_frame_latent.has_value() && !got->end_frame_pixels.has_value());
}

ZT_TEST(ipc_messages, the_other_commands_round_trip_and_unimplemented_ones_keep_only_their_identity) {
  Command cancel;
  cancel.body = CancelCmd{"job-9", "gateway cancel"};
  const Result<Command> cancel_back = decode_command(encode_command(cancel));
  ZT_REQUIRE_OK(cancel_back);
  ZT_REQUIRE(std::holds_alternative<CancelCmd>(cancel_back->body));
  ZT_CHECK_EQ(std::get<CancelCmd>(cancel_back->body).job_id, std::string("job-9"));
  ZT_CHECK_EQ(std::get<CancelCmd>(cancel_back->body).reason, std::string("gateway cancel"));

  Command settings;
  settings.body = SettingsCmd{4, "auto"};
  const Result<Command> settings_back = decode_command(encode_command(settings));
  ZT_REQUIRE_OK(settings_back);
  ZT_CHECK_EQ(std::get<SettingsCmd>(settings_back->body).memory_profile, 4u);
  ZT_CHECK_EQ(std::get<SettingsCmd>(settings_back->body).attention, std::string("auto"));

  Command shutdown;
  shutdown.body = ShutdownCmd{true};
  const Result<Command> shutdown_back = decode_command(encode_command(shutdown));
  ZT_REQUIRE_OK(shutdown_back);
  ZT_CHECK(std::get<ShutdownCmd>(shutdown_back->body).graceful);

  Command ping;
  ping.body = PingCmd{std::numeric_limits<std::uint64_t>::max()};
  const Result<Command> ping_back = decode_command(encode_command(ping));
  ZT_REQUIRE_OK(ping_back);
  ZT_CHECK_EQ(std::get<PingCmd>(ping_back->body).nonce, std::numeric_limits<std::uint64_t>::max());

  Command enhance;
  enhance.body = EnhancePromptSpec{"a rainy alley", "prompt+", PayloadRef{std::nullopt, std::nullopt, "ref.png"}, 99, "krea2_turbo", "image"};
  const Result<Command> enhance_back = decode_command(encode_command(enhance));
  ZT_REQUIRE_OK(enhance_back);
  ZT_REQUIRE(std::holds_alternative<EnhancePromptSpec>(enhance_back->body));
  const auto& enh = std::get<EnhancePromptSpec>(enhance_back->body);
  ZT_CHECK_EQ(enh.prompt, std::string("a rainy alley"));
  ZT_CHECK_EQ(enh.mode, std::string("prompt+"));
  ZT_REQUIRE(enh.image.has_value());
  ZT_CHECK_EQ(enh.image->path, std::string("ref.png"));
  ZT_CHECK_EQ(enh.seed, 99);
  ZT_CHECK_EQ(enh.family, std::string("krea2_turbo"));
  ZT_CHECK_EQ(enh.generation_kind, std::string("image"));
  // A request that names no thinking allowance carries no field 7 (handoff Section 5): the bytes are what they were before it.
  ZT_CHECK(!enh.thinking_tokens.has_value());

  // The thinking allowance is presence-aware on the wire: 0 is a value (no thinking) and travels as one; absent stays absent. And
  // a frame from a gateway that never heard of the field (no field 7) reads as "not named".
  Command thinking;
  thinking.body = EnhancePromptSpec{"a rainy alley", "prompt+", std::nullopt, 0, "krea2_turbo", "image", std::int64_t{0}};
  const Result<Command> thinking_back = decode_command(encode_command(thinking));
  ZT_REQUIRE_OK(thinking_back);
  ZT_REQUIRE(std::holds_alternative<EnhancePromptSpec>(thinking_back->body));
  const auto& named = std::get<EnhancePromptSpec>(thinking_back->body);
  ZT_REQUIRE(named.thinking_tokens.has_value());
  ZT_CHECK_EQ(*named.thinking_tokens, std::int64_t{0});
  ZT_CHECK_EQ(named.seed, std::int64_t{0});
  const std::vector<std::uint8_t> named_frame = encode_command(thinking);
  Command unnamed;
  unnamed.body = EnhancePromptSpec{"a rainy alley", "prompt+", std::nullopt, 0, "krea2_turbo", "image"};
  const Result<Command> unnamed_back = decode_command(encode_command(unnamed));
  ZT_REQUIRE_OK(unnamed_back);
  ZT_CHECK(!std::get<EnhancePromptSpec>(unnamed_back->body).thinking_tokens.has_value());
  ZT_CHECK(named_frame.size() > encode_command(unnamed).size());  // the allowance is on the wire, zero included
  Command brief;
  brief.body = EnhancePromptSpec{"a rainy alley", "prompt+", std::nullopt, 7, "krea2_turbo", "image", std::int64_t{64}};
  const Result<Command> brief_back = decode_command(encode_command(brief));
  ZT_REQUIRE_OK(brief_back);
  ZT_CHECK_EQ(*std::get<EnhancePromptSpec>(brief_back->body).thinking_tokens, std::int64_t{64});

  Command up;
  up.body = UpscaleSpec{"fast4x", "", PayloadRef{std::nullopt, std::nullopt, "pic.png"}, 0.0, "png", 2.0};
  const Result<Command> up_back = decode_command(encode_command(up));
  ZT_REQUIRE_OK(up_back);
  ZT_REQUIRE(std::holds_alternative<UpscaleSpec>(up_back->body));
  const auto& up_s = std::get<UpscaleSpec>(up_back->body);
  ZT_CHECK_EQ(up_s.mode, std::string("fast4x"));
  ZT_REQUIRE(up_s.input.has_value());
  ZT_CHECK_EQ(up_s.input->path, std::string("pic.png"));
  ZT_CHECK_EQ(up_s.format, std::string("png"));
  ZT_CHECK_NEAR(up_s.scale, 2.0, 1e-6);

  // benchmark (6) arrives with a body this core does not parse.
  for (std::uint32_t field : {6u}) {
    wire::Writer w;
    w.put_message(field, wire::Writer().put_string(1, "anything"));
    const Result<Command> other = decode_command(w.bytes());
    ZT_REQUIRE_OK(other);
    ZT_REQUIRE(std::holds_alternative<UnimplementedCommand>(other->body));
    ZT_CHECK_EQ(std::get<UnimplementedCommand>(other->body).field, field);
  }
  ZT_CHECK_EQ(std::string(command_name(4)), std::string("upscale"));
  ZT_CHECK_EQ(std::string(command_name(5)), std::string("enhance_prompt"));
  ZT_CHECK_EQ(std::string(command_name(6)), std::string("benchmark"));
  ZT_CHECK_EQ(std::string(command_name(1)), std::string("generate"));
  ZT_CHECK_EQ(std::string(command_name(77)), std::string("unknown"));

  // No body at all, and a field of a later version: both decode to "nothing to do".
  const Result<Command> empty = decode_command({});
  ZT_REQUIRE_OK(empty);
  ZT_CHECK(std::holds_alternative<std::monostate>(empty->body));
  wire::Writer future;
  future.put_message(9, wire::Writer().put_uint(1, 1));
  const Result<Command> future_back = decode_command(future.bytes());
  ZT_REQUIRE_OK(future_back);
  ZT_CHECK(std::holds_alternative<std::monostate>(future_back->body));

  // Two bodies are ambiguous, and ambiguity is refused rather than resolved.
  wire::Writer two;
  two.put_message(8, wire::Writer().put_uint(1, 1)).put_message(2, wire::Writer().put_string(1, "j"));
  ZT_CHECK_ERR_MSG(decode_command(two.bytes()), Errc::Corrupt, "more than one body");
}

// SettingsCmd field 3 (IPC 1.2): the budget, in megabytes, of the resident block bank for the next job. 0 is "not given" and is what a sender that
// predates the field means.
ZT_TEST(ipc_messages, the_settings_command_carries_the_resident_bank_budget_and_an_older_sender_leaves_it_unset) {
  Command settings;
  settings.body = SettingsCmd{4, "", 10500};
  const Bytes bytes = encode_command(settings);
  const Result<Command> back = decode_command(bytes);
  ZT_REQUIRE_OK(back);
  ZT_REQUIRE(std::holds_alternative<SettingsCmd>(back->body));
  ZT_CHECK_EQ(std::get<SettingsCmd>(back->body).memory_profile, 4u);
  ZT_CHECK_EQ(std::get<SettingsCmd>(back->body).attention, std::string());
  ZT_CHECK_EQ(std::get<SettingsCmd>(back->body).resident_budget_mb, 10500u);
  ZT_CHECK(encode_command(*back) == bytes);

  // the budget alone, and the largest a 32-bit field holds
  settings.body = SettingsCmd{0, "", 0xFFFFFFFFu};
  const Result<Command> alone = decode_command(encode_command(settings));
  ZT_REQUIRE_OK(alone);
  ZT_CHECK_EQ(std::get<SettingsCmd>(alone->body).memory_profile, 0u);
  ZT_CHECK_EQ(std::get<SettingsCmd>(alone->body).resident_budget_mb, 0xFFFFFFFFu);

  // a sender of the 1.1 message (fields 1 and 2 only) gives no budget
  wire::Writer older_settings;
  older_settings.put_uint(1, 4).put_string(2, "");
  wire::Writer older;
  older.put_message(3, older_settings);
  const Result<Command> older_back = decode_command(older.bytes());
  ZT_REQUIRE_OK(older_back);
  ZT_REQUIRE(std::holds_alternative<SettingsCmd>(older_back->body));
  ZT_CHECK_EQ(std::get<SettingsCmd>(older_back->body).memory_profile, 4u);
  ZT_CHECK_EQ(std::get<SettingsCmd>(older_back->body).resident_budget_mb, 0u);

  // the field is a number of 32 bits, and a wrong wire type is refused, not guessed at
  wire::Writer too_wide_settings;
  too_wide_settings.put_uint(3, 0x1'0000'0000ull);
  wire::Writer too_wide;
  too_wide.put_message(3, too_wide_settings);
  ZT_CHECK_ERR_MSG(decode_command(too_wide.bytes()), Errc::Corrupt, "32 bits");
  wire::Writer text_settings;
  text_settings.put_string(3, "10500");
  wire::Writer text;
  text.put_message(3, text_settings);
  ZT_CHECK_ERR_MSG(decode_command(text.bytes()), Errc::Corrupt, "field 3");
}

ZT_TEST(ipc_messages, events_round_trip_and_a_zero_spill_stays_on_the_wire) {
  Event step;
  step.name = "step_progress";
  step.job_id = "j1";
  step.ts_unix_ns = 1735689600000000000ull;
  step.mode = "native";
  StepProgress progress;
  progress.step = 2;
  progress.total_steps = 8;
  progress.step_time_s = 0.5;
  progress.vram_shared_mb = 0.0;  // measured, and zero: the acceptance signal
  progress.phase = "denoise";
  step.body = progress;
  const Bytes step_bytes = encode_event(step);
  const Result<Event> step_back = decode_event(step_bytes);
  ZT_REQUIRE_OK(step_back);
  const auto* sp = std::get_if<StepProgress>(&step_back->body);
  ZT_REQUIRE(sp != nullptr);
  ZT_CHECK_EQ(sp->step, 2u);
  ZT_REQUIRE(sp->step_time_s.has_value());
  ZT_CHECK_EQ(*sp->step_time_s, 0.5);
  ZT_REQUIRE(sp->vram_shared_mb.has_value());
  ZT_CHECK_EQ(*sp->vram_shared_mb, 0.0);
  ZT_CHECK(!sp->eta_seconds.has_value());  // never measured, so never claimed
  ZT_CHECK(!sp->vram_dedicated_mb.has_value());
  ZT_CHECK_EQ(sp->phase, std::string("denoise"));
  ZT_CHECK(encode_event(*step_back) == step_bytes);

  Event vram;
  vram.name = "vram";
  VramSample sample;
  sample.vram_dedicated_mb = 4100.0;
  sample.vram_shared_mb = 0.0;
  sample.vram_shared_allowance_mb = 1024.0;
  vram.body = sample;
  const Result<Event> vram_back = decode_event(encode_event(vram));
  ZT_REQUIRE_OK(vram_back);
  const auto* vs = std::get_if<VramSample>(&vram_back->body);
  ZT_REQUIRE(vs != nullptr);
  ZT_CHECK(vs->vram_shared_mb.has_value() && *vs->vram_shared_mb == 0.0);
  ZT_CHECK(!vs->vram_shared_process_mb.has_value());
  ZT_CHECK(vs->vram_shared_allowance_mb.has_value() && *vs->vram_shared_allowance_mb == 1024.0);

  Event latent;
  latent.name = "latent_frame";
  LatentFrame frame;
  frame.step = 2;
  frame.frame_idx = 1;
  frame.payload.inline_bytes = from_hex("52494646");
  latent.body = frame;
  const Result<Event> latent_back = decode_event(encode_event(latent));
  ZT_REQUIRE_OK(latent_back);
  const auto* lf = std::get_if<LatentFrame>(&latent_back->body);
  ZT_REQUIRE(lf != nullptr);
  ZT_CHECK_EQ(lf->frame_idx, 1u);
  ZT_CHECK(lf->payload.inline_bytes.has_value());

  Event done;
  done.name = "job_completed";
  done.job_id = "j1";
  JobOutcome outcome;
  outcome.status = "job_completed";
  outcome.result_json = R"({"result":{"steps":8}})";
  outcome.error = "";
  outcome.wall_s = 1.25;
  done.body = outcome;
  const Bytes done_bytes = encode_event(done);
  const Result<Event> done_back = decode_event(done_bytes);
  ZT_REQUIRE_OK(done_back);
  const auto* oc = std::get_if<JobOutcome>(&done_back->body);
  ZT_REQUIRE(oc != nullptr);
  ZT_CHECK_EQ(oc->status, std::string("job_completed"));
  ZT_CHECK_EQ(oc->result_json, std::string(R"({"result":{"steps":8}})"));
  ZT_CHECK_EQ(oc->wall_s, 1.25);
  ZT_CHECK_EQ(oc->cancel_latency_ms, 0.0);  // omitted at its default, read back as the default

  Event pong;
  pong.name = "pong";
  pong.body = GenericEvent{R"({"nonce":7})"};
  const Result<Event> pong_back = decode_event(encode_event(pong));
  ZT_REQUIRE_OK(pong_back);
  ZT_CHECK_EQ(std::get<GenericEvent>(pong_back->body).json, std::string(R"({"nonce":7})"));
}

ZT_TEST(ipc_messages, the_member_of_a_oneof_that_arrives_last_wins) {
  wire::Writer w;
  w.put_string(1, "x");
  w.put_message(10, wire::Writer().put_uint(1, 1));
  w.put_message(14, wire::Writer().put_bytes(1, byte_view("{}")));
  const Result<Event> event = decode_event(w.bytes());
  ZT_REQUIRE_OK(event);
  ZT_CHECK(std::holds_alternative<GenericEvent>(event->body));

  wire::Writer ref;
  ref.put_message(1, wire::Writer().put_uint(1, 1));  // not valid inline bytes framing, but bytes are bytes
  ref.put_message(2, wire::Writer().put_string(1, "region"));
  wire::Writer gen;
  gen.put_message(13, ref);
  wire::Writer cmd;
  cmd.put_message(1, gen);
  const Result<Command> decoded = decode_command(cmd.bytes());
  ZT_REQUIRE_OK(decoded);
  const auto* g = std::get_if<GenerateSpec>(&decoded->body);
  ZT_REQUIRE(g != nullptr && g->image_start.has_value());
  ZT_CHECK(g->image_start->region.has_value());
  ZT_CHECK(!g->image_start->inline_bytes.has_value());
}

ZT_TEST(ipc_messages, unknown_fields_from_a_newer_peer_are_skipped) {
  wire::Writer hello;
  hello.put_string(1, "zethus-gateway").put_uint(2, 1).put_uint(3, 4);
  hello.put_uint(99, 5).put_string(100, "future").put_double(101, 1.5);
  hello.put_message(4, wire::Writer().put_string(1, "protocol").put_string(2, "1.4").put_uint(9, 1));
  const Result<Hello> back = decode_hello(hello.bytes());
  ZT_REQUIRE_OK(back);
  ZT_CHECK_EQ(back->minor, 4u);
  ZT_REQUIRE_EQ(back->capabilities.size(), 1u);
  ZT_CHECK_EQ(back->capabilities[0].value, std::string("1.4"));
}

ZT_TEST(ipc_messages, a_wrong_wire_type_for_a_known_field_is_refused_not_guessed) {
  wire::Writer w;
  w.put_message(2, wire::Writer().put_uint(1, 1));  // Hello.major is a varint, not a message
  ZT_CHECK_ERR_MSG(decode_hello(w.bytes()), Errc::Corrupt, "field 2");

  wire::Writer big;
  big.put_uint(2, 0x1'0000'0000ull);  // Hello.major is 32 bits
  ZT_CHECK_ERR_MSG(decode_hello(big.bytes()), Errc::Corrupt, "32 bits");

  wire::Writer bad_text;
  bad_text.put_string(1, std::string("\xC3\x28", 2));
  ZT_CHECK_ERR_MSG(decode_hello(bad_text.bytes()), Errc::Corrupt, "UTF-8");
}

ZT_TEST(ipc_messages, repeated_fields_are_bounded) {
  wire::Writer hello;
  for (int i = 0; i < 4097; ++i) hello.put_message(4, std::span<const std::uint8_t>{});
  ZT_CHECK_ERR_MSG(decode_hello(hello.bytes()), Errc::Corrupt, "capabilities");

  wire::Writer gen;
  for (int i = 0; i < 4097; ++i) gen.put_message(15, std::span<const std::uint8_t>{});
  wire::Writer cmd;
  cmd.put_message(1, gen);
  ZT_CHECK_ERR_MSG(decode_command(cmd.bytes()), Errc::Corrupt, "guide frames");
}

ZT_TEST(ipc_messages, an_envelope_encodes_its_own_length_and_checksum) {
  Envelope env;
  env.protocol_major = 1;
  env.kind = static_cast<std::uint32_t>(MessageKind::Command);
  env.schema_revision = 1;
  env.sequence = 5;
  env.payload_length = 999;  // the caller's values are ignored
  env.payload_crc32 = 12345;
  env.payload = bytes_of("hello");
  const Result<Envelope> back = decode_envelope(encode_envelope(env));
  ZT_REQUIRE_OK(back);
  ZT_CHECK_EQ(back->payload_length, 5u);
  ZT_CHECK_EQ(back->payload_crc32, wire::crc32(back->payload));
  ZT_CHECK_EQ(back->sequence, std::uint64_t{5});
  ZT_CHECK(back->payload == env.payload);
  ZT_CHECK_EQ(std::string(reject_code_name(1)), std::string("PROTOCOL_MAJOR_MISMATCH"));
}

// ================================================================================================ golden

ZT_TEST(ipc_golden, every_frame_decodes_and_encodes_back_to_the_same_bytes) {
  const std::vector<GoldenEntry> entries = load_golden();
  ZT_REQUIRE(entries.size() >= 6u);
  for (const GoldenEntry& e : entries) {
    auto expect = [&](bool condition, const char* what) {
      if (!condition) zt::record_failure(__FILE__, __LINE__, e.name + ": " + what);
    };

    expect(e.frame.size() >= 4, "the frame has a length prefix");
    if (e.frame.size() < 4) continue;
    const std::uint32_t prefix = static_cast<std::uint32_t>(e.frame[0]) | (static_cast<std::uint32_t>(e.frame[1]) << 8) |
                                 (static_cast<std::uint32_t>(e.frame[2]) << 16) | (static_cast<std::uint32_t>(e.frame[3]) << 24);
    expect(prefix == e.envelope.size(), "the prefix is the envelope's length");
    expect(Bytes(e.frame.begin() + 4, e.frame.end()) == e.envelope, "frame = prefix + envelope");

    const Result<Envelope> env = decode_envelope(e.envelope);
    expect(env.ok(), "the envelope decodes");
    if (!env.ok()) continue;
    expect(env->payload == e.payload, "the payload is the one the file lists");
    expect(env->payload_length == e.payload.size(), "payload_length matches");
    expect(env->payload_crc32 == e.crc, "payload_crc32 is the one the file lists");
    expect(wire::crc32(e.payload) == e.crc, "this CRC-32 gives the file's checksum");
    expect(encode_envelope(*env) == e.envelope, "re-encoding the envelope gives the original bytes");

    bool payload_round_trips = false;
    if (e.message == "Hello") {
      const Result<Hello> m = decode_hello(e.payload);
      payload_round_trips = m.ok() && encode_hello(*m) == e.payload;
    } else if (e.message == "HelloOk") {
      const Result<HelloOk> m = decode_hello_ok(e.payload);
      payload_round_trips = m.ok() && encode_hello_ok(*m) == e.payload;
    } else if (e.message == "Command") {
      const Result<Command> m = decode_command(e.payload);
      payload_round_trips = m.ok() && encode_command(*m) == e.payload;
    } else if (e.message == "Event") {
      const Result<Event> m = decode_event(e.payload);
      payload_round_trips = m.ok() && encode_event(*m) == e.payload;
    } else if (e.message == "Reject") {
      const Result<Reject> m = decode_reject(e.payload);
      payload_round_trips = m.ok() && encode_reject(*m) == e.payload;
    } else {
      expect(false, "the payload message is one this test knows");
    }
    expect(payload_round_trips, "the payload decodes and re-encodes to the original bytes");
  }
}

ZT_TEST(ipc_golden, the_decoded_fields_are_the_ones_the_gateway_meant) {
  const std::vector<GoldenEntry> entries = load_golden();

  const Result<Hello> hello = decode_hello(golden(entries, "hello_gateway").payload);
  ZT_REQUIRE_OK(hello);
  ZT_CHECK_EQ(hello->implementation, std::string("zethus-gateway"));
  ZT_CHECK_EQ(hello->major, 1u);
  ZT_CHECK_EQ(hello->minor, kProtocolMinor);  // the generator writes the version it ran at: a protocol change regenerates the file
  ZT_CHECK(find_capability(hello->capabilities, "protocol").value_or("") == "1.0");

  const Result<HelloOk> hello_ok = decode_hello_ok(golden(entries, "hello_ok_core").payload);
  ZT_REQUIRE_OK(hello_ok);
  ZT_CHECK_EQ(hello_ok->major, 1u);
  ZT_CHECK_EQ(hello_ok->minor, kProtocolMinor);
  ZT_CHECK_EQ(hello_ok->capability_epoch, 1u);
  ZT_CHECK(find_capability(hello_ok->capabilities, "implementation").value_or("") == "zethus-core");
  ZT_CHECK(find_capability(hello_ok->capabilities, "model.ltx25_distilled").value_or("") == "e2e_verified");

  const Result<Command> ping = decode_command(golden(entries, "command_ping").payload);
  ZT_REQUIRE_OK(ping);
  ZT_REQUIRE(std::holds_alternative<PingCmd>(ping->body));
  ZT_CHECK_EQ(std::get<PingCmd>(ping->body).nonce, std::uint64_t{7});

  const Result<Event> pong = decode_event(golden(entries, "event_pong").payload);
  ZT_REQUIRE_OK(pong);
  ZT_CHECK_EQ(pong->name, std::string("pong"));
  ZT_CHECK_EQ(pong->mode, std::string("native"));
  ZT_REQUIRE(std::holds_alternative<GenericEvent>(pong->body));
  ZT_CHECK_EQ(std::get<GenericEvent>(pong->body).json, std::string(R"({"nonce":7})"));

  const Result<Event> progress = decode_event(golden(entries, "event_step_progress").payload);
  ZT_REQUIRE_OK(progress);
  ZT_CHECK_EQ(progress->job_id, std::string("zethus_job_example"));
  ZT_CHECK_EQ(progress->ts_unix_ns, 1735689600000000000ull);
  const auto* sp = std::get_if<StepProgress>(&progress->body);
  ZT_REQUIRE(sp != nullptr);
  ZT_CHECK_EQ(sp->step, 1u);
  ZT_CHECK_EQ(sp->total_steps, 8u);
  ZT_CHECK(sp->step_time_s.has_value() && *sp->step_time_s == 0.25);
  ZT_CHECK(sp->eta_seconds.has_value() && *sp->eta_seconds == 1.75);
  ZT_CHECK(sp->tflops_sustained.has_value() && *sp->tflops_sustained == 91.9);
  ZT_CHECK(sp->vram_dedicated_mb.has_value() && *sp->vram_dedicated_mb == 4096.0);
  ZT_CHECK(sp->vram_shared_mb.has_value());  // the 0.0 that proves zero spill is on the wire
  ZT_CHECK(sp->vram_shared_mb.value_or(1.0) == 0.0);

  const Result<Reject> reject = decode_reject(golden(entries, "reject_sequence_replayed").payload);
  ZT_REQUIRE_OK(reject);
  ZT_CHECK_EQ(reject->code, static_cast<std::uint32_t>(RejectCode::SequenceReplayed));
  ZT_CHECK_EQ(reject->detail, std::string("sequence 1 replays 1"));
  ZT_CHECK_EQ(reject->offending_sequence, std::uint64_t{1});

  // The 1.1 hybrid generate: the worked frame Z-110 staged for the core (the acceptance case of the
  // pre-stage). Everything the gateway put in must be here, under the field numbers the proto assigns.
  const Result<Command> hybrid = decode_command(golden(entries, "command_generate_hybrid").payload);
  ZT_REQUIRE_OK(hybrid);
  const auto* spec = std::get_if<GenerateSpec>(&hybrid->body);
  ZT_REQUIRE(spec != nullptr);
  ZT_CHECK_EQ(spec->model_id, std::string("ltx25_distilled"));
  ZT_CHECK_EQ(spec->prompt, std::string("a lighthouse in fog"));
  ZT_CHECK_EQ(spec->steps, 8u);
  ZT_CHECK_EQ(spec->width, 640u);
  ZT_CHECK_EQ(spec->height, 384u);
  ZT_CHECK_EQ(spec->seed, std::int64_t{1234});
  ZT_REQUIRE(spec->text_hidden_states.has_value());
  ZT_CHECK_EQ(spec->text_hidden_states->path, std::string("S:/Zethus/Temp/ipc_staging/job/text_hidden_states.safetensors"));
  ZT_CHECK(!spec->text_hidden_states->inline_bytes.has_value() && !spec->text_hidden_states->region.has_value());
  ZT_REQUIRE(spec->negative_text_hidden_states.has_value());
  ZT_CHECK_EQ(spec->negative_text_hidden_states->path,
              std::string("S:/Zethus/Temp/ipc_staging/job/negative_text_hidden_states.safetensors"));
  ZT_CHECK_EQ(spec->camera_motion, std::string("zoomin"));
  ZT_REQUIRE_EQ(spec->loras.size(), 1u);
  ZT_CHECK_EQ(spec->loras[0].name, std::string("style.safetensors"));
  ZT_CHECK(spec->loras[0].strength == 0.8);
  // and nothing the frame did not carry was invented on the way in
  ZT_CHECK(spec->negative_prompt.empty() && spec->cfg == 0.0 && spec->frames == 0u && !spec->teacache && !spec->rgba);
  ZT_CHECK(!spec->image_start.has_value() && spec->guide_frames.empty() && !spec->mask.has_value());

  // The 1.3 adapter descriptor: the gateway's codec wrote one entry with path, rank and alpha and one 1.2-shaped entry beside it.
  const Result<Command> adapters = decode_command(golden(entries, "command_generate_adapters").payload);
  ZT_REQUIRE_OK(adapters);
  const auto* adapter_spec = std::get_if<GenerateSpec>(&adapters->body);
  ZT_REQUIRE(adapter_spec != nullptr);
  ZT_CHECK_EQ(adapter_spec->model_id, std::string("conformance"));
  ZT_CHECK_EQ(adapter_spec->steps, 2u);
  ZT_CHECK_EQ(adapter_spec->seed, std::int64_t{7});
  ZT_REQUIRE_EQ(adapter_spec->loras.size(), 2u);
  ZT_CHECK_EQ(adapter_spec->loras[0].name, std::string("style.safetensors"));
  ZT_CHECK(adapter_spec->loras[0].strength == 0.8);
  ZT_CHECK_EQ(adapter_spec->loras[0].path, std::string("S:/Zethus/ckpts/loras/ltx2/style.safetensors"));
  ZT_CHECK_EQ(adapter_spec->loras[0].rank, 32u);
  ZT_CHECK(adapter_spec->loras[0].alpha == 16.0);
  ZT_CHECK_EQ(adapter_spec->loras[1].name, std::string("plain.safetensors"));
  ZT_CHECK(adapter_spec->loras[1].strength == -0.25);
  ZT_CHECK(adapter_spec->loras[1].path.empty() && adapter_spec->loras[1].rank == 0u && adapter_spec->loras[1].alpha == 0.0);

  // The 1.4 core text stage: the prompt's token ids travel inline as int32 little endian and nothing is staged.
  const Result<Command> core_text = decode_command(golden(entries, "command_generate_core_text").payload);
  ZT_REQUIRE_OK(core_text);
  const auto* text_spec = std::get_if<GenerateSpec>(&core_text->body);
  ZT_REQUIRE(text_spec != nullptr);
  ZT_CHECK_EQ(text_spec->model_id, std::string("ltx25_distilled"));
  ZT_CHECK_EQ(text_spec->steps, 8u);
  ZT_REQUIRE(text_spec->text_token_ids.has_value());
  ZT_CHECK(text_spec->text_token_ids->path.empty() && !text_spec->text_token_ids->region.has_value());
  ZT_REQUIRE(text_spec->text_token_ids->inline_bytes.has_value());
  const std::int32_t token_ids[4] = {2, 1000, 258884, 7};
  Bytes expected_ids(sizeof(token_ids));
  std::memcpy(expected_ids.data(), token_ids, sizeof(token_ids));
  ZT_CHECK(*text_spec->text_token_ids->inline_bytes == expected_ids);
  ZT_CHECK(!text_spec->text_hidden_states.has_value() && !text_spec->negative_text_hidden_states.has_value());
  ZT_CHECK(!text_spec->decode_outputs);  // a 1.4 frame: absent reads false
  ZT_CHECK(!text_spec->first_frame_pixels.has_value() && !text_spec->end_frame_pixels.has_value());  // a 1.4 frame decodes with the 1.7 fields unset

  // The 1.5 clip decode: the request is one varint beside the staged noise tape and the ids, and the core reads it back.
  const Result<Command> core_decode = decode_command(golden(entries, "command_generate_core_decode").payload);
  ZT_REQUIRE_OK(core_decode);
  const auto* decode_spec = std::get_if<GenerateSpec>(&core_decode->body);
  ZT_REQUIRE(decode_spec != nullptr);
  ZT_CHECK_EQ(decode_spec->model_id, std::string("h3_eros"));
  ZT_CHECK_EQ(decode_spec->steps, 20u);
  ZT_CHECK_EQ(decode_spec->frames, 22u);
  ZT_CHECK(decode_spec->decode_outputs);
  ZT_CHECK(decode_spec->text_token_ids.has_value() && decode_spec->initial_video_noise.has_value() && decode_spec->initial_audio_noise.has_value());
}

// What the gateway's own frame of the 1.6 picture stage reads as: the two pixel files by path, the records beside them, the ids inline and nothing staged.
ZT_TEST(ipc_golden, the_core_pictures_frame_reads_back_as_the_pictures_job_it_is) {
  const std::vector<GoldenEntry> entries = load_golden();
  const Result<Command> command = decode_command(golden(entries, "command_generate_core_pictures").payload);
  ZT_REQUIRE_OK(command);
  const auto* spec = std::get_if<GenerateSpec>(&command->body);
  ZT_REQUIRE(spec != nullptr);
  ZT_CHECK_EQ(spec->model_id, std::string("h3_eros"));
  ZT_CHECK_EQ(spec->frames, 22u);
  ZT_CHECK(spec->decode_outputs);
  ZT_REQUIRE(spec->first_picture_rgb.has_value() && spec->last_picture_rgb.has_value());
  ZT_CHECK_EQ(spec->first_picture_rgb->path, std::string("S:/Temp/ipc_staging/zethus_job_core_pictures_example/first_picture.rgb"));
  ZT_CHECK_EQ(spec->last_picture_rgb->path, std::string("S:/Temp/ipc_staging/zethus_job_core_pictures_example/last_picture.rgb"));
  ZT_CHECK(spec->image_start.has_value() && spec->image_end.has_value());
  ZT_REQUIRE(spec->text_token_ids.has_value() && spec->text_token_ids->inline_bytes.has_value());
  ZT_CHECK_EQ(spec->text_token_ids->inline_bytes->size(), 32u);
  ZT_CHECK(!spec->initial_video_noise.has_value() && !spec->initial_audio_noise.has_value() && !spec->first_frame_latent.has_value() &&
           !spec->end_frame_latent.has_value() && !spec->text_hidden_states.has_value());
}

// What the gateway's own frame of the 1.7 LTX picture stage reads as: both pictures as prepared-pixel files by path, the records beside them and the job's strength.
ZT_TEST(ipc_golden, the_core_ltx_pictures_frame_reads_back_as_the_pictures_job_it_is) {
  const std::vector<GoldenEntry> entries = load_golden();
  // The 1.7 LTX core picture stage: both pictures as the paths of prepared-pixel files, beside the pictures' own refs and the job's strength.
  const Result<Command> core_pictures = decode_command(golden(entries, "command_generate_core_ltx_pictures").payload);
  ZT_REQUIRE_OK(core_pictures);
  const auto* picture_spec = std::get_if<GenerateSpec>(&core_pictures->body);
  ZT_REQUIRE(picture_spec != nullptr);
  ZT_CHECK_EQ(picture_spec->model_id, std::string("ltx25_distilled"));
  ZT_CHECK_EQ(picture_spec->denoising_strength, 0.75);
  ZT_REQUIRE(picture_spec->image_start.has_value() && picture_spec->image_end.has_value());
  ZT_CHECK_EQ(picture_spec->image_start->path, std::string("/outputs/lighthouse_start.png"));
  ZT_CHECK_EQ(picture_spec->image_end->path, std::string("/outputs/lighthouse_end.png"));
  ZT_REQUIRE(picture_spec->first_frame_pixels.has_value() && picture_spec->end_frame_pixels.has_value());
  ZT_CHECK_EQ(picture_spec->first_frame_pixels->path, std::string("S:/Zethus/Temp/ipc_staging/job/first_frame_pixels.safetensors"));
  ZT_CHECK_EQ(picture_spec->end_frame_pixels->path, std::string("S:/Zethus/Temp/ipc_staging/job/end_frame_pixels.safetensors"));
  ZT_CHECK(!picture_spec->first_frame_latent.has_value() && !picture_spec->end_frame_latent.has_value() && !picture_spec->text_token_ids.has_value());
}

ZT_TEST(ipc_golden, messages_built_from_fields_encode_to_the_gateways_bytes) {
  const std::vector<GoldenEntry> entries = load_golden();

  Hello hello;
  hello.implementation = "zethus-gateway";
  hello.major = 1;
  hello.minor = kProtocolMinor;
  hello.capabilities = {{"protocol", "1.0"}};
  ZT_CHECK(encode_hello(hello) == golden(entries, "hello_gateway").payload);

  HelloOk ok;
  ok.major = 1;
  ok.minor = kProtocolMinor;
  ok.capability_epoch = 1;
  ok.capabilities = {{"implementation", "zethus-core"}, {"protocol", "1.0"}, {"model.ltx25_distilled", "e2e_verified"}};
  ZT_CHECK(encode_hello_ok(ok) == golden(entries, "hello_ok_core").payload);

  Command ping;
  ping.body = PingCmd{7};
  ZT_CHECK(encode_command(ping) == golden(entries, "command_ping").payload);

  Event pong;
  pong.name = "pong";
  pong.mode = "native";
  pong.body = GenericEvent{R"({"nonce":7})"};
  ZT_CHECK(encode_event(pong) == golden(entries, "event_pong").payload);

  Event step;
  step.name = "step_progress";
  step.job_id = "zethus_job_example";
  step.ts_unix_ns = 1735689600000000000ull;
  step.mode = "native";
  StepProgress progress;
  progress.step = 1;
  progress.total_steps = 8;
  progress.step_time_s = 0.25;
  progress.eta_seconds = 1.75;
  progress.tflops_sustained = 91.9;
  progress.vram_dedicated_mb = 4096.0;
  progress.vram_shared_mb = 0.0;
  step.body = progress;
  ZT_CHECK(encode_event(step) == golden(entries, "event_step_progress").payload);

  Reject reject;
  reject.code = 3;
  reject.detail = "sequence 1 replays 1";
  reject.offending_sequence = 1;
  ZT_CHECK(encode_reject(reject) == golden(entries, "reject_sequence_replayed").payload);

  // The hybrid generate built from its fields is the gateway's frame byte for byte.
  GenerateSpec hybrid_spec;
  hybrid_spec.model_id = "ltx25_distilled";
  hybrid_spec.prompt = "a lighthouse in fog";
  hybrid_spec.steps = 8;
  hybrid_spec.width = 640;
  hybrid_spec.height = 384;
  hybrid_spec.seed = 1234;
  PayloadRef staged;
  staged.path = "S:/Zethus/Temp/ipc_staging/job/text_hidden_states.safetensors";
  hybrid_spec.text_hidden_states = staged;
  staged.path = "S:/Zethus/Temp/ipc_staging/job/negative_text_hidden_states.safetensors";
  hybrid_spec.negative_text_hidden_states = staged;
  hybrid_spec.camera_motion = "zoomin";
  hybrid_spec.loras = {{"style.safetensors", 0.8}};
  Command hybrid;
  hybrid.body = hybrid_spec;
  ZT_CHECK(encode_command(hybrid) == golden(entries, "command_generate_hybrid").payload);

  // The 1.3 adapter generate: a descriptor with every field beside a 1.2-shaped one, byte for byte the gateway's frame.
  GenerateSpec adapter_spec;
  adapter_spec.model_id = "conformance";
  adapter_spec.prompt = "a lighthouse in fog";
  adapter_spec.steps = 2;
  adapter_spec.width = 64;
  adapter_spec.height = 64;
  adapter_spec.seed = 7;
  LoraSpec styled;
  styled.name = "style.safetensors";
  styled.strength = 0.8;
  styled.path = "S:/Zethus/ckpts/loras/ltx2/style.safetensors";
  styled.rank = 32;
  styled.alpha = 16.0;
  LoraSpec plain;
  plain.name = "plain.safetensors";
  plain.strength = -0.25;
  adapter_spec.loras = {styled, plain};
  Command adapters;
  adapters.body = adapter_spec;
  ZT_CHECK(encode_command(adapters) == golden(entries, "command_generate_adapters").payload);

  // The 1.4 core text stage generate: the token ids inline, byte for byte the gateway's frame.
  GenerateSpec text_spec;
  text_spec.model_id = "ltx25_distilled";
  text_spec.prompt = "a lighthouse in fog";
  text_spec.steps = 8;
  text_spec.width = 640;
  text_spec.height = 384;
  text_spec.seed = 1234;
  const std::int32_t token_ids[4] = {2, 1000, 258884, 7};
  PayloadRef ids;
  ids.inline_bytes = Bytes(sizeof(token_ids));
  std::memcpy(ids.inline_bytes->data(), token_ids, sizeof(token_ids));
  text_spec.text_token_ids = ids;
  Command core_text;
  core_text.body = text_spec;
  ZT_CHECK(encode_command(core_text) == golden(entries, "command_generate_core_text").payload);

  GenerateSpec decode_spec;
  decode_spec.model_id = "h3_eros";
  decode_spec.prompt = "a calm beach at sunrise";
  decode_spec.steps = 20;
  decode_spec.width = 832;
  decode_spec.height = 480;
  decode_spec.seed = 1234;
  decode_spec.frames = 22;
  const char* const noise_dir = "S:/Temp/ipc_staging/zethus_job_core_decode_example/";
  decode_spec.initial_video_noise = PayloadRef{std::nullopt, std::nullopt, std::string(noise_dir) + "video_noise.safetensors"};
  decode_spec.initial_audio_noise = PayloadRef{std::nullopt, std::nullopt, std::string(noise_dir) + "audio_noise.safetensors"};
  const std::int32_t decode_ids[4] = {32, 19300, 11321, 518};
  PayloadRef decode_ids_ref;
  decode_ids_ref.inline_bytes = Bytes(sizeof(decode_ids));
  std::memcpy(decode_ids_ref.inline_bytes->data(), decode_ids, sizeof(decode_ids));
  decode_spec.text_token_ids = decode_ids_ref;
  decode_spec.decode_outputs = true;
  Command core_decode;
  core_decode.body = decode_spec;
  ZT_CHECK(encode_command(core_decode) == golden(entries, "command_generate_core_decode").payload);

  // 1.6: the pictures as pixel files beside the records, the ids inline and nothing staged.
  GenerateSpec pictures_spec;
  pictures_spec.model_id = "h3_eros";
  pictures_spec.prompt = "a calm beach at sunrise";
  pictures_spec.steps = 20;
  pictures_spec.width = 832;
  pictures_spec.height = 480;
  pictures_spec.seed = 1234;
  pictures_spec.frames = 22;
  const char* const picture_dir = "S:/Temp/ipc_staging/zethus_job_core_pictures_example/";
  const PayloadRef first_picture{std::nullopt, std::nullopt, std::string(picture_dir) + "first_picture.rgb"};
  const PayloadRef last_picture{std::nullopt, std::nullopt, std::string(picture_dir) + "last_picture.rgb"};
  pictures_spec.image_start = first_picture;
  pictures_spec.image_end = last_picture;
  const std::int32_t picture_ids[8] = {27, 28, 151652, 151655, 151653, 32, 19300, 11321};
  PayloadRef picture_ids_ref;
  picture_ids_ref.inline_bytes = Bytes(sizeof(picture_ids));
  std::memcpy(picture_ids_ref.inline_bytes->data(), picture_ids, sizeof(picture_ids));
  pictures_spec.text_token_ids = picture_ids_ref;
  pictures_spec.decode_outputs = true;
  pictures_spec.first_picture_rgb = first_picture;
  pictures_spec.last_picture_rgb = last_picture;
  Command core_pictures;
  core_pictures.body = pictures_spec;
  ZT_CHECK(encode_command(core_pictures) == golden(entries, "command_generate_core_pictures").payload);

  // The 1.7 LTX core picture stage generate: both pictures' refs and the paths of their pixel files, byte for byte the gateway's frame.
  GenerateSpec picture_spec;
  picture_spec.model_id = "ltx25_distilled";
  picture_spec.prompt = "a lighthouse in fog";
  picture_spec.steps = 8;
  picture_spec.width = 640;
  picture_spec.height = 384;
  picture_spec.seed = 1234;
  picture_spec.denoising_strength = 0.75;
  PayloadRef start_still;
  start_still.path = "/outputs/lighthouse_start.png";
  PayloadRef end_still;
  end_still.path = "/outputs/lighthouse_end.png";
  PayloadRef first_pixels;
  first_pixels.path = "S:/Zethus/Temp/ipc_staging/job/first_frame_pixels.safetensors";
  PayloadRef end_pixels;
  end_pixels.path = "S:/Zethus/Temp/ipc_staging/job/end_frame_pixels.safetensors";
  picture_spec.image_start = start_still;
  picture_spec.image_end = end_still;
  picture_spec.first_frame_pixels = first_pixels;
  picture_spec.end_frame_pixels = end_pixels;
  Command core_ltx_pictures;
  core_ltx_pictures.body = picture_spec;
  ZT_CHECK(encode_command(core_ltx_pictures) == golden(entries, "command_generate_core_ltx_pictures").payload);
}

// ============================================================================================ hostility

ZT_TEST(ipc_wire, every_decoder_survives_truncation_and_mutation_of_real_messages) {
  const std::vector<GoldenEntry> entries = load_golden();
  Xorshift rng{0x9E3779B97F4A7C15ull};
  std::size_t rounds = 0;
  bool all_survived = true;

  for (const GoldenEntry& e : entries) {
    for (const Bytes* base : {&e.envelope, &e.payload}) {
      // Every prefix of the message.
      for (std::size_t len = 0; len <= base->size(); ++len) {
        const Bytes cut(base->begin(), base->begin() + static_cast<std::ptrdiff_t>(len));
        all_survived = all_survived && every_decoder_survives(cut);
        ++rounds;
      }
      // Random mutations: a flipped bit, a replaced byte, an inserted byte, a dropped byte.
      for (int i = 0; i < 1500; ++i) {
        Bytes m = *base;
        const std::uint64_t r = rng.next();
        const std::size_t at = static_cast<std::size_t>((r >> 8) % m.size());
        switch (r % 4) {
          case 0: m[at] = static_cast<std::uint8_t>(m[at] ^ (1u << ((r >> 40) % 8))); break;
          case 1: m[at] = static_cast<std::uint8_t>(r >> 32); break;
          case 2: m.insert(m.begin() + static_cast<std::ptrdiff_t>(at), static_cast<std::uint8_t>(r >> 24)); break;
          default: m.erase(m.begin() + static_cast<std::ptrdiff_t>(at)); break;
        }
        all_survived = all_survived && every_decoder_survives(m);
        ++rounds;
      }
    }
  }
  ZT_CHECK(all_survived);
  ZT_CHECK(rounds > 10000);
}

ZT_TEST(ipc_wire, every_decoder_survives_pure_noise) {
  Xorshift rng{0xD1B54A32D192ED03ull};
  bool all_survived = true;
  for (int i = 0; i < 4000; ++i) {
    Bytes noise(static_cast<std::size_t>(rng.next() % 96));
    for (std::uint8_t& b : noise) b = static_cast<std::uint8_t>(rng.next() >> 24);
    all_survived = all_survived && every_decoder_survives(noise);
  }
  ZT_CHECK(all_survived);
}
