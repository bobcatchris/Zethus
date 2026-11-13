// The MiniMax H3 packed sequence (Z-126), the native port of the engine's components/packing.py, judged against the engine's own output.
//
// native/tests/data/h3_layout_golden.json is what native/tools/h3_layout_golden.py recorded from the engine over ten FL2VA jobs: a SHA-256
// of the float64 position ids and of the tags (so a position that differs in its last bit fails), the row timesteps and AdaLN segments
// for six noise levels, a sample of the float32 RoPE table, and the engine's patchify and pack_audio of an arange latent. Nothing here
// needs a checkpoint, a backend or torch.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

#include "zethus/core/h3_layout.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/sha256.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3;

json::Value load_golden() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_layout_golden.json";
  std::ifstream in(path, std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Result<json::Value> parsed = json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const json::Value* schema = parsed.value().find("schema");
  ZT_REQUIRE(schema != nullptr && schema->is_string());
  ZT_REQUIRE_EQ(schema->as_string(), std::string("zethus.native.h3_layout_golden/1"));
  return std::move(parsed).value();
}

const json::Value& need(const json::Value& object, const char* key) {
  const json::Value* v = object.find(key);
  if (v == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the golden has no '") + key + "'");
  return *v;
}

double number(const json::Value& v) {
  ZT_REQUIRE(v.is_number());
  return v.as_number().f64;
}

std::uint32_t u32(const json::Value& v) {
  ZT_REQUIRE(v.is_number() && v.as_number().fits_u64);
  return static_cast<std::uint32_t>(v.as_number().u64);
}

LayoutSpec spec_of(const json::Value& params) {
  LayoutSpec spec;
  const json::Value& grid = need(params, "grid_frames_height_width");
  ZT_REQUIRE(grid.is_array() && grid.as_array().size() == 3);
  spec.latent_frames = u32(grid.as_array()[0]);
  spec.latent_height = u32(grid.as_array()[1]);
  spec.latent_width = u32(grid.as_array()[2]);
  for (const json::Value& run : need(params, "text_tag_runs").as_array()) {
    const std::uint32_t tag = u32(run.as_array()[0]), count = u32(run.as_array()[1]);
    spec.text_tags.insert(spec.text_tags.end(), count, static_cast<std::uint8_t>(tag));
  }
  spec.audio_latents = u32(need(params, "audio_latents"));
  spec.video_time_scale = 24.0 / number(need(params, "fps"));
  spec.audio_time_offset = number(need(params, "audio_time_offset"));
  for (const json::Value& entry : need(params, "keyframes").as_array()) {
    Keyframe k;
    const std::string& anchor = need(entry, "anchor").as_string();
    k.anchor = anchor == "first" ? Anchor::First : anchor == "last" ? Anchor::Last : Anchor::Frame;
    ZT_REQUIRE(anchor == "first" || anchor == "last" || anchor == "frame");
    k.latent_frames = u32(need(entry, "latent_frames"));
    const json::Value& index = need(entry, "frame_index");
    if (index.is_number()) k.frame_index = static_cast<std::int32_t>(index.as_number().u64);
    const json::Value& timestep = need(entry, "timestep");
    if (timestep.is_number()) k.timestep = number(timestep);
    spec.keyframes.push_back(k);
  }
  return spec;
}

std::string digest_of(const void* data, std::size_t bytes) {
  Sha256 hash;
  hash.update(data, bytes);
  return digest_hex(hash.finish());
}

std::vector<float> inv_freq_of(const json::Value& golden) {
  std::vector<float> out;
  for (const json::Value& v : need(golden, "inv_freq").as_array()) out.push_back(static_cast<float>(number(v)));
  return out;
}

// What a case's job is, for a failure message.
std::string describe(const json::Value& entry) { return need(entry, "name").as_string(); }

// A job-level invariant that holds whatever the engine says: the parts tile the sequence and the tags follow the parts.
void check_structure(const PackedLayout& l, const LayoutSpec& spec, const std::string& what) {
  ZT_CHECK_EQ(l.text_rows + l.condition_video_rows + l.audio_rows + l.video_rows, l.tokens);
  ZT_CHECK_EQ(l.position_ids.size(), static_cast<std::size_t>(l.tokens) * 3);
  ZT_CHECK_EQ(l.token_tags.size(), static_cast<std::size_t>(l.tokens));
  for (std::uint32_t i = 0; i < l.tokens; ++i) {
    std::uint8_t want = kModalityVideo;
    if (i < l.text_rows) {
      want = spec.text_tags[i];
    } else if (i >= l.audio_start && i < l.video_start) {
      want = kModalityAudio;
    }
    if (l.token_tags[i] != want) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: row %u has tag %u, the part it sits in has %u", what.c_str(), i,
                                                  static_cast<unsigned>(l.token_tags[i]), static_cast<unsigned>(want)));
      break;
    }
  }
}

}  // namespace

ZT_TEST(h3_layout, positions_and_tags_are_the_engines_to_the_last_bit) {
  const json::Value golden = load_golden();
  for (const json::Value& entry : need(golden, "cases").as_array()) {
    const std::string what = describe(entry);
    const LayoutSpec spec = spec_of(need(entry, "params"));
    Result<PackedLayout> built = build_packed_layout(spec);
    ZT_REQUIRE_OK(built);
    const PackedLayout& l = built.value();
    const json::Value& want = need(entry, "layout");
    ZT_CHECK_EQ(l.tokens, u32(need(want, "tokens")));
    ZT_CHECK_EQ(l.text_rows, u32(need(want, "text_rows")));
    ZT_CHECK_EQ(l.condition_video_rows, u32(need(want, "condition_video_rows")));
    ZT_CHECK_EQ(l.audio_rows, u32(need(want, "audio_rows")));
    ZT_CHECK_EQ(l.video_rows, u32(need(want, "target_video_rows")));
    ZT_CHECK_EQ(l.rows_per_frame, u32(need(want, "rows_per_frame")));
    check_structure(l, spec, what);

    const std::string positions = digest_of(l.position_ids.data(), l.position_ids.size() * sizeof(double));
    std::vector<std::int64_t> tags(l.token_tags.begin(), l.token_tags.end());
    const std::string tag_digest = digest_of(tags.data(), tags.size() * sizeof(std::int64_t));
    const bool positions_ok = positions == need(want, "position_ids_sha256").as_string();
    ZT_CHECK_EQ(tag_digest, need(want, "token_tags_sha256").as_string());
    if (!positions_ok) {
      // Where the first rows differ is the quickest way to see which formula is off.
      const std::vector<json::Value>& head = need(want, "position_ids_head").as_array();
      std::string report;
      for (std::size_t row = 0; row < head.size() && row < l.tokens; ++row) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const double ours = l.position_ids[row * 3 + axis];
          const double theirs = number(head[row].as_array()[axis]);
          if (ours != theirs) report += strf(" [%zu,%zu] ours %.17g engine %.17g;", row, axis, ours, theirs);
        }
      }
      const std::vector<json::Value>& tail = need(want, "position_ids_tail").as_array();
      for (std::size_t k = 0; k < tail.size(); ++k) {
        const std::size_t row = l.tokens - tail.size() + k;
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const double ours = l.position_ids[row * 3 + axis];
          const double theirs = number(tail[k].as_array()[axis]);
          if (ours != theirs) report += strf(" [%zu,%zu] ours %.17g engine %.17g;", row, axis, ours, theirs);
        }
      }
      zt::record_failure(__FILE__, __LINE__, strf("%s: the position ids differ from the engine's (digest %s vs %s);%s", what.c_str(), positions.c_str(),
                                                  need(want, "position_ids_sha256").as_string().c_str(),
                                                  report.empty() ? " the first and last rows agree, the difference is inside" : report.c_str()));
    }
  }
}

// The spans the Veda sparse attention tiles: what VedaPolicy.begin_forward derives from the engine's layout, one per keyframe on the target's
// token grid and then the target. Checked against the engine's own derivation for every job, and for the properties a tiler relies on.
ZT_TEST(h3_layout, the_veda_spans_are_the_ones_the_engine_tiles) {
  const json::Value golden = load_golden();
  const auto check_span = [](const VideoSpan& got, const json::Value& row, const std::string& what, const char* part) {
    const std::vector<json::Value>& want = row.as_array();
    ZT_REQUIRE_EQ(want.size(), static_cast<std::size_t>(4));
    if (got.first != u32(want[0]) || got.frames != u32(want[1]) || got.height != u32(want[2]) || got.width != u32(want[3])) {
      zt::record_failure(__FILE__, __LINE__, strf("%s: the %s span is (first %u, %u x %u x %u), the engine's is (first %u, %u x %u x %u)", what.c_str(), part,
                                                  got.first, got.frames, got.height, got.width, u32(want[0]), u32(want[1]), u32(want[2]),
                                                  u32(want[3])));
    }
  };
  for (const json::Value& entry : need(golden, "cases").as_array()) {
    const std::string what = describe(entry);
    const LayoutSpec spec = spec_of(need(entry, "params"));
    Result<PackedLayout> built = build_packed_layout(spec);
    ZT_REQUIRE_OK(built);
    const PackedLayout& l = built.value();
    const VedaLayout veda = build_veda_layout(spec, l);
    const json::Value& want = need(entry, "veda");
    ZT_CHECK_EQ(veda.sequence_length, u32(need(want, "sequence_length")));
    ZT_CHECK_EQ(veda.sequence_length, l.tokens);
    const std::vector<json::Value>& references = need(want, "references").as_array();
    ZT_REQUIRE_EQ(veda.references.size(), references.size());
    for (std::size_t i = 0; i < references.size(); ++i) check_span(veda.references[i], references[i], what, strf("reference %zu", i).c_str());
    check_span(veda.target, need(want, "target"), what, "target");

    // what a tiler needs whatever the engine says: the spans are in packed order, inside the sequence, and the references cover exactly the
    // keyframe rows while the target covers exactly the video rows
    std::uint32_t reference_rows = 0, end = 0;
    for (const VideoSpan& s : veda.references) {
      ZT_CHECK(s.first >= end);
      end = s.first + s.rows();
      reference_rows += s.rows();
    }
    ZT_CHECK_EQ(reference_rows, l.condition_video_rows);
    ZT_CHECK(veda.target.first >= end);
    ZT_CHECK_EQ(veda.target.first + veda.target.rows(), l.tokens);
    ZT_CHECK_EQ(veda.target.rows(), l.video_rows);
  }
}

ZT_TEST(h3_layout, row_timesteps_and_segments_are_the_engines_at_every_noise_level) {
  const json::Value golden = load_golden();
  const double floor = number(need(golden, "keyframe_timestep_floor"));
  ZT_CHECK_EQ(floor, kKeyframeTimestep);
  for (const json::Value& entry : need(golden, "cases").as_array()) {
    const std::string what = describe(entry);
    const LayoutSpec spec = spec_of(need(entry, "params"));
    Result<PackedLayout> built = build_packed_layout(spec);
    ZT_REQUIRE_OK(built);
    for (const json::Value& step : need(entry, "timesteps").as_array()) {
      const float sigma_video = static_cast<float>(number(need(step, "sigma_video")));
      const float sigma_audio = static_cast<float>(number(need(step, "sigma_audio")));
      const float video = 1.0F - sigma_video;
      const float audio = 1.0F - sigma_audio;
      Result<RowTimesteps> rows = build_row_timesteps(spec, built.value(), video, audio, condition_video_timestep(video));
      ZT_REQUIRE_OK(rows);
      const std::string at = strf("%s at sigma (%g, %g)", what.c_str(), static_cast<double>(sigma_video), static_cast<double>(sigma_audio));

      const std::vector<json::Value>& values = need(step, "values").as_array();
      ZT_REQUIRE_EQ(rows.value().values.size(), values.size());
      for (std::size_t i = 0; i < values.size(); ++i) {
        // the engine's float32 value as a double, exactly
        if (static_cast<double>(rows.value().values[i]) != number(values[i])) {
          zt::record_failure(__FILE__, __LINE__, strf("%s: timestep %zu is %.17g, the engine's %.17g", at.c_str(), i,
                                                      static_cast<double>(rows.value().values[i]), number(values[i])));
        }
      }

      const std::vector<Segment> segments = build_segments(built.value(), rows.value());
      const std::vector<json::Value>& want = need(step, "segments").as_array();
      ZT_REQUIRE_EQ(segments.size(), want.size());
      for (std::size_t i = 0; i < want.size(); ++i) {
        const std::vector<json::Value>& triple = want[i].as_array();
        const std::uint32_t first = u32(triple[0]), stop = u32(triple[1]), row = u32(triple[2]);
        if (segments[i].first != first || segments[i].first + segments[i].rows != stop || segments[i].row != row) {
          zt::record_failure(__FILE__, __LINE__, strf("%s: segment %zu is [%u, %u) row %u, the engine's [%u, %u) row %u", at.c_str(), i, segments[i].first,
                                                      segments[i].first + segments[i].rows, segments[i].row, first, stop, row));
        }
      }
      // the segments tile the sequence, and none of the block's kMaxSegments is exceeded
      std::uint32_t covered = 0;
      for (const Segment& s : segments) {
        ZT_CHECK_EQ(s.first, covered);
        covered += s.rows;
      }
      ZT_CHECK_EQ(covered, built.value().tokens);
      ZT_CHECK(segments.size() <= kMaxSegments);
    }
  }
}

ZT_TEST(h3_layout, rope_angles_match_the_engines_float32_table) {
  const json::Value golden = load_golden();
  const std::vector<float> inv_freq = inv_freq_of(golden);
  ZT_REQUIRE_EQ(inv_freq.size(), static_cast<std::size_t>(16));
  double worst = 0.0;
  std::size_t checked = 0;
  for (const json::Value& entry : need(golden, "cases").as_array()) {
    const std::string what = describe(entry);
    const LayoutSpec spec = spec_of(need(entry, "params"));
    Result<PackedLayout> built = build_packed_layout(spec);
    ZT_REQUIRE_OK(built);
    Result<RopeAngles> angles = build_rope_angles(built.value(), inv_freq);
    ZT_REQUIRE_OK(angles);
    ZT_CHECK_EQ(angles.value().pairs, u32(need(entry, "rope_pairs")));
    ZT_CHECK_EQ(angles.value().pairs, static_cast<std::uint32_t>(48));
    for (const json::Value& sample : need(entry, "rope_samples").as_array()) {
      const std::vector<json::Value>& s = sample.as_array();
      const std::size_t token = u32(s[0]), column = u32(s[1]);
      ZT_REQUIRE(token < built.value().tokens);
      const double want_cos = number(s[2]), want_sin = number(s[3]);
      const double got_cos = angles.value().cos[token * angles.value().pairs + column];
      const double got_sin = angles.value().sin[token * angles.value().pairs + column];
      worst = std::max({worst, std::fabs(got_cos - want_cos), std::fabs(got_sin - want_sin)});
      // The same float32 angle goes into both libraries' cos and sin; they agree to within an ulp or two (6e-8 at 1).
      if (std::fabs(got_cos - want_cos) > 3e-7 || std::fabs(got_sin - want_sin) > 3e-7) {
        zt::record_failure(__FILE__, __LINE__, strf("%s: rope [%zu, %zu] is (%.9g, %.9g), the engine's (%.9g, %.9g)", what.c_str(), token, column, got_cos,
                                                    got_sin, want_cos, want_sin));
      }
      ++checked;
    }
  }
  std::printf("rope: %zu samples, worst difference from the engine's table %.3e\n", checked, worst);
}

ZT_TEST(h3_layout, the_rope_of_an_empty_sequence_part_and_a_bad_frequency_table_are_refused) {
  PackedLayout layout;
  layout.tokens = 1;
  layout.position_ids = {0.0, 0.0, 0.0};
  ZT_CHECK_ERR(build_rope_angles(layout, {}), Errc::InvalidArgument);
  const std::vector<float> two = {1.0F, 0.5F};
  Result<RopeAngles> ok = build_rope_angles(layout, two);
  ZT_REQUIRE_OK(ok);
  ZT_CHECK_EQ(ok.value().pairs, static_cast<std::uint32_t>(6));  // the axes each get both frequencies
  // position 0: every angle is 0, so cos 1 and sin 0 exactly
  for (std::size_t i = 0; i < 6; ++i) {
    ZT_CHECK_EQ(ok.value().cos[i], 1.0F);
    ZT_CHECK_EQ(ok.value().sin[i], 0.0F);
  }
}

ZT_TEST(h3_layout, patches_and_audio_packing_are_the_engines) {
  const json::Value golden = load_golden();
  const json::Value& patches = need(golden, "patches");

  const json::Value& video = need(patches, "video");
  const std::uint32_t frames = u32(need(video, "frames")), height = u32(need(video, "height")), width = u32(need(video, "width"));
  std::vector<float> latent(static_cast<std::size_t>(kVideoLatentChannels) * frames * height * width);
  std::iota(latent.begin(), latent.end(), 0.0F);
  Result<std::vector<float>> rows = patchify_video(latent, frames, height, width);
  ZT_REQUIRE_OK(rows);
  const std::vector<json::Value>& shape = need(video, "rows_shape").as_array();
  ZT_CHECK_EQ(rows.value().size(), static_cast<std::size_t>(u32(shape[0])) * u32(shape[1]));
  ZT_CHECK_EQ(digest_of(rows.value().data(), rows.value().size() * sizeof(float)), need(video, "rows_sha256").as_string());
  Result<std::vector<float>> back = unpatchify_video(rows.value(), frames, height, width);
  ZT_REQUIRE_OK(back);
  ZT_CHECK(back.value() == latent);

  const json::Value& audio = need(patches, "audio");
  const std::uint32_t latents = u32(need(audio, "latents"));
  std::vector<float> samples(static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * latents);
  std::iota(samples.begin(), samples.end(), 0.0F);
  Result<std::vector<float>> packed = pack_audio(samples, latents);
  ZT_REQUIRE_OK(packed);
  ZT_CHECK_EQ(digest_of(packed.value().data(), packed.value().size() * sizeof(float)), need(audio, "rows_sha256").as_string());
  Result<std::vector<float>> unpacked = unpack_audio(packed.value(), latents);
  ZT_REQUIRE_OK(unpacked);
  ZT_CHECK(unpacked.value() == samples);
}

ZT_TEST(h3_layout, patch_and_audio_helpers_refuse_what_does_not_fit) {
  const std::vector<float> few(10, 0.0F);
  ZT_CHECK_ERR(patchify_video(few, 1, 2, 2), Errc::InvalidArgument);
  const std::vector<float> latent(static_cast<std::size_t>(kVideoLatentChannels) * 1 * 3 * 2, 0.0F);
  ZT_CHECK_ERR_MSG(patchify_video(latent, 1, 3, 2), Errc::InvalidArgument, "1x2x2 patch");
  ZT_CHECK_ERR(unpatchify_video(few, 1, 2, 2), Errc::InvalidArgument);
  ZT_CHECK_ERR(pack_audio(few, 1), Errc::InvalidArgument);
  ZT_CHECK_ERR(unpack_audio(few, 1), Errc::InvalidArgument);
}

ZT_TEST(h3_layout, a_layout_that_is_not_a_job_is_refused_by_name) {
  LayoutSpec good;
  good.text_tags = {1, 1, 0, 2};
  good.latent_frames = 2;
  good.latent_height = 4;
  good.latent_width = 6;
  good.audio_latents = 3;
  good.keyframes = {{Anchor::First, 1, 0, std::nullopt}};
  ZT_CHECK_OK(build_packed_layout(good));

  LayoutSpec bad = good;
  bad.latent_frames = 0;
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "at least one frame");
  bad = good;
  bad.latent_height = 5;
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "multiple of the");
  bad = good;
  bad.text_tags = {1, 3};
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "text token 1 has tag 3");
  bad = good;
  bad.video_time_scale = 0.0;
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "time scale");
  bad = good;
  bad.keyframes = {{Anchor::First, 3, 0, std::nullopt}};  // three frames at the start of a two-frame target
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "start of a 2-frame target");
  bad = good;
  bad.keyframes = {{Anchor::First, 0, 0, std::nullopt}};
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "holds no frames");
  bad = good;
  bad.keyframes = {{Anchor::Frame, 1, -2, std::nullopt}};
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "sits at frame -2");
  bad = good;
  bad.keyframes = {{Anchor::Last, 1, 0, 1.5}};
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "outside [0, 1]");

  // Bad image_refs
  bad = good;
  bad.image_refs = {{0, 4}};
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "empty latent grid");
  bad = good;
  bad.image_refs = {{4, 5}};
  ZT_CHECK_ERR_MSG(build_packed_layout(bad), Errc::InvalidArgument, "not a multiple of 2x2 patch");
}

ZT_TEST(h3_layout, multi_reference_image_layout_advances_time_and_builds_veda_references) {
  LayoutSpec spec;
  spec.text_tags = {1, 1, 1, 1};  // 4 text tokens
  spec.latent_frames = 2;
  spec.latent_height = 4;
  spec.latent_width = 4;  // 2x2 = 4 rows per frame
  spec.audio_latents = 2;  // 2 latents * 2 channels = 4 audio rows
  // 2 image references:
  // ref 0: 4x4 -> (4/2)*(4/2) = 4 rows
  // ref 1: 4x4 -> 4 rows
  spec.image_refs = {{4, 4}, {4, 4}};

  Result<PackedLayout> built = build_packed_layout(spec);
  ZT_REQUIRE_OK(built);
  const PackedLayout& l = built.value();

  // tokens: 4 (text) + 8 (ref images) + 4 (audio) + 8 (target video) = 24 tokens
  ZT_CHECK_EQ(l.text_rows, 4u);
  ZT_CHECK_EQ(l.condition_video_rows, 8u);
  ZT_CHECK_EQ(l.audio_rows, 4u);
  ZT_CHECK_EQ(l.video_rows, 8u);
  ZT_CHECK_EQ(l.tokens, 24u);

  // Reference 0: time = 4.0
  ZT_CHECK_EQ(l.position_ids[4 * 3 + 0], 4.0);
  ZT_CHECK_EQ(l.position_ids[7 * 3 + 0], 4.0);

  // Reference 1: time = 5.0
  ZT_CHECK_EQ(l.position_ids[8 * 3 + 0], 5.0);
  ZT_CHECK_EQ(l.position_ids[11 * 3 + 0], 5.0);

  // Target origin should be 4 + 2 = 6.0
  // Audio origin should start at 6.0
  ZT_CHECK_EQ(l.position_ids[12 * 3 + 0], 6.0);
  // Target video frame 0 should start at 6.0
  ZT_CHECK_EQ(l.position_ids[16 * 3 + 0], 6.0);

  // Veda layout check
  const VedaLayout veda = build_veda_layout(spec, l);
  ZT_CHECK_EQ(veda.references.size(), 2u);
  ZT_CHECK_EQ(veda.references[0].first, 4u);
  ZT_CHECK_EQ(veda.references[0].rows(), 4u);
  ZT_CHECK_EQ(veda.references[1].first, 8u);
  ZT_CHECK_EQ(veda.references[1].rows(), 4u);
  ZT_CHECK_EQ(veda.target.first, 16u);
  ZT_CHECK_EQ(veda.target.rows(), 8u);
}

ZT_TEST(h3_layout, the_numpy_pieces_follow_numpys_order_of_operations) {
  // linspace: 0, 1/4, 1/2, 3/4 on [0, 1), and the step is taken from stop - start, not from the caller's width
  const std::vector<double> quarter = linspace_open(0.0, 1.0, 4);
  ZT_REQUIRE_EQ(quarter.size(), static_cast<std::size_t>(4));
  ZT_CHECK_EQ(quarter[0], 0.0);
  ZT_CHECK_EQ(quarter[1], 0.25);
  ZT_CHECK_EQ(quarter[3], 0.75);
  ZT_CHECK_EQ(linspace_open(2.0, 3.0, 0).size(), static_cast<std::size_t>(0));
  ZT_CHECK_EQ(linspace_open(2.5, 9.0, 1)[0], 2.5);

  // sum: under 8 values it is the plain loop; from 8 it is eight running sums folded as a tree, so a value too small to register against
  // 1e16 one at a time still registers when it is added to its neighbours first
  const std::vector<double> big = {1e16, 1, 1, 1, 1, 1, 1, 1, 1};
  double sequential = 0.0;
  for (double v : big) sequential += v;
  const double tree = ((((1e16 + 1.0) + (1.0 + 1.0)) + ((1.0 + 1.0) + (1.0 + 1.0)))) + 1.0;
  ZT_CHECK_EQ(numpy_sum(big), tree);
  ZT_CHECK(numpy_sum(big) != sequential);
  const std::vector<double> short_run = {1e16, 1, 1, 1, 1, 1, 1};  // seven values: the plain loop, each 1 lost
  ZT_CHECK_EQ(numpy_sum(short_run), 1e16);
  ZT_CHECK_EQ(numpy_sum({}), 0.0);
}
