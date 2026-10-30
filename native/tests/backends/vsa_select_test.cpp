// VSA_SELECT (ABI 1.13) on the host: the descriptor rules, the buffer list, and the selection the host reference defines, held to the
// definition of the header written again as a different algorithm (the reference sorts the tiles of a region; the test, like the card's kernel,
// counts for every tile how many tiles beat it). None of it touches a plugin, a device or a vendor library, so every build runs it. The cards'
// kernel is held to the host reference on the card by hip_vsa_select_test, and the core's use of the operation (the FastH3 VSA attention
// selecting on the device) to its own host selection by h3_vsa_test.
//
// What is held:
//   * the descriptor says what the operation is (kind 29: heads, cols = the tiles, veda_video_tiles = the video's tiles, F32 scores over I32
//     tables), a request that is not what the kernels compute is Unsupported, and a malformed one is InvalidArgument naming the field;
//   * the buffer list names the operands with the extents the header gives them, and only the selection table is written;
//   * the selection is the header's definition: the best `keep` tiles of every region under "higher score, then lower tile" with a NaN counting as
//     minus infinity, ascending, one region after the other, after the prefix tiles. Held over scores with ties, equal scores, NaNs of both signs,
//     infinities and zeros of both signs, over regions that keep one tile, all of them or more than there are, tables with entries that are not
//     regions, regions that overlap and tables that keep more than the video has;
//   * and nothing else is written: the entries of the table the selection does not cover come back as the caller left them, and the scores and
//     the region table are not touched.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "vsa_select_cases.hpp"
#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/formats/dtype.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;
using namespace vsa_select_cases;

static_assert(ZETHUS_ABI_VERSION_MINOR >= 13u, "VSA_SELECT is an ABI 1.13 operation");

namespace {

zethus_op_desc vsa_desc(std::int64_t heads, std::int64_t tiles, std::int64_t video) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_VSA_SELECT;
  d.dtype = ZETHUS_DTYPE_F32;
  d.aux_dtype = ZETHUS_DTYPE_I32;
  d.heads = heads;
  d.cols = tiles;
  d.veda_video_tiles = video;
  return d;
}

zethus_op_desc vsa_desc(const Shape& s) { return vsa_desc(s.heads, s.tiles, s.video); }

// Validates the descriptor, checks the operand count against its buffer list and runs the host reference.
Status run_host(const zethus_op_desc& d, const std::vector<void*>& pointers) {
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto buffers = op_buffers(p.value());
  ZT_REQUIRE_OK(buffers);
  ZT_REQUIRE_EQ(buffers.value().size(), pointers.size());
  OpOperands operands;
  operands.count = pointers.size();
  for (std::size_t i = 0; i < pointers.size(); ++i) operands.ptr[i] = pointers[i];
  return host_op_run(p.value(), operands);
}

// ---------------------------------------------------------------------------------------- the definition, written again

// The header's order: key(t) is the score, or minus infinity where it is a NaN; a beats b when its key is higher, or equal and its tile lower.
float key_of(float score) { return std::isnan(score) ? -std::numeric_limits<float>::infinity() : score; }

bool beats(const float* row, std::int32_t a, std::int32_t b) {
  const float ka = key_of(row[a]), kb = key_of(row[b]);
  return ka > kb || (ka == kb && a < b);
}

// The selection table the definition gives, from a table that holds `fill` everywhere: for every head and video query tile, every valid region in
// the order of the table, the tiles that fewer than `keep` tiles of the region beat, ascending, after the prefix tiles and the tiles the regions
// before it selected; a tile whose place is past the row is dropped.
std::vector<std::int32_t> definition(const Shape& s, const std::vector<float>& scores, const std::vector<std::int32_t>& regions, std::int32_t fill) {
  const std::int32_t tiles = static_cast<std::int32_t>(s.tiles), prefix = static_cast<std::int32_t>(s.tiles - s.video);
  std::vector<std::int32_t> table(scores.size(), fill);
  for (std::int64_t h = 0; h < s.heads; ++h) {
    for (std::int32_t q = prefix; q < tiles; ++q) {
      const std::size_t first = (static_cast<std::size_t>(h) * static_cast<std::size_t>(tiles) + static_cast<std::size_t>(q)) * static_cast<std::size_t>(tiles);
      const float* row = scores.data() + first;
      std::int32_t placed = 0;
      for (std::size_t r = 0; r < ZETHUS_VSA_SELECT_MAX_REGIONS; ++r) {
        const std::int32_t start = regions[3 * r], stop = regions[3 * r + 1], keep = regions[3 * r + 2];
        if (stop <= start || start < prefix || stop > tiles || keep < 1) continue;  // not a region
        std::int32_t chosen = 0;
        for (std::int32_t a = start; a < stop; ++a) {
          std::int32_t beaten_by = 0;
          for (std::int32_t b = start; b < stop; ++b) beaten_by += (b != a && beats(row, b, a)) ? 1 : 0;
          if (beaten_by >= keep) continue;
          const std::int32_t slot = prefix + placed + chosen;
          if (slot < tiles) table[first + static_cast<std::size_t>(slot)] = a;
          ++chosen;
        }
        placed += chosen;
      }
    }
  }
  return table;
}

// The operation on the host reference, from a table that holds `fill` everywhere.
std::vector<std::int32_t> select_on_host(const Shape& s, std::vector<float> scores, std::vector<std::int32_t> regions, std::int32_t fill) {
  std::vector<std::int32_t> table(scores.size(), fill);
  const std::vector<float> scores_before = scores;
  const std::vector<std::int32_t> regions_before = regions;
  ZT_REQUIRE_OK(run_host(vsa_desc(s), {scores.data(), regions.data(), table.data()}));
  // the scores and the region table are inputs: untouched (compared as bits, a NaN is not equal to itself)
  ZT_CHECK(scores.size() == scores_before.size() && std::memcmp(scores.data(), scores_before.data(), scores.size() * sizeof(float)) == 0);
  ZT_CHECK(regions == regions_before);
  return table;
}

}  // namespace

// ------------------------------------------------------------------------------------------ the descriptor and the buffers

ZT_TEST(vsa_select, the_descriptor_and_the_buffer_list_say_what_the_operation_is) {
  const zethus_op_desc d = vsa_desc(38, 214, 193);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  ZT_CHECK(p.value().kind == OpKind::VsaSelect);
  ZT_CHECK(p.value().dtype == DType::F32);
  ZT_CHECK(p.value().aux_dtype == DType::I32);
  ZT_CHECK_EQ(p.value().heads, 38);
  ZT_CHECK_EQ(p.value().cols, 214);
  ZT_CHECK_EQ(p.value().tiles.video_tiles, 193);
  ZT_CHECK_EQ(static_cast<int>(ZETHUS_OP_VSA_SELECT), 29);
  ZT_CHECK_EQ(static_cast<int>(OpKind::VsaSelect), 29);
  const auto b = op_buffers(p.value());
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_EQ(b.value().size(), 3u);
  const char* names[] = {"scores", "regions", "index"};
  const DType types[] = {DType::F32, DType::I32, DType::I32};
  const std::uint64_t elements[] = {38u * 214u * 214u, 3u * ZETHUS_VSA_SELECT_MAX_REGIONS, 38u * 214u * 214u};
  for (std::size_t i = 0; i < 3; ++i) {
    ZT_CHECK_EQ(std::string(b.value()[i].name), std::string(names[i]));
    ZT_CHECK(b.value()[i].type == types[i]);
    ZT_CHECK_EQ(b.value()[i].elements, elements[i]);
    ZT_CHECK_EQ(b.value()[i].bytes, elements[i] * 4u);
    ZT_CHECK_EQ(b.value()[i].written, i == 2);    // only the selection table is written
    ZT_CHECK_EQ(b.value()[i].in_place_with, -1);  // and it may overlap no other operand
  }
  const std::string text = describe_op(p.value());
  ZT_CHECK(text.find("VSA_SELECT") != std::string::npos);
  ZT_CHECK(text.find("heads=38") != std::string::npos);
  ZT_CHECK(text.find("tiles=214") != std::string::npos);
  ZT_CHECK(text.find("video_tiles=193") != std::string::npos);
  ZT_CHECK(std::string(op_kind_name(OpKind::VsaSelect)) == "VSA_SELECT");
}

ZT_TEST(vsa_select, what_the_kernels_do_not_compute_is_unsupported_not_malformed) {
  for (const zethus_dtype type : {ZETHUS_DTYPE_F16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_F64, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_I32}) {
    zethus_op_desc d = vsa_desc(2, 16, 12);
    d.dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "VSA_SELECT");
  }
  for (const zethus_dtype type : {ZETHUS_DTYPE_F32, ZETHUS_DTYPE_F16, ZETHUS_DTYPE_BF16, ZETHUS_DTYPE_I8, ZETHUS_DTYPE_F64}) {
    zethus_op_desc d = vsa_desc(2, 16, 12);
    d.aux_dtype = type;
    ZT_CHECK_ERR_MSG(validate_op_desc(&d), Errc::Unsupported, "VSA_SELECT");
  }
  // the tiles a block's LDS holds: ZETHUS_VSA_SELECT_MAX_TILES is the last size that is done, one past it is well formed and not done
  zethus_op_desc at_limit = vsa_desc(1, ZETHUS_VSA_SELECT_MAX_TILES, 1);
  ZT_CHECK_OK(validate_op_desc(&at_limit));
  zethus_op_desc past = vsa_desc(1, ZETHUS_VSA_SELECT_MAX_TILES + 1, 1);
  ZT_CHECK_ERR_MSG(validate_op_desc(&past), Errc::Unsupported, "VSA_SELECT");
  past = vsa_desc(1, ZETHUS_VSA_SELECT_MAX_TILES * 100, 1);
  ZT_CHECK_ERR_MSG(validate_op_desc(&past), Errc::Unsupported, "VSA_SELECT");
}

ZT_TEST(vsa_select, a_malformed_descriptor_is_invalid_and_names_the_field) {
  const auto bad = [&](const char* what, const char* mentions, auto edit) {
    zethus_op_desc d = vsa_desc(2, 16, 12);
    edit(d);
    const auto p = validate_op_desc(&d);
    if (p.ok() || p.error().code != Errc::InvalidArgument || p.error().message.find(mentions) == std::string::npos) {
      zt::record_failure(__FILE__, __LINE__, std::string(what) + ": expected InvalidArgument mentioning '" + mentions + "', got " + zt::error_text(p));
    }
  };
  bad("a flag", "flag", [](zethus_op_desc& d) { d.flags = 1; });
  bad("no aux_dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = ZETHUS_DTYPE_INVALID; });
  bad("an aux_dtype that is no dtype", "aux_dtype", [](zethus_op_desc& d) { d.aux_dtype = static_cast<zethus_dtype>(99); });
  bad("rows", "rows", [](zethus_op_desc& d) { d.rows = 1; });
  bad("head_dim", "head_dim", [](zethus_op_desc& d) { d.head_dim = 128; });
  bad("an eps", "eps", [](zethus_op_desc& d) { d.eps = 1e-6; });
  bad("a scalar", "scalar", [](zethus_op_desc& d) { d.scalar = 64.0; });
  bad("a reserved field", "reserved", [](zethus_op_desc& d) { d.reserved = 1; });
  bad("no heads", "heads", [](zethus_op_desc& d) { d.heads = 0; });
  bad("negative heads", "heads", [](zethus_op_desc& d) { d.heads = -2; });
  bad("no tiles", "cols", [](zethus_op_desc& d) { d.cols = 0; });
  bad("no video tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 0; });
  bad("negative video tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = -1; });
  bad("more video tiles than tiles", "veda_video_tiles", [](zethus_op_desc& d) { d.veda_video_tiles = 17; });
  bad("a veda_head_first", "Veda", [](zethus_op_desc& d) { d.veda_head_first = 1; });
  bad("a veda_tile_slots", "Veda", [](zethus_op_desc& d) { d.veda_tile_slots = 128; });
  bad("a veda_row_stride", "Veda", [](zethus_op_desc& d) { d.veda_row_stride = 128; });
  bad("a veda_out_stride", "Veda", [](zethus_op_desc& d) { d.veda_out_stride = 128; });
  bad("a 1.2 geometry field", "geometry", [](zethus_op_desc& d) { d.channels_in = 4; });
  bad("an attention field", "attention", [](zethus_op_desc& d) { d.attn_batch = 1; });
  // the geometry lives in the fields 1.5 appended: a descriptor that ends before them cannot ask for the operation
  bad("a 1.1 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_1; });
  bad("a 1.2 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_2; });
  bad("a 1.4 sized descriptor", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_4; });
  bad("a descriptor that ends inside the 1.5 fields", "1.5", [](zethus_op_desc& d) { d.struct_size = ZETHUS_OP_DESC_SIZE_1_4 + 16; });

  // Well formed, but too large to size: the extents are checked for overflow when the buffers are listed. (More than the tiles a block holds is
  // Unsupported first, so the tiles stay within the limit and the head count is what cannot be sized.)
  zethus_op_desc huge = vsa_desc(std::int64_t{1} << 50, 1000, 1);
  const auto p = validate_op_desc(&huge);
  ZT_REQUIRE_OK(p);
  ZT_CHECK_ERR_MSG(op_buffers(p.value()), Errc::InvalidArgument, "overflow");
}

// ------------------------------------------------------------------------------------------ the selection

ZT_TEST(vsa_select, a_few_rows_worked_by_hand) {
  // One head, six tiles, the first two the prefix. Query tile 2 scores its key tiles (0..5) as below; the region is the video's four tiles
  // 2..5 and keeps two of them.
  //   tile:   0    1    2    3     4    5
  //   score:  9   -1   0.5  2.0  NaN  2.0
  // The key of the NaN is minus infinity. Of tiles 2..5 the order is 3 and 5 (a tie at 2.0: the lower tile first), then 2 (0.5), then 4 (the NaN).
  // So the best two are 3 and 5, and the row lists them, ascending, in the entries after the prefix tiles' two: entries 2 and 3.
  const Shape s = shape(1, 6, 4, {{2, 6, 2}});
  std::vector<float> scores(36, 0.0f);
  const float row2[6] = {9.0f, -1.0f, 0.5f, 2.0f, float_from_bits(0x7fc00000u), 2.0f};
  std::memcpy(scores.data() + 2 * 6, row2, sizeof row2);
  // query tile 3: tiles 2..5 score 1, 1, 7, 7 -> the best two are the tied 4 and 5 (higher), listed ascending
  const float row3[6] = {0.0f, 0.0f, 1.0f, 1.0f, 7.0f, 7.0f};
  std::memcpy(scores.data() + 3 * 6, row3, sizeof row3);
  // query tile 4: all four tiles equal -> the lowest two tiles, 2 and 3
  const float row4[6] = {0.0f, 0.0f, 4.0f, 4.0f, 4.0f, 4.0f};
  std::memcpy(scores.data() + 4 * 6, row4, sizeof row4);
  // query tile 5: a NaN row (every key is minus infinity: all tie) -> 2 and 3 again
  const float nan = float_from_bits(0x7fc00000u);
  const float row5[6] = {0.0f, 0.0f, nan, nan, nan, nan};
  std::memcpy(scores.data() + 5 * 6, row5, sizeof row5);
  const std::vector<std::int32_t> table = select_on_host(s, scores, region_table(s.regions), kUntouched);
  const std::int32_t want[36] = {
      // query tiles 0 and 1 are prefix tiles: not written
      kUntouched, kUntouched, kUntouched, kUntouched, kUntouched, kUntouched,  //
      kUntouched, kUntouched, kUntouched, kUntouched, kUntouched, kUntouched,  //
      // query tile 2: 3 and 5 after the two prefix entries (left alone)
      kUntouched, kUntouched, 3, 5, kUntouched, kUntouched,  //
      // query tile 3: 4 and 5
      kUntouched, kUntouched, 4, 5, kUntouched, kUntouched,  //
      // query tile 4: 2 and 3
      kUntouched, kUntouched, 2, 3, kUntouched, kUntouched,  //
      // query tile 5: 2 and 3
      kUntouched, kUntouched, 2, 3, kUntouched, kUntouched,
  };
  for (std::size_t i = 0; i < 36; ++i) {
    if (table[i] != want[i]) zt::record_failure(__FILE__, __LINE__, "entry " + std::to_string(i) + ": expected " + std::to_string(want[i]) + ", got " + std::to_string(table[i]));
  }
  // The definition written again agrees with the numbers worked out above.
  ZT_CHECK(definition(s, scores, region_table(s.regions), kUntouched) == std::vector<std::int32_t>(want, want + 36));
}

ZT_TEST(vsa_select, two_regions_fill_the_row_one_after_the_other_and_the_rest_is_left_alone) {
  // Prefix tile 0; the video tiles 1..7 in two regions: 1..3 keeps 2, 4..7 keeps 1. A row with the scores below selects, per region, the two
  // best of {1, 2, 3} and the best of {4, 5, 6, 7}; the rows list the first region's two tiles then the second's one, at entries 1, 2 and 3.
  const Shape s = shape(1, 8, 7, {{1, 4, 2}, {4, 8, 1}});
  std::vector<float> scores(64, 0.0f);
  for (std::size_t q = 1; q < 8; ++q) {
    // region one: tile 3 and tile 1 beat tile 2; region two: the best is tile (4 + q % 4)
    const float row[8] = {0.0f, 5.0f, 1.0f, 6.0f, q % 4 == 0 ? 9.0f : 0.0f, q % 4 == 1 ? 9.0f : 0.0f, q % 4 == 2 ? 9.0f : 0.0f, q % 4 == 3 ? 9.0f : 0.0f};
    std::memcpy(scores.data() + q * 8, row, sizeof row);
  }
  const std::vector<std::int32_t> table = select_on_host(s, scores, region_table(s.regions), kUntouched);
  for (std::int32_t q = 0; q < 8; ++q) {
    const std::int32_t* row = table.data() + q * 8;
    if (q == 0) {
      for (int t = 0; t < 8; ++t) ZT_CHECK_EQ(row[t], kUntouched);
      continue;
    }
    ZT_CHECK_EQ(row[0], kUntouched);
    ZT_CHECK_EQ(row[1], 1);
    ZT_CHECK_EQ(row[2], 3);
    ZT_CHECK_EQ(row[3], 4 + q % 4);
    for (int t = 4; t < 8; ++t) ZT_CHECK_EQ(row[t], kUntouched);
  }
}

ZT_TEST(vsa_select, the_selection_is_the_definition_of_the_header) {
  std::size_t cases = 0, wrong_words = 0;
  std::uint64_t seed = 1;
  for (const Shape& s : layouts()) {
    const std::vector<std::int32_t> regions = region_table(s.regions);
    for (const Pattern pattern : kPatterns) {
      const std::vector<float> scores = make_scores(s, pattern, ++seed);
      const std::vector<std::int32_t> want = definition(s, scores, regions, kUntouched);
      const std::vector<std::int32_t> got = select_on_host(s, scores, regions, kUntouched);
      ZT_REQUIRE_EQ(got.size(), want.size());
      std::size_t wrong = 0, first = 0;
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (got[i] != want[i]) {
          if (wrong == 0) first = i;
          ++wrong;
        }
      }
      if (wrong != 0) {
        std::printf("    [vsa_select] %s, %s scores: %zu of %zu entries differ from the definition, the first at %zu (host %d, definition %d)\n",
                    label(s).c_str(), pattern_name(pattern), wrong, want.size(), first, static_cast<int>(got[first]), static_cast<int>(want[first]));
      }
      ++cases;
      wrong_words += wrong;
    }
  }
  std::printf("    [vsa_select] %zu cases against the definition: %zu entries differ\n", cases, wrong_words);
  ZT_CHECK_EQ(wrong_words, 0u);
}

ZT_TEST(vsa_select, a_row_selects_distinct_tiles_of_its_region_in_ascending_order) {
  // The properties the definition implies, checked on the output itself and not through the definition written again: each region's selection is
  // min(keep, n) distinct tiles of the region, ascending, and every tile that was taken beats every tile of the region that was not (with the tie
  // to the lower tile).
  const Shape s = shape(2, 64, 56, {{8, 30, 7}, {30, 64, 9}});
  const std::vector<std::int32_t> regions = region_table(s.regions);
  for (const Pattern pattern : {Pattern::Normal, Pattern::Ties, Pattern::Nans}) {
    const std::vector<float> scores = make_scores(s, pattern, 77);
    const std::vector<std::int32_t> table = select_on_host(s, scores, regions, kUntouched);
    for (std::int64_t h = 0; h < s.heads; ++h) {
      for (std::int64_t q = 8; q < 64; ++q) {
        const std::size_t first = static_cast<std::size_t>((h * 64 + q) * 64);
        std::size_t at = 8;
        for (const Region& region : s.regions) {
          const std::int32_t kept = std::min<std::int32_t>(region.keep, region.stop - region.start);
          const std::vector<std::int32_t> taken(table.begin() + static_cast<std::ptrdiff_t>(first + at),
                                                table.begin() + static_cast<std::ptrdiff_t>(first + at + static_cast<std::size_t>(kept)));
          at += static_cast<std::size_t>(kept);
          ZT_CHECK(std::is_sorted(taken.begin(), taken.end()));
          ZT_CHECK(std::adjacent_find(taken.begin(), taken.end()) == taken.end());
          for (const std::int32_t t : taken) ZT_CHECK(t >= region.start && t < region.stop);
          const float* row = scores.data() + first;
          for (std::int32_t t = region.start; t < region.stop; ++t) {
            if (std::binary_search(taken.begin(), taken.end(), t)) continue;
            for (const std::int32_t in : taken) ZT_CHECK(beats(row, in, t));  // every tile that was taken beats every one that was not
          }
        }
      }
    }
  }
}

ZT_TEST(vsa_select, the_scores_of_the_prefix_tiles_are_never_read) {
  // The prefix tiles' scores (the columns before the video's) and the prefix query rows are never read: changing them changes nothing.
  const Shape s = shape(2, 40, 30, {{10, 40, 6}});
  const std::vector<std::int32_t> regions = region_table(s.regions);
  std::vector<float> scores = make_scores(s, Pattern::Normal, 5);
  const std::vector<std::int32_t> first = select_on_host(s, scores, regions, kUntouched);
  for (std::int64_t h = 0; h < s.heads; ++h) {
    for (std::int64_t q = 0; q < 40; ++q) {
      for (std::int64_t t = 0; t < 10; ++t) scores[static_cast<std::size_t>((h * 40 + q) * 40 + t)] = 1.0e30f * static_cast<float>(t + 1);  // prefix columns
    }
    for (std::int64_t q = 0; q < 10; ++q) {
      for (std::int64_t t = 0; t < 40; ++t) scores[static_cast<std::size_t>((h * 40 + q) * 40 + t)] = float_from_bits(0x7fc00000u);  // prefix rows
    }
  }
  ZT_CHECK(select_on_host(s, scores, regions, kUntouched) == first);
}
