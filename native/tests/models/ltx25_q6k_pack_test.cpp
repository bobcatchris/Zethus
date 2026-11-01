// The placement of a stage's resident Q6_K cache (Z-299), with no device: the packer (ltx25_q6k_pack.hpp) on the entry sequences of the 22B
// model's three stages, each as the joint model feeds it - one block's layers after the other's, in the order Ltx25Block::reload and the
// cross attention's reload take their slots, 48 blocks through the one resident block, the plan told after block 0 - against the rule Z-267
// shipped (the newest slab only, 64 MiB slabs), which is replicated here so that what the change removed is pinned as well as what it kept.
//
// The sequences come from the model's dimensions (video_block_dims, audio_block_dims, CrossDims) and the Q6_K size of a layer (210 bytes per
// 256 weights of a row), with every layer taken as Q6_K, which is the largest sequence a checkpoint can ask for: the real checkpoint's tensor
// table, with the layers that are Q6_K in it, is replayed through the same rules by tools/ops/probe_q6k_cache_placement.py.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>

#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_q6k_pack.hpp"
#include "zethus/core/ltx25_weights.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint32_t kBlocks = 48;  // the 22B model's blocks

// The Q6_K bytes of a layer of `out` rows of `in` weights.
constexpr std::uint64_t q6k_bytes(std::uint64_t out, std::uint64_t in) { return out * (in / 256) * 210; }

// One stream block's entries in the order Ltx25Block::reload takes the slots: attn1 q, k, v, out, gate; attn2 q, k, v, out, gate; ff in, ff out.
std::vector<std::uint64_t> block_entries(const BlockDims& d) {
  const std::uint64_t inner = d.inner();
  return {q6k_bytes(inner, d.dim),         q6k_bytes(inner, d.dim),         q6k_bytes(inner, d.dim),         q6k_bytes(d.dim, inner),
          q6k_bytes(d.heads, d.dim),       q6k_bytes(inner, d.dim),         q6k_bytes(inner, d.context_dim), q6k_bytes(inner, d.context_dim),
          q6k_bytes(d.dim, inner),         q6k_bytes(d.heads, d.dim),       q6k_bytes(d.ff_dim, d.dim),      q6k_bytes(d.dim, d.ff_dim)};
}

// The cross attention's entries: a2v then v2a, each q, k, v, out, gate (the query stream's width, the key stream's width).
std::vector<std::uint64_t> cross_entries(const BlockDims& video, const BlockDims& audio, const CrossDims& cross) {
  std::vector<std::uint64_t> entries;
  const std::pair<std::uint64_t, std::uint64_t> widths[] = {{video.dim, audio.dim}, {audio.dim, video.dim}};  // (query, key)
  for (const auto& [query, key] : widths) {
    const std::uint64_t inner = cross.inner();
    entries.push_back(q6k_bytes(inner, query));
    entries.push_back(q6k_bytes(inner, key));
    entries.push_back(q6k_bytes(inner, key));
    entries.push_back(q6k_bytes(query, inner));
    entries.push_back(q6k_bytes(cross.heads, query));
  }
  return entries;
}

std::uint64_t sum(const std::vector<std::uint64_t>& values) {
  std::uint64_t total = 0;
  for (const std::uint64_t v : values) total += v;
  return total;
}

// What the replay of one stage came to.
struct StageRun {
  std::size_t arenas{0};
  std::uint64_t reserved{0};
  std::uint64_t placed{0};
  std::uint64_t slack{0};
  bool addresses_sound{true};  // aligned, inside the arena, and no two entries overlapping
};

// The stage's forward as StageOps::q6k_cache_stage and q6k_cache_place feed the packer: an entry the budget (of entry bytes) has no room for is
// refused (the layer goes through the scratch); else first fit in the open arenas, else a new one of the size the packer says (the room is
// `budget` less what the arenas hold). `plan` tells the packer the block count after block 0, as the joint model does.
StageRun replay(const std::vector<std::uint64_t>& per_block, std::uint32_t blocks, const Q6kPacker::Config& config, bool plan,
                std::uint64_t budget = Q6kPacker::kUnbounded) {
  struct Placed {
    std::size_t arena;
    std::uint64_t offset;
    std::uint64_t bytes;
  };
  Q6kPacker packer(config);
  std::vector<Placed> placed;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    for (const std::uint64_t bytes : per_block) {
      if (budget != Q6kPacker::kUnbounded && packer.placed_bytes() + bytes > budget) continue;
      if (const std::optional<Q6kPacker::Spot> spot = packer.place_open(bytes)) {
        placed.push_back({spot->arena, spot->offset, bytes});
        continue;
      }
      std::uint64_t room = Q6kPacker::kUnbounded;
      if (budget != Q6kPacker::kUnbounded) room = budget > packer.reserved_bytes() ? budget - packer.reserved_bytes() : 0;
      const Q6kPacker::Spot spot = packer.open_arena(packer.next_arena_bytes(bytes, room), bytes);
      placed.push_back({spot.arena, spot.offset, bytes});
    }
    if (b == 0 && plan) packer.project(blocks);
  }

  StageRun run;
  run.arenas = packer.arena_count();
  run.reserved = packer.reserved_bytes();
  run.placed = packer.placed_bytes();
  run.slack = packer.slack_bytes();
  std::stable_sort(placed.begin(), placed.end(), [](const Placed& a, const Placed& c) { return a.arena != c.arena ? a.arena < c.arena : a.offset < c.offset; });
  for (std::size_t i = 0; i < placed.size(); ++i) {
    const Placed& p = placed[i];
    const std::uint64_t footprint = std::max<std::uint64_t>(p.bytes, Q6kPacker::kMinEntry);
    if (p.offset % Q6kPacker::kAlign != 0 || p.offset + footprint > packer.arena_capacity(p.arena)) run.addresses_sound = false;
    if (i + 1 < placed.size() && placed[i + 1].arena == p.arena && p.offset + footprint > placed[i + 1].offset) run.addresses_sound = false;
  }
  return run;
}

// Z-267's q6k_cache_place, as it shipped: the newest slab only, a new slab (the larger of 64 MiB and the entry) when the entry does not fit there.
struct NewestOnly {
  std::vector<std::uint64_t> caps, used;
  void place(std::uint64_t bytes) {
    const std::uint64_t wanted = std::max<std::uint64_t>(bytes, 16);
    if (!caps.empty()) {
      const std::uint64_t at = (used.back() + 255) / 256 * 256;
      if (at + wanted <= caps.back()) {
        used.back() = at + wanted;
        return;
      }
    }
    caps.push_back(std::max<std::uint64_t>(64 * kMiB, wanted));
    used.push_back(wanted);
  }
  std::uint64_t reserved() const { return sum(caps); }
};

}  // namespace

ZT_TEST(ltx25_q6k_pack, first_fit_uses_the_room_the_newest_slab_rule_stranded) {
  const std::vector<std::uint64_t> entries = {40 * kMiB, 40 * kMiB, 20 * kMiB, 20 * kMiB};
  NewestOnly old;
  for (const std::uint64_t bytes : entries) old.place(bytes);
  ZT_CHECK_EQ(old.caps.size(), std::size_t{3});  // 40 | 40 + 20 | 20: the tail of the first slab is never used again

  const StageRun run = replay(entries, 1, Q6kPacker::Config{}, false);  // no plan: arenas are the 64 MiB floor
  ZT_CHECK_EQ(run.arenas, std::size_t{2});       // 40 + 20 | 40 + 20
  ZT_CHECK_EQ(run.reserved, 128 * kMiB);
  ZT_CHECK_EQ(run.placed, 120 * kMiB);
  ZT_CHECK(run.addresses_sound);
}

ZT_TEST(ltx25_q6k_pack, an_entry_larger_than_the_floor_has_an_arena_of_its_own) {
  Q6kPacker packer;  // floor 64 MiB, no plan
  ZT_CHECK_EQ(packer.next_arena_bytes(100 * kMiB), 100 * kMiB);
  ZT_CHECK_EQ(packer.next_arena_bytes(8 * kMiB), 64 * kMiB);
  ZT_CHECK(!packer.place_open(100 * kMiB));
  const Q6kPacker::Spot big = packer.open_arena(packer.next_arena_bytes(100 * kMiB), 100 * kMiB);
  ZT_CHECK_EQ(big.arena, std::size_t{0});
  ZT_CHECK_EQ(big.offset, std::uint64_t{0});
  ZT_CHECK(!packer.place_open(8 * kMiB));  // the 100 MiB arena has nothing left; the smaller entry is not put in a tail that is not there
  const Q6kPacker::Spot small = packer.open_arena(packer.next_arena_bytes(8 * kMiB), 8 * kMiB);
  ZT_CHECK_EQ(small.arena, std::size_t{1});
  ZT_CHECK_EQ(packer.reserved_bytes(), 164 * kMiB);
  ZT_CHECK_EQ(packer.slack_bytes(), 56 * kMiB);
}

ZT_TEST(ltx25_q6k_pack, entries_start_on_256_byte_boundaries_and_take_at_least_sixteen_bytes) {
  Q6kPacker::Config config;
  config.floor_bytes = 4096;
  Q6kPacker packer(config);
  ZT_CHECK(!packer.place_open(100));
  const Q6kPacker::Spot first = packer.open_arena(packer.next_arena_bytes(100), 100);
  ZT_CHECK_EQ(packer.arena_capacity(first.arena), std::uint64_t{4096});
  ZT_CHECK_EQ(first.offset, std::uint64_t{0});
  const std::optional<Q6kPacker::Spot> second = packer.place_open(100);
  const std::optional<Q6kPacker::Spot> third = packer.place_open(100);
  ZT_REQUIRE(second.has_value() && third.has_value());
  ZT_CHECK_EQ(second->offset, std::uint64_t{256});
  ZT_CHECK_EQ(third->offset, std::uint64_t{512});
  ZT_CHECK_EQ(packer.arena_used(0), std::uint64_t{612});  // the end of the last entry; its alignment is padding before the next
  const std::optional<Q6kPacker::Spot> tiny = packer.place_open(1);
  ZT_REQUIRE(tiny.has_value());
  ZT_CHECK_EQ(tiny->offset, std::uint64_t{768});
  ZT_CHECK_EQ(packer.arena_used(0), std::uint64_t{768 + 16});  // an entry of one byte takes sixteen
  ZT_CHECK_EQ(packer.placed_bytes(), std::uint64_t{301});      // the entries' own bytes
}

ZT_TEST(ltx25_q6k_pack, an_entry_that_does_not_fit_the_tail_is_not_put_past_the_arena) {
  Q6kPacker::Config config;
  config.floor_bytes = 1024;
  Q6kPacker packer(config);
  packer.open_arena(packer.next_arena_bytes(1000), 1000);  // 1024: used 1000
  ZT_CHECK(!packer.place_open(100));                       // 1024 aligned up is 1024: no room, and no wrap into a negative remainder
  ZT_CHECK(!packer.place_open(1));                         // not even sixteen bytes
  ZT_CHECK_EQ(packer.arena_count(), std::size_t{1});
}

ZT_TEST(ltx25_q6k_pack, a_plan_makes_the_arenas_few_and_cuts_the_last_to_the_end) {
  // 50 blocks of three entries (10, 6 and 4 MiB): 1,000 MiB in all.
  Q6kPacker::Config planned_config;
  planned_config.arena_bytes = 256 * kMiB;
  planned_config.floor_bytes = 16 * kMiB;
  planned_config.margin_bytes = 2 * kMiB;
  Q6kPacker::Config flat_config = planned_config;
  flat_config.arena_bytes = 0;
  const std::vector<std::uint64_t> block = {10 * kMiB, 6 * kMiB, 4 * kMiB};

  const StageRun flat = replay(block, 50, flat_config, false);
  const StageRun planned = replay(block, 50, planned_config, true);
  ZT_CHECK_EQ(flat.placed, 1000 * kMiB);
  ZT_CHECK_EQ(planned.placed, 1000 * kMiB);
  ZT_CHECK(planned.arenas * 4 < flat.arenas);  // a handful against sixty
  // every closed arena's tail is under the largest entry, and the last holds the margin
  ZT_CHECK(planned.slack <= planned.arenas * 10 * kMiB + planned_config.margin_bytes);
  ZT_CHECK(flat.addresses_sound && planned.addresses_sound);
}

ZT_TEST(ltx25_q6k_pack, a_plan_is_made_once_and_only_when_something_is_placed) {
  Q6kPacker::Config config;
  config.arena_bytes = 1024 * kMiB;
  Q6kPacker packer(config);
  packer.project(48);  // nothing is placed: ignored
  ZT_CHECK_EQ(packer.planned_bytes(), std::uint64_t{0});
  packer.open_arena(packer.next_arena_bytes(10 * kMiB), 10 * kMiB);
  packer.project(1);  // one block is no plan
  ZT_CHECK_EQ(packer.planned_bytes(), std::uint64_t{0});
  packer.project(48);
  ZT_CHECK_EQ(packer.planned_bytes(), 480 * kMiB);
  packer.project(96);  // the first plan stands
  packer.project_total(1);
  ZT_CHECK_EQ(packer.planned_bytes(), 480 * kMiB);
}

ZT_TEST(ltx25_q6k_pack, a_plan_that_runs_out_returns_to_the_floor) {
  Q6kPacker::Config config;
  config.arena_bytes = 1024 * kMiB;
  Q6kPacker packer(config);
  packer.open_arena(packer.next_arena_bytes(10 * kMiB), 10 * kMiB);  // before any plan: the 64 MiB floor
  ZT_CHECK_EQ(packer.arena_capacity(0), 64 * kMiB);
  packer.project_total(30 * kMiB);  // twenty MiB more are expected
  ZT_CHECK_EQ(packer.next_arena_bytes(10 * kMiB), 24 * kMiB);  // what is left of the plan and the margin, and not a whole arena
  ZT_CHECK(packer.place_open(10 * kMiB).has_value());
  ZT_CHECK(packer.place_open(10 * kMiB).has_value());  // the plan is used up: 30 of 30
  ZT_CHECK_EQ(packer.next_arena_bytes(10 * kMiB), 64 * kMiB);  // not an arena the size of each entry from here on
  ZT_CHECK(packer.place_open(10 * kMiB).has_value());          // and a cache that grows past its plan is not refused
  ZT_CHECK_EQ(packer.next_arena_bytes(10 * kMiB), 64 * kMiB);
}

ZT_TEST(ltx25_q6k_pack, an_arena_is_never_larger_than_the_room_the_budget_has_left_nor_smaller_than_its_entry) {
  Q6kPacker::Config config;
  config.arena_bytes = 1024 * kMiB;
  Q6kPacker packer(config);
  packer.open_arena(packer.next_arena_bytes(13 * kMiB), 13 * kMiB);
  packer.project_total(10000 * kMiB);
  ZT_CHECK_EQ(packer.next_arena_bytes(13 * kMiB), 1024 * kMiB);
  ZT_CHECK_EQ(packer.next_arena_bytes(13 * kMiB, 300 * kMiB), 300 * kMiB);
  ZT_CHECK_EQ(packer.next_arena_bytes(13 * kMiB, 5 * kMiB), 13 * kMiB);  // the room is smaller than the entry: the entry's own size
  ZT_CHECK_EQ(packer.next_arena_bytes(13 * kMiB, 0), 13 * kMiB);
  ZT_CHECK_EQ(packer.next_arena_bytes(13 * kMiB, Q6kPacker::kUnbounded), 1024 * kMiB);

  // and a replay on a budget that holds only part of the entries (1,000 MiB of them, a budget of 400) reserves little more than the budget: an
  // arena of the plan's 1 GiB would have been 1,088 MiB
  const std::vector<std::uint64_t> block = {10 * kMiB, 6 * kMiB, 4 * kMiB};
  const StageRun tight = replay(block, 50, config, true, 400 * kMiB);
  ZT_CHECK(tight.placed <= 400 * kMiB);
  ZT_CHECK(tight.reserved <= 400 * kMiB + 20 * kMiB);
  ZT_CHECK(tight.addresses_sound);
}

ZT_TEST(ltx25_q6k_pack, a_refused_arena_is_asked_again_at_half_down_to_the_entry) {
  Q6kPacker packer;
  std::uint64_t size = 1024 * kMiB;
  std::vector<std::uint64_t> asked = {size};
  for (;;) {
    const std::uint64_t smaller = packer.retry_bytes(size, 13 * kMiB);
    if (smaller >= size) break;
    size = smaller;
    asked.push_back(size);
  }
  ZT_REQUIRE_EQ(asked.size(), std::size_t{8});  // 1024, 512, 256, 128, 64, 32, 16, 13
  ZT_CHECK_EQ(asked[1], 512 * kMiB);
  ZT_CHECK_EQ(asked[6], 16 * kMiB);
  ZT_CHECK_EQ(asked[7], 13 * kMiB);
}

ZT_TEST(ltx25_q6k_pack, the_real_models_three_stages_hold_little_beyond_their_entries) {
  const BlockDims video = video_block_dims();
  const BlockDims audio = audio_block_dims();
  const CrossDims cross;
  const std::vector<std::uint64_t> stages[] = {block_entries(video), block_entries(audio), cross_entries(video, audio, cross)};
  const char* const names[] = {"video", "audio", "cross"};

  Q6kPacker::Config config;
  config.arena_bytes = 1024 * kMiB;  // StageOps' default

  std::uint64_t entries = 0, slack = 0, old_slack = 0, old_reserved = 0, reserved = 0;
  std::size_t arenas = 0, slabs = 0;
  for (std::size_t s = 0; s < 3; ++s) {
    const StageRun now = replay(stages[s], kBlocks, config, true);
    NewestOnly old;
    for (std::uint32_t b = 0; b < kBlocks; ++b) {
      for (const std::uint64_t bytes : stages[s]) old.place(bytes);
    }
    const std::uint64_t stage_entries = sum(stages[s]) * kBlocks;
    ZT_CHECK_EQ(now.placed, stage_entries);
    ZT_CHECK(now.addresses_sound);
    std::printf("[q6k_pack] %-5s entries %9.1f MiB | Z-267 slabs %3zu hold %9.1f MiB (slack %7.1f) | arenas %2zu hold %9.1f MiB (slack %6.1f)\n", names[s],
                static_cast<double>(stage_entries) / kMiB, old.caps.size(), static_cast<double>(old.reserved()) / kMiB,
                static_cast<double>(old.reserved() - stage_entries) / kMiB, now.arenas, static_cast<double>(now.reserved) / kMiB,
                static_cast<double>(now.slack) / kMiB);
    entries += stage_entries;
    slack += now.slack;
    reserved += now.reserved;
    arenas += now.arenas;
    old_reserved += old.reserved();
    old_slack += old.reserved() - stage_entries;
    slabs += old.caps.size();
  }
  std::printf("[q6k_pack] all   entries %9.1f MiB | Z-267 slabs %3zu hold %9.1f MiB (slack %7.1f) | arenas %2zu hold %9.1f MiB (slack %6.1f)\n",
              static_cast<double>(entries) / kMiB, slabs, static_cast<double>(old_reserved) / kMiB, static_cast<double>(old_slack) / kMiB, arenas,
              static_cast<double>(reserved) / kMiB, static_cast<double>(slack) / kMiB);

  // Argon's bar (msg-125 section 5(ii)): the slack on the real tables at most 256 MB; what it was is what the 14:11 receipt's growth over the 10:28 one
  // is made of (more than 2 GiB of tails), and the cache is a few dozen allocations where it was some three hundred.
  ZT_CHECK(slack <= 256 * kMiB);
  ZT_CHECK(old_slack > 2048 * kMiB);
  ZT_CHECK(arenas <= 32);
  ZT_CHECK(slabs > 250);
}
