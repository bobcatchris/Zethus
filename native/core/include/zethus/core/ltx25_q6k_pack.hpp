// Where a stage's resident Q6_K cache puts its entries (Z-299).
//
// A stage (StageOps) keeps the Q6_K blocks of every layer it has decoded on the device, packed into a few large buffers
// ("arenas") and not one allocation each: a job-scale cache is some sixteen hundred layer tensors, and freeing them one by one
// at the end of a run was the cancel law's 250 ms (Z-267). This is the placement alone, with no device in it, so the same
// arithmetic runs in the stage and in the test that pins it on the real model's entry sequence.
//
// What it does, and why each part is there:
//
//  - First fit. An entry goes into the oldest arena that has room for it, at the next 256-byte boundary. The Z-267 packer
//    placed an entry in the newest slab only and opened a new one when it did not fit, so the room left in a slab was never
//    used again. With first fit a tail is used by a later entry that is small enough.
//
//  - An arena much larger than an entry. First fit alone does not help when the arena is small: a slab of 64 MiB holds four
//    entries of 13.125 MiB (a 4096 x 4096 layer) or one of 52.5 MiB (a video feed-forward layer) and a few small ones, and
//    11.5 MiB is left over whatever order they come in, nearly a fifth of the slab and too small for the next entry. An arena
//    of 1 GiB holds 78 of the 13.125 MiB entries and what is left of it is under one entry. So the arenas are made large, and
//    the stage then has a handful of them and not some three hundred.
//
//  - A plan. Large arenas need the stage to know how much is coming, or the last one is mostly empty. A joint model streams
//    all of its blocks through one resident block, so a stage's cache takes the layers of every block, one block after the
//    other, and the blocks are alike: when the first block has been placed, the stage can say how many blocks there are
//    (project) and the cache then expects "what the first block took, times that many". While a plan stands, a new arena is
//    the configured size (Config::arena_bytes) or, when less than that is still expected, what is still expected plus a
//    margin: the last arena is cut to the end of the plan, and the bytes held beyond the entries are the margin, the tails
//    of the arenas opened before the plan (the first block's, at the floor size) and what first fit could not use. Without a
//    plan (a stage nobody told, a plan that has been used up, a cache that grew past it) an arena is Config::floor_bytes, or
//    the entry's own size when that is larger, which is the slab of Z-267 with first fit added and has its slack.
//
//  - A room. The caller says how much the cache's budget has left to reserve; an arena is never larger than that (but never
//    smaller than its first entry), so a stage near its budget does not reserve a whole arena it cannot fill.
//
// Nothing is ever evicted, moved or trimmed: an entry's (arena, offset) is its address for the stage's life.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace zethus::ltx25 {

class Q6kPacker {
 public:
  static constexpr std::uint64_t kAlign = 256;     // an entry starts at a multiple of this inside its arena
  static constexpr std::uint64_t kMinEntry = 16;   // the least an entry takes (a zero-byte entry still has an address)
  static constexpr std::uint64_t kUnbounded = ~std::uint64_t{0};

  struct Config {
    // The size of an arena while a plan stands and more than this is still expected; 0 means no plan is ever used (every arena is
    // floor_bytes). A diagnostic knob in the stage (ZETHUS_Q6K_ARENA_MB), not a setting.
    std::uint64_t arena_bytes{0};
    // The size of an arena when no plan stands. An entry larger than this gets an arena of its own size.
    std::uint64_t floor_bytes{std::uint64_t{64} << 20};
    // What the last arena of a plan holds beyond the bytes the plan still expects.
    std::uint64_t margin_bytes{std::uint64_t{4} << 20};
  };

  struct Spot {
    std::size_t arena{0};
    std::uint64_t offset{0};
  };

  Q6kPacker() = default;
  explicit Q6kPacker(const Config& config) : config_(config) {}

  // Before the first placement; a later call changes the sizes of the arenas still to be opened, never one that is open.
  void configure(const Config& config) noexcept { config_ = config; }
  const Config& config() const noexcept { return config_; }

  // The oldest open arena that has room for an entry of `bytes`: the entry is recorded there and its place returned. Nothing when
  // no open arena has room (the caller then asks next_arena_bytes, allocates, and calls open_arena).
  std::optional<Spot> place_open(std::uint64_t bytes) {
    const std::uint64_t wanted = std::max(bytes, kMinEntry);
    for (std::size_t i = 0; i < arenas_.size(); ++i) {
      Arena& arena = arenas_[i];
      const std::uint64_t at = align_up(arena.used);
      if (at <= arena.capacity && wanted <= arena.capacity - at) {
        arena.used = at + wanted;
        placed_ += bytes;
        return Spot{i, at};
      }
    }
    return std::nullopt;
  }

  // How large the next arena is to be, an entry of `bytes` going into it first. `room` is what the cache's budget still has to
  // reserve (kUnbounded: no bound). Never less than the entry.
  std::uint64_t next_arena_bytes(std::uint64_t bytes, std::uint64_t room = kUnbounded) const noexcept {
    const std::uint64_t wanted = std::max(bytes, kMinEntry);
    std::uint64_t size = config_.floor_bytes;
    if (config_.arena_bytes != 0 && planned_ > placed_) {
      const std::uint64_t left = planned_ - placed_;  // what the plan still expects, the entry about to be placed included
      size = std::min(config_.arena_bytes, left + config_.margin_bytes);
    }
    size = std::max(size, wanted);
    if (room != kUnbounded) size = std::min(size, std::max(wanted, room));
    return align_up(size);
  }

  // The arena the caller has allocated, `capacity` bytes (what next_arena_bytes said, or a smaller one: see retry_bytes), takes
  // the entry of `bytes` at its start. The arena's index is the order the arenas were opened in.
  Spot open_arena(std::uint64_t capacity, std::uint64_t bytes) {
    const std::uint64_t wanted = std::max(bytes, kMinEntry);
    arenas_.push_back(Arena{capacity, wanted});
    reserved_ += capacity;
    placed_ += bytes;
    return Spot{arenas_.size() - 1, 0};
  }

  // The size to ask for after the device refused `failed` bytes: half of it, but never less than the entry. The caller gives up
  // when this is not smaller than what it asked for.
  std::uint64_t retry_bytes(std::uint64_t failed, std::uint64_t bytes) const noexcept {
    const std::uint64_t wanted = align_up(std::max(bytes, kMinEntry));
    return std::max(failed / 2 / kAlign * kAlign, wanted);
  }

  // The plan: `total` bytes of entries are expected in all. Only the first plan counts, and only once an arena is open.
  void project_total(std::uint64_t total) noexcept {
    if (planned_ == 0 && !arenas_.empty() && total > placed_) planned_ = total;
  }
  // The same, for a stage whose cache has taken the entries of one block of `blocks` alike: what it has taken, times that many.
  void project(std::uint32_t blocks) noexcept {
    if (planned_ != 0 || blocks < 2 || placed_ == 0) return;
    project_total(placed_ * blocks);
  }

  std::size_t arena_count() const noexcept { return arenas_.size(); }
  std::uint64_t arena_capacity(std::size_t index) const { return arenas_[index].capacity; }
  std::uint64_t arena_used(std::size_t index) const { return arenas_[index].used; }
  // The bytes of the arenas, and of the entries placed in them (an entry's own size, not its aligned footprint).
  std::uint64_t reserved_bytes() const noexcept { return reserved_; }
  std::uint64_t placed_bytes() const noexcept { return placed_; }
  std::uint64_t planned_bytes() const noexcept { return planned_; }
  // What the arenas hold beyond the entries.
  std::uint64_t slack_bytes() const noexcept { return reserved_ > placed_ ? reserved_ - placed_ : 0; }

  static constexpr std::uint64_t align_up(std::uint64_t n) noexcept { return (n + kAlign - 1) / kAlign * kAlign; }

 private:
  struct Arena {
    std::uint64_t capacity{0};
    std::uint64_t used{0};  // the end of the last entry placed, its alignment padding before it included
  };
  Config config_;
  std::vector<Arena> arenas_;
  std::uint64_t reserved_{0};
  std::uint64_t placed_{0};
  std::uint64_t planned_{0};
};

}  // namespace zethus::ltx25
