// Where the resident bank's standby buffers live (Z-315).
//
// The resident bank (BlockOptions::resident_bank_bytes) keeps the staged weights of as many blocks as the device has room for: on the 22B model
// a hundred and thirty-eight buffers a block, thirty-eight blocks at the Z-280 cap, five and a half thousand allocations in all. Every one of them
// is a free when the bank is given back, and a cancel gives it back inside the 250 ms the cancel law allows (Z-280, the 310 ms read at 38 blocks):
// a buffer of a few MB costs a device free about what its bytes cost and a call on top, where one allocation of a gigabyte costs about half a
// millisecond (the Z-299 bench: 588 frees were 221 ms, 345 were 47). So the bank's buffers are not allocations: they are views of a few large
// arenas (host::Arena), placed by the Z-299 packer (Q6kPacker, first fit at 256 bytes) with the plan that packer takes: a bank takes one slot at a
// time and the slots are alike, so when the first slot is in, the pool knows what all of them will take, and the arenas it opens from then on are
// the configured size, the last of them cut to the end of the plan.
//
// Two kinds of piece, and why. The copies that fill a slot overlap the compute of the block before it (ABI 1.10: buffer_upload_async after a
// mark), and the ABI's two rules for that are about the whole allocation, which is all a plugin sees of a view (the adapter enforces them on every
// backend, the mock included):
//   - overwrite after use: a buffer that queued work used after the mark a copy waits for is not the destination of that copy;
//   - use after upload: a buffer that is the destination of a copy no fence covers is not used by queued work.
// A kept activation (StageOps::activate_layer) reads the int8 rows and their scales once, in the DEQUANT_INT8 it queues before the mark, and swaps the
// rest (the biases, the norm vectors, an encoded weight) into the block's layers, where the block's own work, queued after the mark, reads them. The
// copies of the next slot are queued behind that work with that mark: into an arena the work reads, they would be refused. So a piece is
//   - Shared (BankUse::Shared): read only by that DEQUANT, before the mark (the rows and the scales, nine tenths of a slot and more). The slots' shared
//     pieces are packed together, in arenas the plan sizes: the copies of slot k + 1 go behind the DEQUANT that read slot k's, which the mark covers.
//   - Private (BankUse::Private): read by the block's work after the mark (what the activation swaps in). Cut from arenas of the slot's own, one
//     arena for a slot's private pieces (what the first slot's came to, and a margin), so no copy of slot k + 1 ever names an arena slot k's work reads.
// begin_slot() says that the next pieces are a new slot's. The first slot is not packed in either kind: its size is not known until it is in, so each
// of its pieces is an arena of its own size (an allocation of its own, as the bank always made them), and the plan packs the slots after it.
//
// What the pool does and does not do:
//
//  - A view is a Buffer. It is swapped into a layer by a kept activation, uploaded to, named in an operation, and let go of, as any buffer is; the
//    arena underneath is freed when the last view of it and the pool's own hold are gone. A slot's shared views are not an arena: they are cut from
//    the arenas in the order the slots fill, so a slot spans one arena boundary or two, and an arena holds a whole slot and parts of its neighbours.
//
//  - Nothing is moved or trimmed. A piece's (arena, offset) is its address for the pool's life. A slot that fails half-way and is dropped leaves its
//    range in the shared arena it shares with the slot before it, unused, until the pool is reset (the bank is closed when a slot fails, and the
//    arenas the dropped slot had to itself go with its views: reset() lets go of the pool's own hold on every arena at once).
//
//  - The room. The pool is told how much free device memory an arena may never touch (set_reserve: the bank's headroom), and an arena is never
//    larger than what is left over that (but never smaller than its first piece). So the pool keeps the rule the bank's growth keeps: the device has
//    at least the headroom free after every arena it opens. A shared arena is cut to what that room funds together with the private arenas of the
//    slots it will serve (shared_room()), so that the last one leaves the next slot's private arena its room. The shared bytes the slots have not filled yet are free memory the bank already holds,
//    and slack_bytes() says how many (at most what one slot's shared pieces take, which is all the next slot can use of them), so the model's growth
//    check can count them as free (the bank grows as far as it would have with an allocation for each piece).
//
//  - A device too full for an arena gives a smaller one, halved down to the piece's own size (Z-299's retry); any other refusal is the caller's.
//
//  - Off: Config::arena_bytes 0 makes every piece an allocation of its own, which is what the bank did before the pool (the diagnostic knob
//    ZETHUS_BANK_ARENA_MB=0 reads as that, for the A/B arm of a session that has to compare the two in one build).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_q6k_pack.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The pool's sizes. The arena of a plan is kBankArenaDefaultBytes unless the diagnostic variable ZETHUS_BANK_ARENA_MB names another (MiB; 0 is off).
inline constexpr std::uint64_t kBankArenaDefaultBytes = std::uint64_t{1024} << 20;  // the size the Z-299 free-cost bench measured as cheapest to give back
// What the last arena of a plan holds beyond the bytes the plan still expects: the pieces of a slot that the plan did not foresee (a block with a layer
// more than the first had) overflow into arenas of their own, so it is a small margin and not a slot. It is also what the bank holds beyond its slots
// at the end, which the tests that read the device's free memory with a full bank (headroom by half a slot) see.
inline constexpr std::uint64_t kBankArenaMarginBytes = std::uint64_t{64} << 10;
// What a slot's private arena holds beyond what the first slot's private pieces took: the room for a piece the first slot did not have.
inline constexpr std::uint64_t kBankSlotMarginBytes = std::uint64_t{16} << 10;

// Who reads a piece, which is where it may live (see above).
enum class BankUse {
  Shared,   // read only by the activation's DEQUANT, before the mark: packed with the other slots' in the plan's arenas
  Private,  // read by the block's own work after the mark: cut from an arena of the slot's own
};

class BankPool {
 public:
  struct Config {
    // The size of an arena while a plan stands and more than this is still expected; 0 means the pool is off and every piece is an allocation of
    // its own.
    std::uint64_t arena_bytes{kBankArenaDefaultBytes};
    // The size of an arena when no plan stands, which is the first slot only: its size is not known until it is in, so it is not packed. A piece
    // gets an arena of its own size (its own allocation, as it was), and the plan packs the slots after it. The bank's first slot is a block's worth
    // of frees (some six milliseconds on the 22B model), and a floor that held it would be an arena the first slot's size is a guess for.
    std::uint64_t floor_bytes{0};
    std::uint64_t margin_bytes{kBankArenaMarginBytes};
    // The device's free memory an arena leaves alone (the bank's headroom); 0 means no bound.
    std::uint64_t reserve_bytes{0};
  };

  // What the pool did, for a session that asks (ZETHUS_Q6K_ARENA_STATS=1 prints it) and for the tests.
  struct Stats {
    std::uint32_t pieces{0};      // the pieces cut (or allocated, when the pool is off)
    std::uint32_t asks{0};        // the allocations asked of the device for arenas, the refused ones included
    std::uint32_t halvings{0};    // the refusals that were answered with a smaller ask
    std::uint64_t allocate_ns{0}; // the time those asks took
  };

  explicit BankPool(host::Context& ctx) : ctx_(&ctx) { configure_packers(); }
  BankPool(const BankPool&) = delete;
  BankPool& operator=(const BankPool&) = delete;

  // The sizes of the arenas still to be opened; before the first piece (the arenas open are as they were made).
  void configure(const Config& config) noexcept {
    config_ = config;
    configure_packers();
  }
  const Config& config() const noexcept { return config_; }
  bool enabled() const noexcept { return config_.arena_bytes != 0; }

  // How much of the device's free memory an arena leaves alone from now on.
  void set_reserve(std::uint64_t bytes) noexcept { config_.reserve_bytes = bytes; }

  // The pieces cut from here on are a new slot's: its private pieces get arenas of their own, and what the slots before it took (of each kind) is what
  // the arenas are sized by. The slots after the first are alike, so the first one that is in says what they come to.
  void begin_slot() {
    if (private_each_ == 0) private_each_ = slot_footprint_;
    if (shared_each_ == 0) shared_each_ = footprint_;
    slot_footprint_ = 0;
    slot_arenas_.clear();  // the pool's own hold on the last slot's private arenas: the views of that slot keep them for as long as the slot lives
    slot_packer_ = Q6kPacker(slot_config());
  }

  // A buffer of `bytes` bytes: a view of an arena with room for it, or of a new one; an allocation of its own when the pool is off.
  Result<host::Buffer> carve(std::uint64_t bytes, BankUse use = BankUse::Shared) {
    if (!enabled() || bytes == 0) {
      ++stats_.pieces;
      return ctx_->allocate(bytes);
    }
    if (use == BankUse::Private) return carve_from(slot_packer_, slot_arenas_, bytes, true);
    return carve_from(packer_, arenas_, bytes, false);
  }

  // The plan of the shared pieces: the bank will take `slots` slots in all, alike, and the first is in: what is still to come is the first slot's shared
  // footprint (its pieces at the packer's alignment, which is what they take of an arena) times `slots`, less what is placed. Only the first plan
  // counts (the packer's rule). The private pieces are not planned: each slot has an arena of its own for them.
  void project(std::uint32_t slots) noexcept {
    if (slots >= 2 && footprint_ != 0) packer_.project_total(footprint_ * slots);
  }

  // What the shared arenas hold beyond the pieces cut from them: free memory the bank has already taken, and will fill with the slots to come. At
  // most what one slot's shared pieces take (once the second slot has begun), which is all the next slot can use of it.
  std::uint64_t slack_bytes() const noexcept {
    const std::uint64_t slack = packer_.slack_bytes();
    return shared_each_ != 0 ? std::min(slack, shared_each_) : slack;
  }
  std::uint64_t reserved_bytes() const noexcept { return packer_.reserved_bytes(); }
  std::uint64_t placed_bytes() const noexcept { return packer_.placed_bytes(); }
  std::uint64_t planned_bytes() const noexcept { return packer_.planned_bytes(); }
  // The shared arenas the pool holds, and the private ones of the slot that has begun (the earlier slots' are held by their views alone).
  std::size_t arena_count() const noexcept { return arenas_.size(); }
  std::size_t slot_arena_count() const noexcept { return slot_arenas_.size(); }
  const Stats& stats() const noexcept { return stats_; }

  // Lets go of the pool's own hold on every arena and forgets the placements: a bank that is given back, or one that was closed with a slot
  // dropped. An arena no view refers to is freed now; one a view does goes with its last view. The next piece starts a new plan.
  void reset() {
    if ((!arenas_.empty() || !slot_arenas_.empty()) && stats_enabled()) {
      std::fprintf(stderr,
                   "[bank] reset arenas=%zu slot_arenas=%zu reserved_mb=%.1f placed_mb=%.1f slack_mb=%.1f planned_mb=%.1f asks=%u halvings=%u alloc_ms=%.3f\n",
                   arenas_.size(), slot_arenas_.size(), mib(packer_.reserved_bytes()), mib(packer_.placed_bytes()), mib(packer_.slack_bytes()),
                   mib(packer_.planned_bytes()), stats_.asks, stats_.halvings, static_cast<double>(stats_.allocate_ns) / 1e6);
      std::fflush(stderr);
    }
    arenas_.clear();
    slot_arenas_.clear();
    footprint_ = 0;
    slot_footprint_ = 0;
    shared_each_ = 0;
    private_each_ = 0;
    packer_ = Q6kPacker(shared_config());
    slot_packer_ = Q6kPacker(slot_config());
    stats_ = Stats{};
  }

  // ZETHUS_BANK_ARENA_MB: the diagnostic knob for the arena size (MiB; 0 is off); unset or empty leaves the default.
  static Config config_from_env() {
    Config config;
    if (const char* text = std::getenv("ZETHUS_BANK_ARENA_MB"); text != nullptr && *text != '\0') {
      config.arena_bytes = std::strtoull(text, nullptr, 10) << 20;
    }
    return config;
  }

  // ZETHUS_Q6K_ARENA_STATS=1 (the gate the stage's Q6_K cache reads): the pool says on stderr what its arenas cost. Read once; additive.
  static bool stats_enabled() {
    static const bool on = [] {
      const char* gate = std::getenv("ZETHUS_Q6K_ARENA_STATS");
      return gate != nullptr && *gate != '\0' && std::strcmp(gate, "0") != 0;
    }();
    return on;
  }

 private:
  // The packer of the shared pieces: the plan's arenas.
  Q6kPacker::Config shared_config() const noexcept {
    Q6kPacker::Config config;
    config.arena_bytes = config_.arena_bytes;
    config.floor_bytes = config_.floor_bytes;
    config.margin_bytes = config_.margin_bytes;
    return config;
  }

  // The packer of one slot's private pieces: no plan, and an arena that holds what the first slot's private pieces came to (and a margin), so that a
  // slot's private pieces are one arena. Until the first slot is in (no figure yet) a piece gets an arena of its own size.
  Q6kPacker::Config slot_config() const noexcept {
    Q6kPacker::Config config;
    config.arena_bytes = 0;
    config.floor_bytes = private_each_ != 0 ? private_each_ + kBankSlotMarginBytes : 0;
    config.margin_bytes = 0;
    return config;
  }

  void configure_packers() noexcept {
    packer_.configure(shared_config());
    slot_packer_.configure(slot_config());
  }

  // What the device has left over the reserve, or no bound: a backend that reports no free memory cannot be told how much room is left.
  std::uint64_t room_bytes() const {
    if (config_.reserve_bytes == 0) return Q6kPacker::kUnbounded;
    const Result<host::DeviceInfo> info = ctx_->info();
    if (!info || info.value().free_memory_bytes == 0) return Q6kPacker::kUnbounded;
    const std::uint64_t available = info.value().free_memory_bytes;
    return available > config_.reserve_bytes ? available - config_.reserve_bytes : 0;
  }

  // What the device leaves for the next shared arena. An arena of A shared bytes serves A / shared_each slots, and each of them opens an arena of its
  // own for its private pieces outside it, so the arena is cut to what the room funds with those: A + (A / shared_each) * slot_arena <= room. Cut to the
  // whole room, a clipped arena would take every byte down to the reserve and the next slot's private arena would be left none: the bank would stop
  // two slots in whatever the room had held.
  std::uint64_t shared_room() const {
    const std::uint64_t room = room_bytes();
    if (room == Q6kPacker::kUnbounded || shared_each_ == 0 || private_each_ == 0) return room;
    const std::uint64_t unit = shared_each_ + Q6kPacker::align_up(private_each_ + kBankSlotMarginBytes);
    return room / unit * shared_each_ + room % unit * shared_each_ / unit;
  }

  // One piece out of `packer`'s arenas (`arenas` are the ones the packer's indices mean): in an open arena with room for it, or in a new one, as large as
  // the packer says but no larger than the device leaves over the reserve.
  Result<host::Buffer> carve_from(Q6kPacker& packer, std::vector<host::Arena>& arenas, std::uint64_t bytes, bool slot_private) {
    if (const std::optional<Q6kPacker::Spot> spot = packer.place_open(bytes)) return piece(arenas, spot->arena, spot->offset, bytes, slot_private);

    const std::uint64_t asked = packer.next_arena_bytes(bytes, slot_private ? room_bytes() : shared_room());
    std::uint64_t size = asked;
    std::uint32_t halved = 0;
    std::uint64_t spent_ns = 0;
    for (;;) {
      const auto started = std::chrono::steady_clock::now();
      Result<host::Arena> made = host::Arena::create(*ctx_, size);
      const auto took =
          static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count());
      spent_ns += took;
      stats_.allocate_ns += took;
      ++stats_.asks;
      if (made) {
        arenas.push_back(std::move(made).value());
        const Q6kPacker::Spot spot = packer.open_arena(size, bytes);
        if (stats_enabled()) {
          std::fprintf(stderr,
                       "[bank] arena kind=%s index=%zu asked_mb=%.1f got_mb=%.1f halvings=%u alloc_ms=%.3f reserved_mb=%.1f placed_mb=%.1f planned_mb=%.1f\n",
                       slot_private ? "private" : "shared", spot.arena, mib(asked), mib(size), halved, static_cast<double>(spent_ns) / 1e6,
                       mib(packer.reserved_bytes()), mib(packer.placed_bytes()), mib(packer.planned_bytes()));
          std::fflush(stderr);
        }
        return piece(arenas, spot.arena, spot.offset, bytes, slot_private);
      }
      const std::uint64_t smaller = packer.retry_bytes(size, bytes);
      if (made.error().code != Errc::OutOfMemory || smaller >= size) {
        if (stats_enabled()) {
          std::fprintf(stderr, "[bank] arena refused kind=%s asked_mb=%.1f last_mb=%.1f halvings=%u alloc_ms=%.3f reserved_mb=%.1f error_code=%d\n",
                       slot_private ? "private" : "shared", mib(asked), mib(size), halved, static_cast<double>(spent_ns) / 1e6,
                       mib(packer.reserved_bytes()), static_cast<int>(made.error().code));
          std::fflush(stderr);
        }
        return std::move(made).take_error();
      }
      ++halved;
      ++stats_.halvings;
      size = smaller;
    }
  }

  Result<host::Buffer> piece(std::vector<host::Arena>& arenas, std::size_t arena, std::uint64_t offset, std::uint64_t bytes, bool slot_private) {
    ++stats_.pieces;
    // what the pieces cut so far take of an arena: each at the packer's alignment (a plan counts these, not the bare sizes)
    (slot_private ? slot_footprint_ : footprint_) += Q6kPacker::align_up(std::max(bytes, Q6kPacker::kMinEntry));
    return arenas[arena].carve(offset, bytes);
  }

  static double mib(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

  host::Context* ctx_;
  Config config_;
  Q6kPacker packer_;                    // the shared pieces
  std::vector<host::Arena> arenas_;     // ... and their arenas
  Q6kPacker slot_packer_;               // the private pieces of the slot that has begun
  std::vector<host::Arena> slot_arenas_;  // ... and their arenas
  std::uint64_t footprint_{0};          // what the shared pieces cut so far take of an arena
  std::uint64_t slot_footprint_{0};     // what the private pieces of the slot that has begun take of an arena
  std::uint64_t shared_each_{0};        // what the first slot's shared pieces took: what every slot's will (0 until the second slot has begun)
  std::uint64_t private_each_{0};       // ... and its private pieces
  Stats stats_;
};

}  // namespace zethus::ltx25
