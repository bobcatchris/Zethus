// A table of live objects addressed by opaque 64-bit handles.
//
//   handle = (tag << 48) | (generation << 32) | (slot index + 1)
//
// Zero is never a handle (the low word is at least 1). Freeing a slot bumps its 16-bit generation, so a
// handle that was freed stays invalid even after the slot is reused for something else, which is what
// the ABI promises for buffers and contexts. A slot whose generation counter would wrap is retired for
// good instead of reused, so "never valid again" holds however long the process runs; the price is one
// small slot per 65,535 reuses of the same slot.
//
// The tag distinguishes tables: the adapter gives every live context's buffer table its own tag, so a
// buffer handle from one context is rejected by another instead of silently naming that context's own
// buffer in the same slot.
//
// Not thread safe: the owner serialises access (a context is single threaded by contract; the table of
// contexts takes a mutex).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::backend {

template <class T>
class HandleTable {
 public:
  static constexpr std::uint32_t kMaxGeneration = 0xffffu;

  HandleTable() = default;
  // first_generation exists so a test can start a slot next to the wrap-around point.
  explicit HandleTable(std::uint16_t tag, std::uint32_t first_generation = 1) noexcept
      : tag_(tag), first_generation_(first_generation == 0 || first_generation > kMaxGeneration ? 1u : first_generation) {}

  std::uint16_t tag() const noexcept { return tag_; }

  // Stores the value and returns its handle. Fails only when 2^32 - 1 slots are in use.
  Result<std::uint64_t> insert(T value) {
    std::uint32_t index = 0;
    if (!free_.empty()) {
      index = free_.back();
      free_.pop_back();
    } else {
      if (slots_.size() >= kMaxSlots) {
        return make_error(Errc::OutOfMemory, "handle table is full");
      }
      index = static_cast<std::uint32_t>(slots_.size());
      Slot fresh;
      fresh.generation = first_generation_;
      slots_.push_back(std::move(fresh));
    }
    Slot& slot = slots_[index];
    slot.value.emplace(std::move(value));
    ++live_;
    return compose(slot.generation, index);
  }

  // The live value for the handle, or nullptr when the handle is zero, stale, foreign or out of range.
  T* find(std::uint64_t handle) noexcept {
    Slot* slot = slot_for(handle);
    return slot != nullptr ? &*slot->value : nullptr;
  }
  const T* find(std::uint64_t handle) const noexcept {
    return const_cast<HandleTable*>(this)->find(handle);
  }

  // Removes the value and hands it back; the handle (and every copy of it) is dead from now on.
  std::optional<T> erase(std::uint64_t handle) {
    Slot* slot = slot_for(handle);
    if (slot == nullptr) return std::nullopt;
    const std::uint32_t index = static_cast<std::uint32_t>(slot - slots_.data());
    std::optional<T> out(std::move(*slot->value));
    retire_or_recycle(*slot, index);
    return out;
  }

  std::size_t size() const noexcept { return live_; }
  bool empty() const noexcept { return live_ == 0; }

  // Slots that will never be handed out again because their generation counter ran out.
  std::size_t retired_slots() const noexcept {
    std::size_t n = 0;
    for (const Slot& slot : slots_) n += slot.retired ? 1u : 0u;
    return n;
  }

  // Empties the table and returns every value with the handle it had, oldest slot first.
  std::vector<std::pair<std::uint64_t, T>> drain() {
    std::vector<std::pair<std::uint64_t, T>> out;
    out.reserve(live_);
    for (std::size_t i = 0; i < slots_.size(); ++i) {
      Slot& slot = slots_[i];
      if (!slot.value.has_value()) continue;
      const std::uint64_t handle = compose(slot.generation, static_cast<std::uint32_t>(i));
      out.emplace_back(handle, std::move(*slot.value));
      retire_or_recycle(slot, static_cast<std::uint32_t>(i));
    }
    return out;
  }

 private:
  struct Slot {
    std::optional<T> value;
    std::uint32_t generation{1};
    bool retired{false};
  };

  static constexpr std::size_t kMaxSlots = std::numeric_limits<std::uint32_t>::max() - 1;

  std::uint64_t compose(std::uint32_t generation, std::uint32_t index) const noexcept {
    return (static_cast<std::uint64_t>(tag_) << 48) | (static_cast<std::uint64_t>(generation) << 32) |
           (static_cast<std::uint64_t>(index) + 1u);
  }

  Slot* slot_for(std::uint64_t handle) noexcept {
    if (static_cast<std::uint16_t>(handle >> 48) != tag_) return nullptr;
    const std::uint32_t low = static_cast<std::uint32_t>(handle & 0xffffffffu);
    const std::uint32_t generation = static_cast<std::uint32_t>((handle >> 32) & 0xffffu);
    if (low == 0 || generation == 0) return nullptr;
    const std::size_t index = static_cast<std::size_t>(low) - 1u;
    if (index >= slots_.size()) return nullptr;
    Slot& slot = slots_[index];
    if (!slot.value.has_value() || slot.generation != generation) return nullptr;
    return &slot;
  }

  void retire_or_recycle(Slot& slot, std::uint32_t index) {
    slot.value.reset();
    --live_;
    if (slot.generation >= kMaxGeneration) {
      slot.retired = true;  // the next bump would wrap; this slot is never handed out again
    } else {
      ++slot.generation;
      free_.push_back(index);
    }
  }

  std::vector<Slot> slots_;
  std::vector<std::uint32_t> free_;
  std::size_t live_{0};
  std::uint16_t tag_{0};
  std::uint32_t first_generation_{1};
};

}  // namespace zethus::backend
