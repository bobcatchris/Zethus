// A wave32 SIMT emulator for the part of an AMD GPU the attention kernels use, so that the kernels' own source can be run, on a CPU, without a GPU.
//
// Why it exists
//   The Radeon RX 9070 XT (gfx1201, RDNA4) lane has no card to run on while another process holds it. The two attention kernels (dense flash and
//   Veda) are hand-written for RDNA3's matrix cores, whose fragment layout is not RDNA4's, and a kernel whose operand layout is wrong still compiles
//   and still produces numbers. This emulator runs the kernel source unchanged (clang compiles it for the host; the AMD builtins and the HIP
//   surface are the ones defined here) so the layout, the masking, the barriers and the arithmetic can be checked against the project's host
//   reference before a card exists. It is not a performance model and it says nothing about register allocation, scheduling or LDS bank conflicts;
//   those need the code object (disassembly) and, in the end, the card.
//
// What it models
//   * A block is run as one cooperative fiber per thread (ucontext), on one host thread, so execution is deterministic. A fiber runs until it
//     reaches something that needs other lanes: a wave collective (a matrix-core instruction, permlanex16, ballot, shfl, readfirstlane) or a
//     block barrier (__syncthreads). A wave collective completes when all 32 lanes of the wave have arrived; a barrier when every thread of the
//     block has arrived or exited. A collective in a wave that has lanes that already exited is an error (on hardware that is a divergent
//     matrix-core instruction: undefined), and so is a barrier that can never complete (the deadlock is reported with where each lane waits).
//   * The matrix core, for the two layouts that differ. The lane <-> element maps are the architecture manuals' (and CK's, rocWMMA's) ones:
//       gfx11 (RDNA3), v_wmma_f32_16x16x16_bf16, wave32: each of the 32 lanes passes 16 bf16 of A and of B; the data of lanes 16..31 must be a
//         copy of lanes 0..15's (the emulator requires it: a kernel that lets them differ fails); lane l < 16 holds row l of A (all 16 K) and
//         column l of B; the 8 accumulator values of lane l are column l % 16, rows 2 * i + l / 16.
//       gfx12 (RDNA4), same instruction, wave32: 8 bf16 of A and of B per lane; lane l holds row (column) l % 16 and K = 8 * (l / 16) .. +7; the 8
//         accumulator values of lane l are column l % 16, rows i + 8 * (l / 16).
//     Each result element is the exact sum of the 16 products and the accumulator input, rounded once to float32. The hardware does not round
//     exactly like that (its summation order and intermediate rounding are not published), so agreement with a reference is judged by tolerance
//     and not by bits.
//   * permlanex16, v_perm_b32 (byte select), ballot, shfl, shfl_up, readfirstlane, exp2 (std::exp2f, the hardware's is a ~1 ulp approximation),
//     the round-to-nearest float operations, and block-shared memory. The dynamic shared memory (the "extern __shared__" array) is poisoned with
//     0xFF at the start of every block (a NaN as bf16 and as float32), so a kernel that reads LDS it never wrote shows up as NaN.
//
// What it does not model
//   Memory ordering between waves beyond the barriers (fibers never run concurrently, so a missing barrier whose hazard is a write after a read goes
//   unseen; the kernels here keep the barrier structure of kernels that run correctly on hardware), the SIMD scheduler, caches, LDS banks, the
//   register file, denormal flushing, or any instruction the attention kernels do not use.
#pragma once

#include <sys/mman.h>
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#ifndef EMU_GFX
#error "EMU_GFX must be 11 (the RDNA3 matrix-core layout) or 12 (RDNA4)"
#endif
#if EMU_GFX != 11 && EMU_GFX != 12
#error "EMU_GFX must be 11 or 12"
#endif

namespace rdna_emu {

inline constexpr int kWaveSize = 32;
inline constexpr std::size_t kFiberStackBytes = 512 * 1024;
inline constexpr std::size_t kMaxSharedBytes = 65536;   // the most dynamic LDS a workgroup may ask for on gfx11 and gfx12
inline constexpr int kExitEmulatorError = 86;           // the process exit code of a kernel the emulator refused (no core dump, so the case is quick)

struct Dim3 {
  unsigned x{1}, y{1}, z{1};
  Dim3() = default;
  Dim3(unsigned x_, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

enum class Wait : std::uint8_t { None, Wave, Block };

struct Fiber {
  ucontext_t ctx{};
  std::uint8_t* stack{nullptr};
  bool done{false};
  bool ready{true};
  Wait wait{Wait::None};
  int lane{0}, wave{0};
  unsigned seq{0};   // wave collectives this lane has entered: its parity picks the exchange buffer
  Dim3 tid;
  const char* where{""};
};

struct Wave {
  int first{0};      // index of lane 0 in the block's fibers
  int arrived{0};
  int exited{0};
  alignas(64) std::uint8_t buf[2][kWaveSize][128];
};

struct Stats {
  std::uint64_t blocks{0}, wave_collectives{0}, barriers{0}, wmma{0}, fiber_switches{0};
};

struct State {
  Dim3 grid, block, bid;
  std::vector<Fiber> fibers;
  std::vector<Wave> waves;
  std::vector<std::uint8_t*> stacks;
  int n_done{0};
  int bar_arrived{0};
  Fiber* cur{nullptr};
  ucontext_t sched{};
  std::function<void()> body;
  alignas(64) std::uint8_t smem[kMaxSharedBytes];
  std::size_t smem_bytes{0};
  const char* kernel{""};
  Stats stats;
};

inline State& state() {
  static State s;
  return s;
}

[[noreturn]] inline void fatal(const char* fmt, ...) {
  State& g = state();
  std::fprintf(stderr, "rdna_emu: ERROR in %s block (%u,%u,%u)", g.kernel, g.bid.x, g.bid.y, g.bid.z);
  if (g.cur != nullptr) std::fprintf(stderr, " thread %d (wave %d lane %d)", g.cur->wave * kWaveSize + g.cur->lane, g.cur->wave, g.cur->lane);
  std::fprintf(stderr, ": ");
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
  std::_Exit(kExitEmulatorError);
}

inline std::uint8_t* dynamic_smem() { return state().smem; }

// ---------------------------------------------------------------------------------------------------------------- scheduling
inline void release_barrier_if_complete() {
  State& g = state();
  if (g.bar_arrived > 0 && g.bar_arrived + g.n_done == static_cast<int>(g.fibers.size())) {
    g.bar_arrived = 0;
    ++g.stats.barriers;
    for (Fiber& f : g.fibers) {
      if (f.wait == Wait::Block) {
        f.wait = Wait::None;
        f.ready = true;
      }
    }
  }
}

inline void block_cur(Wait why, const char* where) {
  State& g = state();
  Fiber* f = g.cur;
  f->wait = why;
  f->ready = false;
  f->where = where;
  ++g.stats.fiber_switches;
  swapcontext(&f->ctx, &g.sched);
}

inline void syncthreads() {
  State& g = state();
  ++g.bar_arrived;
  if (g.bar_arrived + g.n_done == static_cast<int>(g.fibers.size())) {
    // the last thread to arrive: everybody else is waiting at the barrier (or has exited)
    g.bar_arrived = 0;
    ++g.stats.barriers;
    for (Fiber& f : g.fibers) {
      if (f.wait == Wait::Block) {
        f.wait = Wait::None;
        f.ready = true;
      }
    }
    return;
  }
  block_cur(Wait::Block, "__syncthreads");
}

inline void wave_sync(const char* what) {
  State& g = state();
  Fiber* f = g.cur;
  Wave& w = g.waves[static_cast<std::size_t>(f->wave)];
  if (w.exited != 0) fatal("%s with %d lane(s) of its wave already exited (a matrix-core or cross-lane instruction needs the whole wave)", what, w.exited);
  if (++w.arrived == kWaveSize) {
    w.arrived = 0;
    for (int l = 0; l < kWaveSize; ++l) {
      Fiber& o = g.fibers[static_cast<std::size_t>(w.first + l)];
      if (&o != f) {
        o.wait = Wait::None;
        o.ready = true;
      }
    }
    return;
  }
  block_cur(Wait::Wave, what);
}

// Every lane deposits `bytes` (at most 128) of its own, waits for the rest of the wave, and `fn(slots, lane)` computes what this lane gets back from
// all 32 deposits. Two buffers alternate, so a lane that is already in the next collective cannot overwrite what a slower lane is still reading.
template <class Fn>
inline auto wave_collect(const char* what, const void* in, std::size_t bytes, Fn&& fn) {
  State& g = state();
  Fiber* f = g.cur;
  Wave& w = g.waves[static_cast<std::size_t>(f->wave)];
  std::uint8_t(*slots)[128] = w.buf[f->seq & 1u];
  std::memcpy(slots[f->lane], in, bytes);
  ++f->seq;
  ++g.stats.wave_collectives;
  wave_sync(what);
  return fn(static_cast<const std::uint8_t(*)[128]>(slots), f->lane);
}

inline void fiber_main() {
  State& g = state();
  Fiber* f = g.cur;
  g.body();
  f->done = true;
  ++g.n_done;
  ++g.waves[static_cast<std::size_t>(f->wave)].exited;
  // a thread that has exited counts as arrived at the barriers still ahead
  release_barrier_if_complete();
  ++g.stats.fiber_switches;
  swapcontext(&f->ctx, &g.sched);
  std::abort();   // a finished fiber is never resumed
}

[[noreturn]] inline void report_deadlock() {
  State& g = state();
  std::fprintf(stderr, "rdna_emu: DEADLOCK in %s block (%u,%u,%u): no thread can run and %d of %zu have not finished\n", g.kernel, g.bid.x, g.bid.y,
               g.bid.z, static_cast<int>(g.fibers.size()) - g.n_done, g.fibers.size());
  for (std::size_t wv = 0; wv < g.waves.size(); ++wv) {
    int waiting = 0, finished = 0;
    const char* where = "";
    for (int l = 0; l < kWaveSize; ++l) {
      const Fiber& f = g.fibers[static_cast<std::size_t>(g.waves[wv].first + l)];
      if (f.done) ++finished;
      else if (f.wait != Wait::None) {
        ++waiting;
        where = f.where;
      }
    }
    std::fprintf(stderr, "  wave %zu: %d lanes waiting at '%s', %d finished\n", wv, waiting, where, finished);
  }
  std::fflush(stderr);
  std::_Exit(kExitEmulatorError);
}

inline void run_block(const std::function<void()>& body) {
  State& g = state();
  const int n = static_cast<int>(g.block.x * g.block.y * g.block.z);
  if (n % kWaveSize != 0 || n == 0) fatal("a block of %d threads is not a whole number of waves", n);
  g.body = body;
  g.fibers.assign(static_cast<std::size_t>(n), Fiber{});
  g.waves.assign(static_cast<std::size_t>(n / kWaveSize), Wave{});
  while (g.stacks.size() < static_cast<std::size_t>(n)) {
    void* mem = mmap(nullptr, kFiberStackBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_STACK, -1, 0);
    if (mem == MAP_FAILED) fatal("cannot allocate a fiber stack");
    g.stacks.push_back(static_cast<std::uint8_t*>(mem));
  }
  g.n_done = 0;
  g.bar_arrived = 0;
  for (int i = 0; i < n; ++i) {
    Fiber& f = g.fibers[static_cast<std::size_t>(i)];
    f.lane = i % kWaveSize;
    f.wave = i / kWaveSize;
    f.tid = Dim3(static_cast<unsigned>(i % static_cast<int>(g.block.x)), static_cast<unsigned>((i / static_cast<int>(g.block.x)) % static_cast<int>(g.block.y)),
                 static_cast<unsigned>(i / static_cast<int>(g.block.x * g.block.y)));
    f.stack = g.stacks[static_cast<std::size_t>(i)];
    getcontext(&f.ctx);
    f.ctx.uc_stack.ss_sp = f.stack;
    f.ctx.uc_stack.ss_size = kFiberStackBytes;
    f.ctx.uc_link = &g.sched;
    makecontext(&f.ctx, reinterpret_cast<void (*)()>(&fiber_main), 0);
  }
  for (std::size_t wv = 0; wv < g.waves.size(); ++wv) g.waves[wv].first = static_cast<int>(wv) * kWaveSize;
  std::memset(g.smem, 0xFF, sizeof g.smem);   // poison: NaN as bf16 and as float32
  ++g.stats.blocks;
  for (;;) {
    bool ran = false;
    for (Fiber& f : g.fibers) {
      if (f.done || !f.ready) continue;
      g.cur = &f;
      ran = true;
      ++g.stats.fiber_switches;
      swapcontext(&g.sched, &f.ctx);
    }
    g.cur = nullptr;
    if (g.n_done == n) break;
    if (!ran) report_deadlock();
  }
}

// Runs `body` for every thread of every block of the grid. `only` (optional) selects the blocks to run, by their x index (the attention kernels' grids
// are one-dimensional apart from the batch y).
inline void launch(const char* kernel, Dim3 grid, Dim3 block, std::size_t shared_bytes, const std::function<void()>& body,
                   const std::function<bool(const Dim3&)>& only = {}) {
  State& g = state();
  if (shared_bytes > kMaxSharedBytes) std::abort();
  g.kernel = kernel;
  g.grid = grid;
  g.block = block;
  g.smem_bytes = shared_bytes;
  for (unsigned z = 0; z < grid.z; ++z) {
    for (unsigned y = 0; y < grid.y; ++y) {
      for (unsigned x = 0; x < grid.x; ++x) {
        g.bid = Dim3(x, y, z);
        if (only && !only(g.bid)) continue;
        run_block(body);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------- the matrix core
using F8 = float __attribute__((ext_vector_type(8)));
using Bf8 = __bf16 __attribute__((ext_vector_type(8)));
using Bf16x = __bf16 __attribute__((ext_vector_type(16)));

inline double bf16_value(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return static_cast<double>(f);
}

// gfx11: 16 bf16 of A and of B per lane (lanes 16..31 repeat lanes 0..15), 8 accumulator values per lane at rows 2 * i + lane / 16.
inline F8 wmma_bf16_gfx11(Bf16x a, Bf16x b, F8 c) {
  struct Pack {
    std::uint16_t a[16], b[16];
    float c[8];
  } p;
  static_assert(sizeof(Pack) == 96, "one lane's operands");
  std::memcpy(p.a, &a, 32);
  std::memcpy(p.b, &b, 32);
  std::memcpy(p.c, &c, 32);
  return wave_collect("a gfx11 matrix-core instruction", &p, sizeof p, [&](const std::uint8_t(*slots)[128], int lane) {
    auto at = [&](int l) -> const Pack& { return *reinterpret_cast<const Pack*>(slots[l]); };
    if (lane == 0) {
      ++state().stats.wmma;
      for (int l = 16; l < 32; ++l) {
        if (std::memcmp(at(l).a, at(l - 16).a, 32) != 0 || std::memcmp(at(l).b, at(l - 16).b, 32) != 0) {
          fatal("the matrix-core operands of lane %d differ from lane %d's: gfx11 needs both lane halves to carry the same A and B", l, l - 16);
        }
      }
    }
    F8 d;
    const int half = lane / 16, col = lane % 16;
    for (int i = 0; i < 8; ++i) {
      const int row = 2 * i + half;
      double acc = static_cast<double>(at(lane).c[i]);
      for (int k = 0; k < 16; ++k) acc += bf16_value(at(row).a[k]) * bf16_value(at(col).b[k]);
      d[i] = static_cast<float>(acc);
    }
    return d;
  });
}

// gfx12: 8 bf16 of A and of B per lane (lane l: row/column l % 16, K = 8 * (l / 16) .. +7), 8 accumulator values per lane at rows i + 8 * (lane / 16).
inline F8 wmma_bf16_gfx12(Bf8 a, Bf8 b, F8 c) {
  struct Pack {
    std::uint16_t a[8], b[8];
    float c[8];
  } p;
  static_assert(sizeof(Pack) == 64, "one lane's operands");
  std::memcpy(p.a, &a, 16);
  std::memcpy(p.b, &b, 16);
  std::memcpy(p.c, &c, 32);
  return wave_collect("a gfx12 matrix-core instruction", &p, sizeof p, [&](const std::uint8_t(*slots)[128], int lane) {
    auto at = [&](int l) -> const Pack& { return *reinterpret_cast<const Pack*>(slots[l]); };
    if (lane == 0) ++state().stats.wmma;
    F8 d;
    const int half = lane / 16, col = lane % 16;
    for (int i = 0; i < 8; ++i) {
      const int row = i + 8 * half;
      double acc = static_cast<double>(at(lane).c[i]);
      for (int k = 0; k < 16; ++k) {
        const std::uint16_t av = at(row + 16 * (k / 8)).a[k % 8];
        const std::uint16_t bv = at(col + 16 * (k / 8)).b[k % 8];
        acc += bf16_value(av) * bf16_value(bv);
      }
      d[i] = static_cast<float>(acc);
    }
    return d;
  });
}

// ---------------------------------------------------------------------------------------------------------------- cross-lane instructions
// v_permlanex16_b32: lane j of a row of 16 reads lane sel(j) of the OTHER row; sel is nibble j of {sel_hi, sel_lo}.
inline std::uint32_t permlanex16(std::uint32_t /*old*/, std::uint32_t src, std::uint32_t sel_lo, std::uint32_t sel_hi, bool /*fi*/, bool /*bc*/) {
  return wave_collect("permlanex16", &src, 4, [&](const std::uint8_t(*slots)[128], int lane) {
    const int row = lane / 16, j = lane % 16;
    const std::uint64_t sel = (static_cast<std::uint64_t>(sel_hi) << 32) | sel_lo;
    const int pick = static_cast<int>((sel >> (4 * j)) & 0xFu);
    std::uint32_t v;
    std::memcpy(&v, slots[(1 - row) * 16 + pick], 4);
    return v;
  });
}

// v_perm_b32 / __builtin_amdgcn_perm(src0, src1, sel): result byte i is byte (sel byte i) of the eight bytes {src0 : src1} (src1 is bytes 0..3).
inline std::uint32_t perm(std::uint32_t src0, std::uint32_t src1, std::uint32_t sel) {
  const std::uint64_t v = (static_cast<std::uint64_t>(src0) << 32) | src1;
  std::uint32_t r = 0;
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t s = (sel >> (8 * i)) & 0xFFu;
    if (s > 7) fatal("v_perm_b32 selector byte 0x%02x: only the byte selects 0..7 are emulated", s);
    r |= static_cast<std::uint32_t>((v >> (8 * s)) & 0xFFu) << (8 * i);
  }
  return r;
}

inline unsigned long long ballot(int pred) {
  const std::int32_t p = pred != 0;
  return wave_collect("ballot", &p, 4, [&](const std::uint8_t(*slots)[128], int) {
    unsigned long long m = 0;
    for (int l = 0; l < kWaveSize; ++l) {
      std::int32_t v;
      std::memcpy(&v, slots[l], 4);
      if (v != 0) m |= 1ull << l;
    }
    return m;
  });
}

inline int shfl_up(int var, unsigned delta, int width = kWaveSize) {
  return wave_collect("shfl_up", &var, 4, [&](const std::uint8_t(*slots)[128], int lane) {
    const int seg = lane / width * width;
    const int src = lane - static_cast<int>(delta);
    int v;
    std::memcpy(&v, slots[src >= seg ? src : lane], 4);
    return v;
  });
}

inline int shfl(int var, int src_lane, int width = kWaveSize) {
  return wave_collect("shfl", &var, 4, [&](const std::uint8_t(*slots)[128], int lane) {
    const int seg = lane / width * width;
    int v;
    std::memcpy(&v, slots[seg + (src_lane % width)], 4);
    return v;
  });
}

inline int readfirstlane(int var) {
  return wave_collect("readfirstlane", &var, 4, [&](const std::uint8_t(*slots)[128], int) {
    int v;
    std::memcpy(&v, slots[0], 4);
    return v;
  });
}

inline float exp2_approx(float x) { return std::exp2f(x); }

}  // namespace rdna_emu
