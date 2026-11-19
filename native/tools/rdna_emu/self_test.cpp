// Checks of the emulator itself (native/tools/rdna_emu): the fiber scheduler, the barrier, the cross-lane instructions and the two matrix-core
// layouts, on small kernels whose answer is written down here. Built twice by run_attn_emu.py --self-test, with EMU_GFX=11 and EMU_GFX=12.
//
// The matrix-core cases use the lane <-> element maps the emulator documents; they check that the plumbing delivers each lane's operands to the
// right place and nothing else. Whether the maps are the hardware's is established by the manuals (and by CK and rocWMMA, which this was read
// against) and, in the end, by the card; nothing in this file can show it.
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <vector>

#include "hip/hip_runtime.h"

namespace {

int failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      ++failures;                                                         \
    }                                                                     \
  } while (0)

std::uint16_t bf16_bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<std::uint16_t>(u >> 16);   // the test values are exactly representable
}

__bf16 as_bf16(float f) {
  const std::uint16_t b = bf16_bits(f);
  __bf16 r;
  std::memcpy(&r, &b, 2);
  return r;
}

// An exact reference product over a 16 x 16 x 16 problem with small integer entries.
struct Mats {
  float a[16][16], b[16][16], c[16][16];
};

Mats make_mats() {
  Mats m{};
  for (int i = 0; i < 16; ++i) {
    for (int k = 0; k < 16; ++k) {
      m.a[i][k] = static_cast<float>((i * 7 + k * 3) % 11 - 5);
      m.b[k][i] = static_cast<float>((k * 5 + i * 2) % 13 - 6);
      m.c[i][k] = static_cast<float>(i - k);
    }
  }
  return m;
}

void test_wmma() {
  const Mats m = make_mats();
  float want[16][16];
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < 16; ++c) {
      double s = m.c[r][c];
      for (int k = 0; k < 16; ++k) s += static_cast<double>(m.a[r][k]) * m.b[k][c];
      want[r][c] = static_cast<float>(s);
    }
  float got[16][16];
  std::memset(got, 0, sizeof got);
  rdna_emu::launch("wmma", dim3(1), dim3(32), 0, [&] {
    const int lane = static_cast<int>(threadIdx.x), n = lane % 16, half = lane / 16;
#if EMU_GFX == 11
    rdna_emu::Bf16x a, b;
    for (int k = 0; k < 16; ++k) {
      a[k] = as_bf16(m.a[n][k]);       // lane n < 16: row n of A, repeated in lanes 16..31
      b[k] = as_bf16(m.b[k][n]);       // column n of B
    }
    rdna_emu::F8 c;
    for (int i = 0; i < 8; ++i) c[i] = m.c[2 * i + half][n];
    const rdna_emu::F8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
    for (int i = 0; i < 8; ++i) got[2 * i + half][n] = d[i];
#else
    rdna_emu::Bf8 a, b;
    for (int j = 0; j < 8; ++j) {
      a[j] = as_bf16(m.a[n][8 * half + j]);   // row n, K = 8 * half + j
      b[j] = as_bf16(m.b[8 * half + j][n]);   // column n, K = 8 * half + j
    }
    rdna_emu::F8 c;
    for (int i = 0; i < 8; ++i) c[i] = m.c[i + 8 * half][n];
    const rdna_emu::F8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    for (int i = 0; i < 8; ++i) got[i + 8 * half][n] = d[i];
#endif
  });
  int wrong = 0;
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < 16; ++c) wrong += got[r][c] != want[r][c];
  CHECK(wrong == 0);
}

void test_cross_lane() {
  int swapped[32], mirrored[32], first[32], up[32], sh[32];
  unsigned long long ball[32];
  rdna_emu::launch("cross", dim3(1), dim3(32), 0, [&] {
    const int lane = static_cast<int>(threadIdx.x);
    swapped[lane] = static_cast<int>(__builtin_amdgcn_permlanex16(1000u + lane, 1000u + lane, 0x76543210u, 0xFEDCBA98u, false, false));
    mirrored[lane] = static_cast<int>(__builtin_amdgcn_permlanex16(0u, 1000u + lane, 0x01234567u, 0x89ABCDEFu, false, false));
    first[lane] = __builtin_amdgcn_readfirstlane(lane + 50);
    up[lane] = __shfl_up(lane, 3, 32);
    sh[lane] = __shfl(lane * 2, 31, 32);
    ball[lane] = __ballot(lane % 3 == 0);
  });
  for (int l = 0; l < 32; ++l) {
    CHECK(swapped[l] == 1000 + (l ^ 16));                    // lane j of the other row
    {
      // the selector nibbles are 7,6,...,0 for lanes 0..7 and 15,14,...,8 for lanes 8..15 (each group of eight is read mirrored)
      const int j = l % 16, pick = j < 8 ? 7 - j : 23 - j;
      CHECK(mirrored[l] == 1000 + ((1 - l / 16) * 16 + pick));
    }
    CHECK(first[l] == 50);
    CHECK(up[l] == (l >= 3 ? l - 3 : l));
    CHECK(sh[l] == 62);
    unsigned long long want = 0;
    for (int i = 0; i < 32; ++i)
      if (i % 3 == 0) want |= 1ull << i;
    CHECK(ball[l] == want);
  }
  CHECK(__builtin_amdgcn_perm(0x03020100u, 0x07060504u, 0x07060302u) == 0x03020706u);   // bytes {src0:src1}[7,6,3,2]... = see the manual's order
}

void test_barrier_and_lds() {
  std::vector<int> seen(256, -1);
  rdna_emu::launch("barrier", dim3(2), dim3(256), 1024, [&] {
    std::uint8_t* smem = rdna_emu::dynamic_smem();
    int* words = reinterpret_cast<int*>(smem);
    const int t = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0 && t == 0) {
      // the LDS starts poisoned
      std::uint32_t w;
      std::memcpy(&w, smem + 4, 4);
      CHECK(w == 0xFFFFFFFFu);
    }
    if (t < 64) words[t] = t * 3 + static_cast<int>(blockIdx.x);
    __syncthreads();
    // a thread of another wave reads what wave 0..1 wrote
    if (blockIdx.x == 1) seen[static_cast<std::size_t>(t)] = words[255 - t < 64 ? 255 - t : t % 64];
    __syncthreads();
    if (t == 0) words[0] = 7;
    __syncthreads();
    CHECK(words[0] == 7);
  });
  for (int t = 0; t < 256; ++t) {
    const int idx = 255 - t < 64 ? 255 - t : t % 64;
    CHECK(seen[static_cast<std::size_t>(t)] == idx * 3 + 1);
  }
}

// Threads that exit before a barrier count as arrived; a wave collective in a wave that lost a lane aborts. Both run in a child so the abort can be seen.
int run_child(void (*fn)()) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    std::freopen("/dev/null", "w", stderr);
    fn();
    std::_Exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return status;
}

void early_exit_ok() {
  int count = 0;
  rdna_emu::launch("early_exit", dim3(1), dim3(64), 0, [&] {
    if (threadIdx.x >= 40) return;   // the second wave loses 24 lanes
    __syncthreads();
    ++count;
  });
  if (count != 40) std::_Exit(3);
}

void collective_after_exit_aborts() {
  rdna_emu::launch("diverged", dim3(1), dim3(32), 0, [&] {
    if (threadIdx.x == 5) return;
    (void)__ballot(1);
  });
}

void unreplicated_operands_abort() {
#if EMU_GFX == 11
  rdna_emu::launch("unreplicated", dim3(1), dim3(32), 0, [&] {
    rdna_emu::Bf16x a, b;
    for (int k = 0; k < 16; ++k) {
      a[k] = as_bf16(static_cast<float>(threadIdx.x));   // lanes 16..31 differ from lanes 0..15
      b[k] = as_bf16(1.0f);
    }
    rdna_emu::F8 c{};
    (void)__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
  });
#else
  std::_Exit(rdna_emu::kExitEmulatorError);   // gfx12 has no replication rule; the case exits with the emulator's code by construction so the check below is uniform
#endif
}

void deadlock_aborts() {
  rdna_emu::launch("deadlock", dim3(1), dim3(64), 0, [&] {
    if (threadIdx.x < 32) (void)__ballot(1);   // wave 0 waits for a collective all of its lanes make: fine
    else if (threadIdx.x == 40) __syncthreads();   // one thread of wave 1 waits at a barrier the others never reach
    else (void)__ballot(1);                  // ... and the rest of wave 1 waits for a lane that is stuck in the barrier
  });
}

}  // namespace

int main() {
  std::printf("rdna_emu self test, EMU_GFX=%d\n", EMU_GFX);
  test_wmma();
  test_cross_lane();
  test_barrier_and_lds();
  {
    const int st = run_child(early_exit_ok);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  }
  {
    const int st = run_child(collective_after_exit_aborts);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == rdna_emu::kExitEmulatorError);
  }
  {
    const int st = run_child(unreplicated_operands_abort);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == rdna_emu::kExitEmulatorError);
  }
  {
    const int st = run_child(deadlock_aborts);
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == rdna_emu::kExitEmulatorError);
  }
  std::printf("%s (%d failure%s)\n", failures == 0 ? "OK" : "FAILED", failures, failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
