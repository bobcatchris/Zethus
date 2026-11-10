// The host reference's thread pool when a piece of the work throws.
//
// CONV and CONV_TRANSPOSE split their output positions over several threads (parallel_pieces in host_ops.cpp) once the work is large. A piece
// allocates scratch vectors, so a std::bad_alloc can leave its body. An exception leaving a std::thread function is std::terminate, and one that
// leaves the calling thread's own share while the pool is still joinable is too; the serial path, for a small operation, simply lets it through. This
// test holds the two paths to one contract: the exception reaches the caller of host_op_run, every thread has been joined, and the next call gives
// the same answer as one before it.
//
// How the failure is made without a seam in a product file: this executable replaces the global operator new (and the matching deletes) and, while a
// test has it armed, fails ONE allocation whose size is exactly the scratch vector of a piece (taps * 8 bytes: the window and the window_tap of
// run_conv), after letting one through. The shapes below use a kernel of 1 x 7 x 11 = 77 taps, so the size is 616 bytes, which nothing else in the
// operation allocates (the weight, the input, the bias and the row vector are other sizes, the test checks that the injection fired once). Which
// thread takes the failure does not matter: the main thread's share and a worker's end the same way before the pool catches it.
//
// CPU only, no plugin, no lease. With one hardware thread there is no pool: the parallel case is skipped and says so.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/backend/host_ops.hpp"
#include "zethus/backend/ops.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::backend;

namespace {

// The injection. g_fail_size == 0 is disarmed. The (g_let_through + 1)th allocation of exactly g_fail_size bytes throws std::bad_alloc, once.
std::atomic<std::size_t> g_fail_size{0};
std::atomic<int> g_let_through{0};
std::atomic<int> g_matches{0};
std::atomic<int> g_fired{0};

void* allocate(std::size_t bytes) {
  const std::size_t target = g_fail_size.load(std::memory_order_relaxed);
  if (target != 0 && bytes == target) {
    if (g_matches.fetch_add(1) == g_let_through.load()) {
      g_fired.fetch_add(1);
      throw std::bad_alloc();
    }
  }
  if (void* p = std::malloc(bytes == 0 ? 1 : bytes)) return p;
  throw std::bad_alloc();
}

void arm(std::size_t bytes, int let_through) {
  g_matches = 0;
  g_fired = 0;
  g_let_through = let_through;
  g_fail_size = bytes;
}

void disarm() { g_fail_size = 0; }

constexpr std::size_t kTaps = 1 * 7 * 11;
constexpr std::size_t kScratchBytes = kTaps * sizeof(void*);  // the window of run_conv; window_tap (std::int64_t) is the same size

struct Shape {
  std::int64_t extent[3];
  std::int64_t cin, cout;
};

// 1 x 7 x 11 taps, stride 1, no padding, a bias, float32 throughout.
zethus_op_desc conv_desc(const Shape& s) {
  zethus_op_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.kind = ZETHUS_OP_CONV;
  d.flags = static_cast<std::uint32_t>(ZETHUS_CONV_BIAS);
  d.dtype = ZETHUS_DTYPE_F32;
  d.aux_dtype = ZETHUS_DTYPE_F32;
  d.channels_in = s.cin;
  d.channels_out = s.cout;
  d.groups = 1;
  const std::int64_t kernel[3] = {1, 7, 11};
  for (int a = 0; a < 3; ++a) {
    d.extent[a] = s.extent[a];
    d.kernel[a] = kernel[a];
    d.stride[a] = 1;
    d.dilation[a] = 1;
    d.pad_before[a] = 0;
    d.pad_after[a] = 0;
  }
  return d;
}

// Large enough for the pool: 280 output positions x 32 x 77 x 32 = 22.1 million multiply-adds, over parallel_pieces's 2e7.
const Shape kParallel = {{1, 20, 30}, 32, 32};
// Small enough for the serial path: 16 output positions x 4 x 77 x 4 = 19.7 thousand.
const Shape kSerial = {{1, 10, 14}, 4, 4};

struct Run {
  bool threw{false};
  bool returned_ok{false};
  std::vector<std::vector<float>> buffers;  // every operand, in the order of op_buffers(), the written ones as the operation left them
  std::vector<bool> written;
};

// Runs the convolution once with the injection armed as given (fail_size 0 = disarmed). The operands are filled the same way every time.
Run run_conv(const Shape& shape, std::size_t fail_size, int let_through) {
  const zethus_op_desc d = conv_desc(shape);
  const auto p = validate_op_desc(&d);
  ZT_REQUIRE_OK(p);
  const auto buffers = op_buffers(p.value());
  ZT_REQUIRE_OK(buffers);

  Run run;
  OpOperands operands;
  operands.count = buffers.value().size();
  for (std::size_t i = 0; i < buffers.value().size(); ++i) {
    const OpBuffer& b = buffers.value()[i];
    ZT_REQUIRE(b.type == DType::F32);
    std::vector<float> data(static_cast<std::size_t>(b.elements));
    for (std::size_t k = 0; k < data.size(); ++k) data[k] = static_cast<float>(static_cast<int>((k * 37 + i * 11) % 101) - 50) / 64.0f;
    run.buffers.push_back(std::move(data));
    run.written.push_back(b.written);
  }
  for (std::size_t i = 0; i < run.buffers.size(); ++i) operands.ptr[i] = run.buffers[i].data();

  if (fail_size != 0) arm(fail_size, let_through);
  try {
    const Status st = host_op_run(p.value(), operands);
    run.returned_ok = st.ok();
  } catch (const std::bad_alloc&) {
    run.threw = true;
  }
  disarm();
  return run;
}

bool same_outputs(const Run& a, const Run& b) {
  if (a.buffers.size() != b.buffers.size()) return false;
  for (std::size_t i = 0; i < a.buffers.size(); ++i) {
    if (!a.written[i]) continue;
    if (a.buffers[i].size() != b.buffers[i].size()) return false;
    if (std::memcmp(a.buffers[i].data(), b.buffers[i].data(), a.buffers[i].size() * sizeof(float)) != 0) return false;
  }
  return true;
}

}  // namespace

void* operator new(std::size_t bytes) { return allocate(bytes); }
void* operator new[](std::size_t bytes) { return allocate(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// The control: a small operation takes the serial path, where a failing scratch vector has always reached the caller. It passes before and after
// the change, and says the size the other case injects is the right one (the injection fires in a body).
ZT_TEST(host_ops_parallel_throw, a_failing_scratch_vector_in_the_serial_path_reaches_the_caller) {
  const Run clean = run_conv(kSerial, 0, 0);
  ZT_REQUIRE(clean.returned_ok);
  const Run failed = run_conv(kSerial, kScratchBytes, 1);
  ZT_CHECK_EQ(g_fired.load(), 1);  // zero here means the body no longer allocates taps * 8 bytes and the shapes need rethinking
  ZT_CHECK(failed.threw);
  const Run again = run_conv(kSerial, 0, 0);
  ZT_REQUIRE(again.returned_ok);
  ZT_CHECK(same_outputs(clean, again));
}

// The case: the same failure in the pool. Before the change this is std::terminate (the test process ends, ctest reports it as failed); after, the
// exception reaches the caller, every thread has been joined, and the next run is the run before.
ZT_TEST(host_ops_parallel_throw, a_failing_scratch_vector_in_a_piece_of_the_pool_reaches_the_caller_and_leaves_the_process_usable) {
  if (std::thread::hardware_concurrency() < 2) ZT_SKIP("one hardware thread: parallel_pieces runs the body on the calling thread, there is no pool");
  const Run clean = run_conv(kParallel, 0, 0);
  ZT_REQUIRE(clean.returned_ok);
  const Run failed = run_conv(kParallel, kScratchBytes, 1);
  ZT_CHECK_EQ(g_fired.load(), 1);  // exactly one injection, so the exception below is the one this test made
  ZT_CHECK(failed.threw);
  const Run again = run_conv(kParallel, 0, 0);
  ZT_REQUIRE(again.returned_ok);
  ZT_CHECK(same_outputs(clean, again));
}
