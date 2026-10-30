// The conformance cases of ABI 1.10, uploads that overlap the compute: context_mark, buffer_upload_async and context_fence_uploads, and the
// rules the plugin checks around them (the block above the function table in backend.h). They run against every plugin through the C
// ABI: the host-only mock on every build (where the copy is made at once, so only the rules can fail), and the HIP plugin on the card (where
// the copy runs on a second stream, so the data movement is tested too).
//
// The cases use ADD (F32) as "queued work that reads and writes buffers": x, a, y with y = x + a, exact for the values below, so the
// expected bytes are the same on every backend.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "gemm_conformance_cases.hpp"

namespace zethus::conformance {
namespace async_detail {

using host::BufferRef;

// A multiple of 0.25 per element, so the sum of two of them is exact in float32.
inline std::vector<float> ramp(std::size_t count, float base) {
  std::vector<float> v(count);
  for (std::size_t i = 0; i < count; ++i) v[i] = base + static_cast<float>(i % 251) * 0.25f;
  return v;
}

inline std::span<const std::byte> bytes_of(const std::vector<float>& v) { return std::as_bytes(std::span<const float>(v)); }

inline host::Buffer make_buffer(Fixture& f, std::uint64_t bytes) {
  auto b = f.ctx().allocate(bytes);
  ZT_REQUIRE_OK(b);
  return std::move(b).value();
}

// A synchronous upload: counts as a use of the buffer for the overwrite rule, so tests that go on to an asynchronous upload into
// the same buffer synchronize (or take a mark) first.
inline void put(Fixture& f, host::Buffer& b, const std::vector<float>& values) {
  ZT_REQUIRE_OK(f.ctx().upload(b, 0, bytes_of(values)));
}

inline std::vector<float> get(Fixture& f, host::Buffer& b, std::size_t count) {
  std::vector<float> v(count);
  ZT_REQUIRE_OK(f.ctx().download(b, 0, std::as_writable_bytes(std::span<float>(v))));
  return v;
}

inline Status add(Fixture& f, host::Buffer& x, host::Buffer& a, host::Buffer& y, std::int64_t count) {
  zethus_op_desc d = host::make_op_desc();
  d.kind = ZETHUS_OP_ADD;
  d.dtype = static_cast<zethus_dtype>(DType::F32);
  d.rows = 1;
  d.cols = count;
  const BufferRef refs[3] = {{&x, 0}, {&a, 0}, {&y, 0}};
  return f.ctx().op(d, refs);
}

inline std::vector<float> sum_of(const std::vector<float>& x, const std::vector<float>& a) {
  std::vector<float> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] + a[i];
  return y;
}

inline void expect_floats(const std::vector<float>& got, const std::vector<float>& want, const char* what) {
  if (got.size() != want.size()) {
    ::zt::record_failure(__FILE__, __LINE__, strf("%s: %zu values, expected %zu", what, got.size(), want.size()));
    return;
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      ::zt::record_failure(__FILE__, __LINE__, strf("%s: element %zu is %g, expected %g", what, i, static_cast<double>(got[i]),
                                                    static_cast<double>(want[i])));
      return;
    }
  }
}

// A 4 x 4 x 4 float32 product, for the GEMM entry point.
inline zethus_gemm_desc small_gemm() {
  zethus_gemm_desc d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = sizeof d;
  d.m = 4;
  d.n = 4;
  d.k = 4;
  d.batch = 1;
  d.a_type = ZETHUS_DTYPE_F32;
  d.b_type = ZETHUS_DTYPE_F32;
  d.c_type = ZETHUS_DTYPE_F32;
  d.compute_type = ZETHUS_DTYPE_F32;
  d.lda = 4;
  d.ldb = 4;
  d.ldc = 4;
  d.alpha = 1.0;
  d.beta = 0.0;
  return d;
}

}  // namespace async_detail

// =================================================================================================== static

inline void async_entries_are_in_the_table(Fixture& f) {
  const zethus_backend_api& api = f.plugin.api();
  ZT_CHECK(api.struct_size >= sizeof(zethus_backend_api));
  ZT_CHECK_EQ(api.abi_minor, static_cast<std::uint32_t>(ZETHUS_ABI_VERSION_MINOR));
  ZT_CHECK(api.context_mark != nullptr);
  ZT_CHECK(api.buffer_upload_async != nullptr);
  ZT_CHECK(api.context_fence_uploads != nullptr);
}

// ==================================================================================================== device

inline void async_marks_are_positive_and_increase(Fixture& f) {
  const zethus_backend_api& api = f.ctx().api();
  zethus_context* ctx = f.ctx().raw();
  std::uint64_t last = 0;
  for (int i = 0; i < 200; ++i) {  // past the 64 a plugin is required to remember
    const auto m = f.ctx().mark();
    ZT_REQUIRE_OK(m);
    ZT_CHECK(m.value() > last);
    last = m.value();
  }
  expect_status(ZC_CALL(api.context_mark(ctx, nullptr, err_)), kInvalidArg, "context_mark(null output)");
  std::uint64_t out = 77;
  expect_status(ZC_CALL(api.context_mark(nullptr, &out, err_)), kInvalidHandle, "context_mark(null context)");
  ZT_CHECK_EQ(out, std::uint64_t{0});  // the output is cleared before anything can fail
  expect_status(ZC_CALL(api.context_fence_uploads(nullptr, err_)), kInvalidHandle, "context_fence_uploads(null context)");
  // A fence with nothing queued is fine, on a context that never copied and on one that has.
  ZT_CHECK_OK(f.ctx().fence_uploads());
  ZT_CHECK_OK(f.ctx().fence_uploads());
}

inline void async_upload_lands_after_a_fence_or_a_synchronize(Fixture& f) {
  using namespace async_detail;
  constexpr std::size_t n = 4096;
  host::Buffer x = make_buffer(f, n * 4);
  host::Buffer a = make_buffer(f, n * 4);
  host::Buffer y = make_buffer(f, n * 4);
  const std::vector<float> va = ramp(n, 100.0f);
  put(f, a, va);

  // The fence: queued work after it sees the bytes.
  const std::vector<float> v1 = ramp(n, 1.0f);
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(v1), 0));
  ZT_REQUIRE_OK(f.ctx().fence_uploads());
  ZT_REQUIRE_OK(add(f, x, a, y, n));
  expect_floats(get(f, y, n), sum_of(v1, va), "after a fence");

  // The synchronize: the same. (The download above was a synchronization point, so x may be overwritten with mark 0.)
  const std::vector<float> v2 = ramp(n, 7.0f);
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(v2), 0));
  ZT_REQUIRE_OK(f.ctx().synchronize());
  ZT_REQUIRE_OK(add(f, x, a, y, n));
  expect_floats(get(f, y, n), sum_of(v2, va), "after a synchronize");

  // The source is read before the call returns: the host may scribble over it at once.
  std::vector<float> scratch = ramp(n, 33.0f);
  const std::vector<float> v3 = scratch;
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(scratch), 0));
  std::fill(scratch.begin(), scratch.end(), -1.0f);
  ZT_REQUIRE_OK(f.ctx().fence_uploads());
  ZT_REQUIRE_OK(add(f, x, a, y, n));
  expect_floats(get(f, y, n), sum_of(v3, va), "after the source was overwritten");
}

inline void async_upload_buffer_is_off_limits_until_fenced(Fixture& f) {
  using namespace async_detail;
  constexpr std::size_t n = 1024;
  host::Buffer x = make_buffer(f, n * 4);
  host::Buffer a = make_buffer(f, n * 4);
  host::Buffer y = make_buffer(f, n * 4);
  const std::vector<float> va = ramp(n, 100.0f);
  const std::vector<float> sentinel(n, -5.0f);
  put(f, a, va);
  put(f, y, sentinel);
  put(f, x, sentinel);
  ZT_REQUIRE_OK(f.ctx().synchronize());  // everything above is finished: the overwrite rule is not what this case is about

  const std::vector<float> v1 = ramp(n, 1.0f);
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(v1), 0));

  // An operation that reads x, one that writes it, a download, a synchronous upload: all refused, and each refusal queues nothing.
  ZT_CHECK_ERR(add(f, x, a, y, n), Errc::InvalidArgument);
  ZT_CHECK_ERR(add(f, a, a, x, n), Errc::InvalidArgument);
  {
    std::vector<float> sink(n);
    ZT_CHECK_ERR(f.ctx().download(x, 0, std::as_writable_bytes(std::span<float>(sink))), Errc::InvalidArgument);
  }
  ZT_CHECK_ERR(f.ctx().upload(x, 0, bytes_of(sentinel)), Errc::InvalidArgument);
  // The same for each of the three operands of a GEMM.
  {
    const zethus_gemm_desc g = small_gemm();
    host::Buffer b1 = make_buffer(f, 64);
    host::Buffer b2 = make_buffer(f, 64);
    ZT_CHECK_ERR_MSG(f.ctx().gemm(g, BufferRef{&x, 0}, BufferRef{&b1, 0}, BufferRef{&b2, 0}), Errc::InvalidArgument, "A is the destination");
    ZT_CHECK_ERR_MSG(f.ctx().gemm(g, BufferRef{&b1, 0}, BufferRef{&x, 0}, BufferRef{&b2, 0}), Errc::InvalidArgument, "B is the destination");
    ZT_CHECK_ERR_MSG(f.ctx().gemm(g, BufferRef{&b1, 0}, BufferRef{&b2, 0}, BufferRef{&x, 0}), Errc::InvalidArgument, "C is the destination");
  }
  // A refused call neither ran nor changed what was pending: y still holds the sentinel, and other buffers are not affected.
  {
    host::Buffer p = make_buffer(f, n * 4);
    host::Buffer q = make_buffer(f, n * 4);
    put(f, p, va);
    put(f, q, va);
    ZT_CHECK_OK(add(f, p, q, y, n));  // x being pending does not touch work on other buffers
    expect_floats(get(f, y, n), sum_of(va, va), "work on other buffers while x is pending");
    put(f, y, sentinel);
  }

  // The fence ends it.
  ZT_REQUIRE_OK(f.ctx().fence_uploads());
  ZT_REQUIRE_OK(add(f, x, a, y, n));
  expect_floats(get(f, y, n), sum_of(v1, va), "x after the fence");
}

inline void async_upload_does_not_overtake_work_that_uses_the_buffer(Fixture& f) {
  using namespace async_detail;
  constexpr std::size_t n = 2048;
  host::Buffer x = make_buffer(f, n * 4);
  host::Buffer a = make_buffer(f, n * 4);
  host::Buffer y = make_buffer(f, n * 4);
  const std::vector<float> vx = ramp(n, 1.0f);
  const std::vector<float> va = ramp(n, 100.0f);
  put(f, x, vx);
  put(f, a, va);
  put(f, y, std::vector<float>(n, 0.0f));
  ZT_REQUIRE_OK(f.ctx().synchronize());

  const auto before = f.ctx().mark();
  ZT_REQUIRE_OK(before);
  ZT_REQUIRE_OK(add(f, x, a, y, n));  // reads x and a, writes y
  const auto after = f.ctx().mark();
  ZT_REQUIRE_OK(after);

  const std::vector<float> vx2 = ramp(n, 9.0f);
  // x, a and y were used after `before` and after the last synchronization: no copy into them may be queued on that account.
  for (host::Buffer* used : {&x, &a, &y}) {
    ZT_CHECK_ERR(f.ctx().upload_async(*used, 0, bytes_of(vx2), 0), Errc::InvalidArgument);
    ZT_CHECK_ERR(f.ctx().upload_async(*used, 0, bytes_of(vx2), before.value()), Errc::InvalidArgument);
  }
  ZT_CHECK_ERR_MSG(f.ctx().upload_async(x, 0, bytes_of(vx2), 0), Errc::InvalidArgument, "overtake");
  // A mark never returned is a caller's bug.
  ZT_CHECK_ERR_MSG(f.ctx().upload_async(x, 0, bytes_of(vx2), after.value() + 1000), Errc::InvalidArgument, "never returned");
  // The mark taken after the work is the one that covers it.
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(vx2), after.value()));
  ZT_REQUIRE_OK(f.ctx().fence_uploads());
  // The earlier ADD saw the old x; the next one sees the new.
  {
    host::Buffer y2 = make_buffer(f, n * 4);
    ZT_REQUIRE_OK(add(f, x, a, y2, n));
    expect_floats(get(f, y, n), sum_of(vx, va), "the work queued before the copy");
    expect_floats(get(f, y2, n), sum_of(vx2, va), "the work queued after the copy");
  }

  // A synchronize ends every use: mark 0 asks for no wait and none is needed.
  ZT_REQUIRE_OK(f.ctx().synchronize());
  ZT_REQUIRE_OK(f.ctx().upload_async(y, 0, bytes_of(vx), 0));
  ZT_REQUIRE_OK(f.ctx().fence_uploads());

  // A mark the context has forgotten (more than 64 marks ago) earns no credit for the overwrite rule: a buffer used since the last
  // synchronization is refused with it, one nothing used is not.
  ZT_REQUIRE_OK(f.ctx().synchronize());
  const auto old_mark = f.ctx().mark();
  ZT_REQUIRE_OK(old_mark);
  for (int i = 0; i < 80; ++i) ZT_REQUIRE_OK(f.ctx().mark());
  host::Buffer z = make_buffer(f, n * 4);
  host::Buffer fresh = make_buffer(f, n * 4);
  ZT_REQUIRE_OK(add(f, x, a, z, n));
  ZT_CHECK_ERR(f.ctx().upload_async(z, 0, bytes_of(vx2), old_mark.value()), Errc::InvalidArgument);
  ZT_CHECK_OK(f.ctx().upload_async(fresh, 0, bytes_of(vx2), old_mark.value()));
  ZT_REQUIRE_OK(f.ctx().fence_uploads());
  ZT_REQUIRE_OK(f.ctx().synchronize());
}

inline void async_upload_arguments_and_handles(Fixture& f) {
  using namespace async_detail;
  const zethus_backend_api& api = f.ctx().api();
  zethus_context* ctx = f.ctx().raw();
  constexpr std::size_t n = 256;
  host::Buffer x = make_buffer(f, n * 4);
  host::Buffer a = make_buffer(f, n * 4);
  host::Buffer y = make_buffer(f, n * 4);
  const std::vector<float> vx = ramp(n, 1.0f);
  const std::vector<float> va = ramp(n, 100.0f);
  put(f, a, va);
  ZT_REQUIRE_OK(f.ctx().synchronize());

  // Extents: past the end, an offset past the end, an offset + size that wraps.
  ZT_CHECK_ERR(f.ctx().upload_async(x, 4, bytes_of(vx), 0), Errc::InvalidArgument);  // 4 + 1024 > 1024
  ZT_CHECK_ERR(f.ctx().upload_async(x, n * 4 + 4, std::span<const std::byte>(bytes_of(vx)).first(4), 0), Errc::InvalidArgument);
  expect_status(ZC_CALL(api.buffer_upload_async(ctx, x.raw(), ~std::uint64_t{0} - 3, vx.data(), 16, 0, err_)), kInvalidArg,
                "buffer_upload_async with an offset that wraps");
  expect_status(ZC_CALL(api.buffer_upload_async(ctx, x.raw(), 0, nullptr, 16, 0, err_)), kInvalidArg,
                "buffer_upload_async with a null source");
  // A refused call left nothing pending: x is usable at once.
  ZT_CHECK_OK(add(f, x, a, y, n));

  // Zero bytes is accepted, with a null source too, and leaves nothing pending.
  ZT_REQUIRE_OK(f.ctx().synchronize());
  expect_status(ZC_CALL(api.buffer_upload_async(ctx, x.raw(), 0, nullptr, 0, 0, err_)), kOk, "buffer_upload_async of zero bytes");
  ZT_CHECK_OK(add(f, x, a, y, n));
  ZT_REQUIRE_OK(f.ctx().synchronize());

  // Handles: zero, freed, from another context, a null context.
  expect_status(ZC_CALL(api.buffer_upload_async(ctx, 0, 0, vx.data(), 16, 0, err_)), kInvalidHandle, "buffer_upload_async on buffer 0");
  {
    host::Buffer doomed = make_buffer(f, 64);
    const zethus_buffer dead = doomed.raw();
    ZT_REQUIRE_OK(doomed.free());
    expect_status(ZC_CALL(api.buffer_upload_async(ctx, dead, 0, vx.data(), 16, 0, err_)), kInvalidHandle,
                  "buffer_upload_async on a freed buffer");
  }
  {
    auto other_ctx = f.plugin.create_context(0);
    ZT_REQUIRE_OK(other_ctx);
    auto foreign = other_ctx.value().allocate(64);
    ZT_REQUIRE_OK(foreign);
    expect_status(ZC_CALL(api.buffer_upload_async(ctx, foreign.value().raw(), 0, vx.data(), 16, 0, err_)), kInvalidHandle,
                  "buffer_upload_async on another context's buffer");
  }
  expect_status(ZC_CALL(api.buffer_upload_async(nullptr, x.raw(), 0, vx.data(), 16, 0, err_)), kInvalidHandle,
                "buffer_upload_async on a null context");
}

inline void async_upload_in_many_pieces_and_pieces_of_one_buffer(Fixture& f) {
  using namespace async_detail;
  // One call larger than any staging a plugin keeps (the HIP plugin's ring is 64 MiB), at an odd offset and with an odd size.
  {
    constexpr std::uint64_t offset = 7;
    constexpr std::uint64_t size = (std::uint64_t{72} << 20) + 12345;
    constexpr std::uint64_t total = offset + size + 64;
    host::Buffer big = make_buffer(f, total);
    std::vector<std::byte> pattern(size);
    for (std::uint64_t i = 0; i < size; ++i) pattern[i] = static_cast<std::byte>((i * 31 + 7) & 0xFF);
    const std::vector<std::byte> fill(total, std::byte{0x5A});
    ZT_REQUIRE_OK(f.ctx().upload(big, 0, fill));
    ZT_REQUIRE_OK(f.ctx().synchronize());
    ZT_REQUIRE_OK(f.ctx().upload_async(big, offset, pattern, 0));
    ZT_REQUIRE_OK(f.ctx().fence_uploads());
    std::vector<std::byte> back(total);
    ZT_REQUIRE_OK(f.ctx().download(big, 0, back));
    bool ok = true;
    std::uint64_t first_bad = 0;
    for (std::uint64_t i = 0; i < total && ok; ++i) {
      const std::byte want = (i < offset || i >= offset + size) ? std::byte{0x5A} : pattern[i - offset];
      if (back[i] != want) {
        ok = false;
        first_bad = i;
      }
    }
    if (!ok) ::zt::record_failure(__FILE__, __LINE__, strf("the big copy differs at byte %llu", static_cast<unsigned long long>(first_bad)));
  }

  // Many small copies into disjoint ranges of one buffer, then one fence.
  {
    constexpr std::size_t piece = 1000;  // floats; not a multiple of anything the staging uses
    constexpr std::size_t count = 120;
    host::Buffer many = make_buffer(f, piece * count * 4);
    std::vector<float> want;
    for (std::size_t i = 0; i < count; ++i) {
      const std::vector<float> v = ramp(piece, static_cast<float>(i));
      want.insert(want.end(), v.begin(), v.end());
      ZT_REQUIRE_OK(f.ctx().upload_async(many, i * piece * 4, bytes_of(v), 0));
    }
    ZT_REQUIRE_OK(f.ctx().fence_uploads());
    host::Buffer a = make_buffer(f, piece * count * 4);
    host::Buffer y = make_buffer(f, piece * count * 4);
    put(f, a, std::vector<float>(piece * count, 0.0f));
    ZT_REQUIRE_OK(add(f, many, a, y, static_cast<std::int64_t>(piece * count)));
    expect_floats(get(f, y, piece * count), want, "many small copies");
  }

  // Copies are ordered among themselves: of two that overlap, the later call wins.
  {
    constexpr std::size_t n = 512;
    host::Buffer x = make_buffer(f, n * 4);
    host::Buffer a = make_buffer(f, n * 4);
    host::Buffer y = make_buffer(f, n * 4);
    put(f, a, std::vector<float>(n, 0.0f));
    ZT_REQUIRE_OK(f.ctx().synchronize());
    const std::vector<float> first = ramp(n, 1.0f);
    const std::vector<float> second = ramp(n, 50.0f);
    ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(first), 0));
    ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(second), 0));
    ZT_REQUIRE_OK(f.ctx().fence_uploads());
    ZT_REQUIRE_OK(add(f, x, a, y, n));
    expect_floats(get(f, y, n), second, "overlapping copies");
  }
}

inline void async_free_and_destroy_with_copies_pending(Fixture& f) {
  using namespace async_detail;
  constexpr std::size_t n = 4096;
  const std::vector<float> v = ramp(n, 3.0f);
  {
    host::Buffer x = make_buffer(f, n * 4);
    host::Buffer a = make_buffer(f, n * 4);
    host::Buffer y = make_buffer(f, n * 4);
    put(f, a, std::vector<float>(n, 0.0f));
    ZT_REQUIRE_OK(f.ctx().synchronize());
    ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(v), 0));
    const zethus_buffer dead = x.raw();
    ZT_REQUIRE_OK(x.free());  // waits for the copy; nothing may write the memory afterwards
    expect_status(ZC_CALL(f.ctx().api().buffer_free(f.ctx().raw(), dead, err_)), kInvalidHandle, "a second free of a buffer that had a copy");
    // The context keeps working, and a new buffer is a new buffer.
    host::Buffer fresh = make_buffer(f, n * 4);
    ZT_REQUIRE_OK(f.ctx().upload_async(fresh, 0, bytes_of(v), 0));
    ZT_REQUIRE_OK(f.ctx().fence_uploads());
    ZT_REQUIRE_OK(add(f, fresh, a, y, n));
    expect_floats(get(f, y, n), v, "a buffer made after a free");
  }
  {
    // A context destroyed with copies pending and buffers allocated.
    auto doomed = f.plugin.create_context(0);
    ZT_REQUIRE_OK(doomed);
    auto buffer = doomed.value().allocate(n * 4);
    ZT_REQUIRE_OK(buffer);
    ZT_REQUIRE_OK(doomed.value().upload_async(buffer.value(), 0, bytes_of(v), 0));
    ZT_CHECK_OK(doomed.value().destroy());
  }
}

inline void async_a_download_or_a_synchronize_ends_the_pending(Fixture& f) {
  using namespace async_detail;
  constexpr std::size_t n = 1024;
  host::Buffer x = make_buffer(f, n * 4);
  host::Buffer a = make_buffer(f, n * 4);
  host::Buffer y = make_buffer(f, n * 4);
  host::Buffer other = make_buffer(f, n * 4);
  const std::vector<float> va = ramp(n, 100.0f);
  put(f, a, va);
  put(f, other, va);
  ZT_REQUIRE_OK(f.ctx().synchronize());

  // A download of another buffer waits for the copy stream too (and for all earlier work): nothing is in flight when it returns, so x
  // needs no fence.
  const std::vector<float> v1 = ramp(n, 1.0f);
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(v1), 0));
  expect_floats(get(f, other, n), va, "the download");
  ZT_REQUIRE_OK(add(f, x, a, y, n));
  expect_floats(get(f, y, n), sum_of(v1, va), "x after a download");

  // A zero-byte download is a synchronization point as well.
  const std::vector<float> v2 = ramp(n, 21.0f);
  ZT_REQUIRE_OK(f.ctx().upload_async(x, 0, bytes_of(v2), 0));
  ZT_REQUIRE_OK(f.ctx().download(other, 0, std::span<std::byte>()));
  ZT_REQUIRE_OK(add(f, x, a, y, n));
  expect_floats(get(f, y, n), sum_of(v2, va), "x after an empty download");
}

// The X-macro lists a test binary registers (the static case needs no context).
#define ZT_CONFORMANCE_ASYNC_STATIC_CASES(X) X(async_entries_are_in_the_table)

#define ZT_CONFORMANCE_ASYNC_DEVICE_CASES(X)                           \
  X(async_marks_are_positive_and_increase)                             \
  X(async_upload_lands_after_a_fence_or_a_synchronize)                 \
  X(async_upload_buffer_is_off_limits_until_fenced)                    \
  X(async_upload_does_not_overtake_work_that_uses_the_buffer)          \
  X(async_upload_arguments_and_handles)                                \
  X(async_upload_in_many_pieces_and_pieces_of_one_buffer)              \
  X(async_free_and_destroy_with_copies_pending)                        \
  X(async_a_download_or_a_synchronize_ends_the_pending)

}  // namespace zethus::conformance
