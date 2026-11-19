// The resident bank's pool (Z-315) and the host wrapper's arena views under it, on the mock backend.
//
// What is pinned here is what the bank leans on and the card cannot show cheaply: a view is a buffer of its own bytes (a write to one view leaves its
// neighbours alone, a transfer that would leave the view is refused, an operation reads and writes where the view is), the arena underneath is one
// allocation that goes with the last hold on it, and the pool places the pieces of a bank as it says (the first slot's pieces as allocations of their
// own, the slots after it in the arenas the plan opens, never past the reserve, a smaller arena where the device is too full for the one asked for).
// The pieces come in two kinds, by who reads them (BankUse), because the ABI's rules for copies that overlap the compute are about a whole allocation:
// the stream's order of copies, fences, marks and reads is run here on views, once with the kinds as the stage assigns them (every copy accepted) and
// once with the pieces the block's work reads in the arena of the next slot's copies (refused, by the adapter's own rule).
// The packer's own arithmetic is ltx25_q6k_pack_test's; the bank's outputs being the streamed blocks' bits, with the pool on, is ltx25_joint_test's (the
// pool is on in every bank it makes); the cost of the frees is the card's (the session's cancel leg).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_bank_pool.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;

namespace {

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;

host::Context mock_context() {
  static const Result<host::Plugin> plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<host::Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// The mock reads ZETHUS_MOCK_MEMORY_MB as each context is made, so a test gives the context it makes a pretend device of its own for the length of the
// call (empty restores the default).
void set_mock_memory(const char* mebibytes) {
#if defined(_WIN32)
  _putenv_s("ZETHUS_MOCK_MEMORY_MB", mebibytes);
#else
  if (mebibytes != nullptr && *mebibytes != '\0') {
    setenv("ZETHUS_MOCK_MEMORY_MB", mebibytes, 1);
  } else {
    unsetenv("ZETHUS_MOCK_MEMORY_MB");
  }
#endif
}

std::vector<std::byte> pattern(std::size_t bytes, unsigned seed) {
  std::vector<std::byte> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) out[i] = static_cast<std::byte>((i * 131u + seed * 17u + 7u) & 0xFFu);
  return out;
}

std::vector<std::byte> read_back(host::Context& ctx, const host::Buffer& buffer, std::uint64_t offset, std::size_t bytes) {
  std::vector<std::byte> out(bytes);
  ZT_REQUIRE_OK(ctx.download(buffer, offset, out));
  return out;
}

}  // namespace

ZT_TEST(ltx25_bank_pool, a_view_holds_its_own_bytes_and_a_write_to_one_leaves_the_others_alone) {
  host::Context ctx = mock_context();
  Result<host::Arena> arena = host::Arena::create(ctx, 4096);
  ZT_REQUIRE_OK(arena);
  ZT_CHECK_EQ(arena.value().size_bytes(), std::uint64_t{4096});
  Result<host::Buffer> a = arena.value().carve(0, 1024);
  Result<host::Buffer> b = arena.value().carve(1024, 1024);
  Result<host::Buffer> c = arena.value().carve(3072, 1024);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_REQUIRE_OK(c);
  ZT_CHECK(a.value().is_view() && b.value().is_view() && c.value().is_view());
  ZT_CHECK_EQ(a.value().base_offset(), std::uint64_t{0});
  ZT_CHECK_EQ(b.value().base_offset(), std::uint64_t{1024});
  ZT_CHECK_EQ(c.value().base_offset(), std::uint64_t{3072});
  ZT_CHECK_EQ(b.value().size_bytes(), std::uint64_t{1024});
  ZT_CHECK(a.value().raw() == b.value().raw() && b.value().raw() == c.value().raw());  // one allocation underneath

  const std::vector<std::byte> pa = pattern(1024, 1), pb = pattern(1024, 2), pc = pattern(1024, 3);
  ZT_REQUIRE_OK(ctx.upload(a.value(), 0, pa));
  ZT_REQUIRE_OK(ctx.upload(b.value(), 0, pb));
  ZT_REQUIRE_OK(ctx.upload(c.value(), 0, pc));
  ZT_CHECK(read_back(ctx, a.value(), 0, 1024) == pa);
  ZT_CHECK(read_back(ctx, b.value(), 0, 1024) == pb);
  ZT_CHECK(read_back(ctx, c.value(), 0, 1024) == pc);

  // a write inside one view, at an offset of it, is that view's bytes and nobody else's
  const std::vector<std::byte> patch = pattern(100, 9);
  ZT_REQUIRE_OK(ctx.upload(b.value(), 200, patch));
  std::vector<std::byte> want_b = pb;
  std::copy(patch.begin(), patch.end(), want_b.begin() + 200);
  ZT_CHECK(read_back(ctx, b.value(), 0, 1024) == want_b);
  ZT_CHECK(read_back(ctx, a.value(), 0, 1024) == pa);
  ZT_CHECK(read_back(ctx, c.value(), 0, 1024) == pc);
  // and a read at an offset of a view is the view's bytes from there
  ZT_CHECK(read_back(ctx, c.value(), 512, 256) == std::vector<std::byte>(pc.begin() + 512, pc.begin() + 768));
}

ZT_TEST(ltx25_bank_pool, a_view_costs_no_allocation_and_the_arena_goes_with_the_last_hold_on_it) {
  host::Context ctx = mock_context();
  std::optional<host::Buffer> first, second;
  {
    Result<host::Arena> arena = host::Arena::create(ctx, 4096);
    ZT_REQUIRE_OK(arena);
    Result<host::Buffer> a = arena.value().carve(0, 1024);
    Result<host::Buffer> b = arena.value().carve(1024, 1024);
    ZT_REQUIRE_OK(a);
    ZT_REQUIRE_OK(b);
    first.emplace(std::move(a).value());
    second.emplace(std::move(b).value());
    // two views and the arena: one allocation, one buffer, the arena's bytes
    const host::AllocationStats books = ctx.allocation_stats();
    ZT_CHECK_EQ(books.allocations, std::uint64_t{1});
    ZT_CHECK_EQ(books.live_buffers, std::uint64_t{1});
    ZT_CHECK_EQ(books.live_bytes, std::uint64_t{4096});
  }
  // the arena object is gone, and the views hold the allocation
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{1});
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{0});
  ZT_REQUIRE_OK(ctx.upload(*first, 0, pattern(1024, 4)));
  first.reset();  // a view that goes frees nothing
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{1});
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{0});
  ZT_CHECK(read_back(ctx, *second, 0, 16).size() == 16);  // the other view still reads
  ZT_REQUIRE_OK(second->free());                          // the last hold: the allocation goes, once, and is counted once
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{1});
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
  ZT_CHECK_EQ(ctx.allocation_stats().live_bytes, std::uint64_t{0});
}

ZT_TEST(ltx25_bank_pool, a_transfer_that_would_leave_a_view_is_refused_and_a_carve_that_leaves_the_arena_is_refused) {
  host::Context ctx = mock_context();
  Result<host::Arena> arena = host::Arena::create(ctx, 2048);
  ZT_REQUIRE_OK(arena);
  Result<host::Buffer> before = arena.value().carve(0, 512);
  Result<host::Buffer> view = arena.value().carve(512, 512);
  Result<host::Buffer> after = arena.value().carve(1024, 512);
  ZT_REQUIRE_OK(before);
  ZT_REQUIRE_OK(view);
  ZT_REQUIRE_OK(after);
  const std::vector<std::byte> guard_before = pattern(512, 5), guard_after = pattern(512, 6);
  ZT_REQUIRE_OK(ctx.upload(before.value(), 0, guard_before));
  ZT_REQUIRE_OK(ctx.upload(after.value(), 0, guard_after));

  const std::vector<std::byte> sixteen = pattern(16, 7);
  ZT_REQUIRE_OK(ctx.upload(view.value(), 496, sixteen));  // the last sixteen bytes of the view are the view's
  ZT_CHECK_ERR(ctx.upload(view.value(), 497, sixteen), Errc::InvalidArgument);
  ZT_CHECK_ERR(ctx.upload(view.value(), 513, std::vector<std::byte>(1)), Errc::InvalidArgument);
  ZT_CHECK_ERR(ctx.upload_async(view.value(), 497, sixteen, 0), Errc::InvalidArgument);
  std::vector<std::byte> out(16);
  ZT_CHECK_ERR(ctx.download(view.value(), 497, out), Errc::InvalidArgument);
  // the neighbours are what they were: the refused writes never reached the plugin
  ZT_CHECK(read_back(ctx, before.value(), 0, 512) == guard_before);
  ZT_CHECK(read_back(ctx, after.value(), 0, 512) == guard_after);

  ZT_CHECK_ERR(arena.value().carve(2000, 100), Errc::InvalidArgument);
  ZT_CHECK_ERR(arena.value().carve(2049, 1), Errc::InvalidArgument);
  ZT_CHECK_ERR(arena.value().carve(0, 0), Errc::InvalidArgument);
  ZT_CHECK_ERR(host::Arena::create(ctx, 0), Errc::InvalidArgument);
}

// A GEMM names its operands as (buffer, offset): the offset is from the start of the buffer, and the start of a view is somewhere in the allocation.
ZT_TEST(ltx25_bank_pool, an_operation_on_views_is_the_operation_on_buffers_of_their_own) {
  host::Context ctx = mock_context();
  constexpr std::uint32_t m = 4, n = 5, k = 6;
  zethus_gemm_desc desc = host::make_gemm_desc();
  desc.m = m;
  desc.n = n;
  desc.k = k;
  desc.batch = 1;
  desc.a_type = desc.b_type = desc.c_type = desc.compute_type = ZETHUS_DTYPE_F32;
  desc.lda = k;
  desc.ldb = n;
  desc.ldc = n;
  desc.alpha = 1.0;
  desc.beta = 0.0;
  std::vector<float> a(m * k), b(k * n);
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.25F * static_cast<float>(i % 7) - 0.5F;
  for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.5F * static_cast<float>(i % 5) - 1.0F;
  const auto bytes_of = [](const std::vector<float>& values) {
    return std::vector<std::byte>(reinterpret_cast<const std::byte*>(values.data()),
                                  reinterpret_cast<const std::byte*>(values.data()) + values.size() * sizeof(float));
  };
  constexpr std::uint64_t kBPad = 32;  // B sits this far into its buffer: the operand's own offset is on top of the view's

  // the reference: buffers of their own
  std::vector<std::byte> want(m * n * sizeof(float));
  {
    Result<host::Buffer> ar = ctx.allocate(256), br = ctx.allocate(256), cr = ctx.allocate(256);
    ZT_REQUIRE_OK(ar);
    ZT_REQUIRE_OK(br);
    ZT_REQUIRE_OK(cr);
    ZT_REQUIRE_OK(ctx.upload(ar.value(), 0, bytes_of(a)));
    ZT_REQUIRE_OK(ctx.upload(br.value(), kBPad, bytes_of(b)));
    ZT_REQUIRE_OK(ctx.gemm(desc, {&ar.value(), 0}, {&br.value(), kBPad}, {&cr.value(), 0}));
    ZT_REQUIRE_OK(ctx.synchronize());
    ZT_REQUIRE_OK(ctx.download(cr.value(), 0, want));
  }

  // the same operands as views of one arena, between two guards that the operation must not touch
  Result<host::Arena> arena = host::Arena::create(ctx, 4096);
  ZT_REQUIRE_OK(arena);
  Result<host::Buffer> guard_low = arena.value().carve(0, 256);
  Result<host::Buffer> av = arena.value().carve(256, 256);
  Result<host::Buffer> bv = arena.value().carve(768, 256);
  Result<host::Buffer> guard_mid = arena.value().carve(1280, 256);
  Result<host::Buffer> cv = arena.value().carve(1536, 256);
  Result<host::Buffer> guard_high = arena.value().carve(1792, 256);
  ZT_REQUIRE_OK(guard_low);
  ZT_REQUIRE_OK(av);
  ZT_REQUIRE_OK(bv);
  ZT_REQUIRE_OK(guard_mid);
  ZT_REQUIRE_OK(cv);
  ZT_REQUIRE_OK(guard_high);
  const std::vector<std::byte> fill = pattern(256, 8);
  ZT_REQUIRE_OK(ctx.upload(guard_low.value(), 0, fill));
  ZT_REQUIRE_OK(ctx.upload(guard_mid.value(), 0, fill));
  ZT_REQUIRE_OK(ctx.upload(guard_high.value(), 0, fill));
  ZT_REQUIRE_OK(ctx.upload(cv.value(), 0, pattern(256, 10)));  // C is overwritten whole (beta 0), what is under it now must not matter
  ZT_REQUIRE_OK(ctx.upload(av.value(), 0, bytes_of(a)));
  ZT_REQUIRE_OK(ctx.upload(bv.value(), kBPad, bytes_of(b)));
  ZT_REQUIRE_OK(ctx.gemm(desc, {&av.value(), 0}, {&bv.value(), kBPad}, {&cv.value(), 0}));
  ZT_REQUIRE_OK(ctx.synchronize());
  ZT_CHECK(read_back(ctx, cv.value(), 0, want.size()) == want);
  ZT_CHECK(read_back(ctx, guard_low.value(), 0, 256) == fill);
  ZT_CHECK(read_back(ctx, guard_mid.value(), 0, 256) == fill);
  ZT_CHECK(read_back(ctx, guard_high.value(), 0, 256) == fill);
}

ZT_TEST(ltx25_bank_pool, the_first_slot_is_not_packed_and_the_plan_packs_the_slots_after_it) {
  host::Context ctx = mock_context();
  BankPool pool(ctx);
  // the pieces of one slot: sizes that are not multiples of the alignment, in the order a block stages them
  const std::vector<std::uint64_t> slot = {100000, 300017, 50000, 5000, 40, 1 << 20, 777};
  std::vector<host::Buffer> held;
  std::vector<std::vector<std::byte>> written;
  const auto fill_slot = [&] {
    for (const std::uint64_t bytes : slot) {
      Result<host::Buffer> piece = pool.carve(bytes);
      ZT_REQUIRE_OK(piece);
      ZT_CHECK_EQ(piece.value().size_bytes(), bytes);
      written.push_back(pattern(bytes, static_cast<unsigned>(held.size())));
      ZT_REQUIRE_OK(ctx.upload(piece.value(), 0, written.back()));
      held.push_back(std::move(piece).value());
    }
  };

  fill_slot();
  // no plan yet: one allocation for each piece, as the bank always made them
  ZT_CHECK_EQ(pool.arena_count(), slot.size());
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, std::uint64_t{slot.size()});
  pool.project(8);
  for (int s = 1; s < 8; ++s) fill_slot();
  // the seven slots after it are in the one arena the plan opened, whose end is the end of the plan (and a small margin)
  ZT_CHECK_EQ(pool.arena_count(), slot.size() + 1);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, std::uint64_t{slot.size() + 1});
  ZT_CHECK_EQ(pool.stats().pieces, static_cast<std::uint32_t>(8 * slot.size()));
  ZT_CHECK(pool.slack_bytes() >= kBankArenaMarginBytes);
  ZT_CHECK(pool.slack_bytes() < kBankArenaMarginBytes + 16 * 1024);  // the margin, and the alignment of the sizes: the plan counted the footprints
  ZT_CHECK_EQ(pool.placed_bytes(), static_cast<std::uint64_t>(8 * (100000ULL + 300017 + 50000 + 5000 + 40 + (1 << 20) + 777)));
  // no piece shares a byte with another: every one reads back what was written to it
  for (std::size_t i = 0; i < held.size(); ++i) ZT_CHECK(read_back(ctx, held[i], 0, held[i].size_bytes()) == written[i]);

  // the pool's own hold is the arenas' until it lets go: the pieces going frees nothing, and the reset frees all of it, at once
  held.clear();
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{0});
  pool.reset();
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{slot.size() + 1});
  ZT_CHECK_EQ(pool.arena_count(), std::size_t{0});
  ZT_CHECK_EQ(pool.slack_bytes(), std::uint64_t{0});
}

ZT_TEST(ltx25_bank_pool, a_reset_leaves_the_arenas_a_piece_still_holds_to_that_piece) {
  host::Context ctx = mock_context();
  BankPool pool(ctx);
  Result<host::Buffer> first = pool.carve(4096);  // before the plan: a view of an arena of its own size
  ZT_REQUIRE_OK(first);
  pool.project(4);
  Result<host::Buffer> second = pool.carve(4096);  // after it: views of the plan's arena
  Result<host::Buffer> third = pool.carve(4096);
  ZT_REQUIRE_OK(second);
  ZT_REQUIRE_OK(third);
  ZT_CHECK(second.value().is_view() && third.value().is_view());
  const std::vector<std::byte> written = pattern(4096, 11);
  ZT_REQUIRE_OK(ctx.upload(third.value(), 0, written));
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{2});

  // the first piece goes: the pool's own hold keeps its arena, so nothing is freed yet; the reset lets go of the pool's holds, and an arena that
  // nothing else holds goes then, while the plan's arena stays for the pieces cut from it
  ZT_REQUIRE_OK(first.value().free());
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{2});
  pool.reset();
  ZT_CHECK_EQ(pool.arena_count(), std::size_t{0});
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{1});
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{1});
  ZT_CHECK(read_back(ctx, third.value(), 0, 4096) == written);

  // the arena goes with the last piece of it
  ZT_REQUIRE_OK(second.value().free());
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{1});
  ZT_REQUIRE_OK(third.value().free());
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{2});
}

// Who reads a piece decides where it lives (BankUse): a slot's private pieces are an arena of the slot's own, and the shared pieces of the slots after
// the first are the plan's arenas, so two slots' shared pieces can be cut from one allocation and no two slots' private pieces ever are.
ZT_TEST(ltx25_bank_pool, a_slots_private_pieces_are_an_arena_of_the_slots_own_and_the_shared_ones_are_the_plans) {
  host::Context ctx = mock_context();
  BankPool pool(ctx);
  const std::vector<std::uint64_t> shared_sizes = {400000, 90000, 123456};   // the int8 rows and the scales of a few layers
  const std::vector<std::uint64_t> private_sizes = {8192, 4096, 777, 2048};  // biases and norm vectors
  struct Slot {
    std::vector<host::Buffer> shared, priv;
  };
  constexpr int kSlots = 6;
  std::vector<Slot> slots;
  std::vector<std::vector<std::byte>> written;  // in the order the pieces were cut
  const auto cut = [&](std::uint64_t bytes, BankUse use, std::vector<host::Buffer>& into) {
    Result<host::Buffer> piece = pool.carve(bytes, use);
    ZT_REQUIRE_OK(piece);
    ZT_CHECK_EQ(piece.value().size_bytes(), bytes);
    written.push_back(pattern(bytes, static_cast<unsigned>(written.size())));
    ZT_REQUIRE_OK(ctx.upload(piece.value(), 0, written.back()));
    into.push_back(std::move(piece).value());
  };
  for (int s = 0; s < kSlots; ++s) {
    pool.begin_slot();
    Slot slot;
    for (const std::uint64_t bytes : shared_sizes) cut(bytes, BankUse::Shared, slot.shared);
    for (const std::uint64_t bytes : private_sizes) cut(bytes, BankUse::Private, slot.priv);
    if (s == 0) pool.project(kSlots);
    slots.push_back(std::move(slot));
  }

  // the first slot is not packed: every piece is an allocation of its own size, shared or private
  std::vector<zethus_buffer> first;
  for (const host::Buffer& piece : slots[0].shared) first.push_back(piece.raw());
  for (const host::Buffer& piece : slots[0].priv) first.push_back(piece.raw());
  std::sort(first.begin(), first.end());
  ZT_CHECK(std::adjacent_find(first.begin(), first.end()) == first.end());

  for (int s = 1; s < kSlots; ++s) {
    const zethus_buffer own = slots[static_cast<std::size_t>(s)].priv[0].raw();
    // the private pieces of a slot are one arena...
    for (const host::Buffer& piece : slots[static_cast<std::size_t>(s)].priv) ZT_CHECK(piece.raw() == own);
    // ...that no piece of any other slot, private or shared, is cut from
    for (int t = 0; t < kSlots; ++t) {
      if (t != s) {
        for (const host::Buffer& piece : slots[static_cast<std::size_t>(t)].priv) ZT_CHECK(piece.raw() != own);
      }
      for (const host::Buffer& piece : slots[static_cast<std::size_t>(t)].shared) ZT_CHECK(piece.raw() != own);
    }
    // and the shared pieces of the slots after the first are the plan's one arena
    for (const host::Buffer& piece : slots[static_cast<std::size_t>(s)].shared) ZT_CHECK(piece.raw() == slots[1].shared[0].raw());
  }
  ZT_CHECK_EQ(pool.slot_arena_count(), std::size_t{1});  // the slot that has begun; the others' are held by their views alone
  // the first slot's seven allocations, an arena for each later slot's private pieces, and the plan's one: not 42 allocations
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, std::uint64_t{13});

  // every piece reads back what was written to it: no two share a byte
  std::size_t index = 0;
  for (const Slot& slot : slots) {
    for (const host::Buffer& piece : slot.shared) ZT_CHECK(read_back(ctx, piece, 0, piece.size_bytes()) == written[index++]);
    for (const host::Buffer& piece : slot.priv) ZT_CHECK(read_back(ctx, piece, 0, piece.size_bytes()) == written[index++]);
  }

  slots.clear();
  pool.reset();
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
  ZT_CHECK_EQ(ctx.allocation_stats().frees, std::uint64_t{13});
}

namespace {

// A slot of the bank as the stream stages it: what only the activation's dequantize reads, and what the block's own work reads after the mark.
struct StagedSlot {
  std::optional<host::Buffer> rows;
  std::optional<host::Buffer> bias;
};

StagedSlot cut_slot(BankPool& pool, BankUse bias_use) {
  pool.begin_slot();
  Result<host::Buffer> rows = pool.carve(256, BankUse::Shared);
  Result<host::Buffer> bias = pool.carve(256, bias_use);
  ZT_REQUIRE_OK(rows);
  ZT_REQUIRE_OK(bias);
  StagedSlot slot;
  slot.rows.emplace(std::move(rows).value());
  slot.bias.emplace(std::move(bias).value());
  return slot;
}

// The bank's filling forward in the stream's own order (Ltx25JointModel::stream_blocks): slot k's copies are fenced, the activation's dequantize reads
// its rows, the mark is taken, the block's own work reads its bias, and the copies of slot k + 1 are queued behind that work, after the mark. Returns
// the first copy the adapter refused: the ABI's rules for copies that overlap the compute (backend.h, ABI 1.10), which are about a whole allocation,
// applied to whatever the pool put where.
Status stream_slots(host::Context& ctx, BankPool& pool, BankUse bias_use, int slots) {
  zethus_gemm_desc desc = host::make_gemm_desc();
  desc.m = 2;
  desc.n = 2;
  desc.k = 4;
  desc.batch = 1;
  desc.a_type = desc.b_type = desc.c_type = desc.compute_type = ZETHUS_DTYPE_F32;
  desc.lda = 4;
  desc.ldb = 2;
  desc.ldc = 2;
  desc.alpha = 1.0;
  desc.beta = 0.0;
  Result<host::Buffer> weights = ctx.allocate(256), x = ctx.allocate(256), dequantized = ctx.allocate(256), out = ctx.allocate(256);
  ZT_REQUIRE_OK(weights);
  ZT_REQUIRE_OK(x);
  ZT_REQUIRE_OK(dequantized);
  ZT_REQUIRE_OK(out);
  const std::vector<std::byte> data = pattern(32, 3);
  std::vector<StagedSlot> bank;
  bank.reserve(static_cast<std::size_t>(slots));
  bank.push_back(cut_slot(pool, bias_use));
  ZT_REQUIRE_OK(ctx.upload_async(*bank[0].rows, 0, data, 0));
  ZT_REQUIRE_OK(ctx.upload_async(*bank[0].bias, 0, data, 0));
  pool.project(static_cast<std::uint32_t>(slots));
  for (int k = 0; k < slots; ++k) {
    const std::size_t at = static_cast<std::size_t>(k);
    ZT_REQUIRE_OK(ctx.fence_uploads());
    ZT_REQUIRE_OK(ctx.gemm(desc, {&*bank[at].rows, 0}, {&weights.value(), 0}, {&dequantized.value(), 0}));
    Result<std::uint64_t> activated = ctx.mark();
    ZT_REQUIRE_OK(activated);
    ZT_REQUIRE_OK(ctx.gemm(desc, {&x.value(), 0}, {&*bank[at].bias, 0}, {&out.value(), 0}));
    if (k + 1 == slots) break;
    bank.push_back(cut_slot(pool, bias_use));
    const std::size_t next = bank.size() - 1;
    if (Status s = ctx.upload_async(*bank[next].rows, 0, data, activated.value()); !s.ok()) return s;
    if (Status s = ctx.upload_async(*bank[next].bias, 0, data, activated.value()); !s.ok()) return s;
  }
  ZT_REQUIRE_OK(ctx.synchronize());
  return {};
}

}  // namespace

// The reason for the two kinds: with the pieces the block's work reads cut from arenas of the slot's own, every copy of a filling bank is accepted...
ZT_TEST(ltx25_bank_pool, the_copies_of_a_filling_bank_are_accepted_when_the_pieces_the_work_reads_are_private) {
  host::Context ctx = mock_context();
  BankPool pool(ctx);
  ZT_REQUIRE_OK(stream_slots(ctx, pool, BankUse::Private, 6));
  ZT_CHECK_EQ(pool.arena_count(), std::size_t{2});  // slot 0's rows, and the plan's arena for the rows of the five after it
}

// ...and with them in the plan's arena, with the next slot's rows, the adapter refuses the copy: work queued after the mark reads that allocation.
ZT_TEST(ltx25_bank_pool, the_same_copies_are_refused_when_the_pieces_the_work_reads_share_an_arena_with_the_next_slots_copies) {
  host::Context ctx = mock_context();
  BankPool pool(ctx);
  ZT_CHECK_ERR(stream_slots(ctx, pool, BankUse::Shared, 6), Errc::InvalidArgument);
}

ZT_TEST(ltx25_bank_pool, a_pool_that_is_off_makes_each_piece_an_allocation_of_its_own) {
  host::Context ctx = mock_context();
  BankPool pool(ctx);
  BankPool::Config off;
  off.arena_bytes = 0;
  pool.configure(off);
  ZT_CHECK(!pool.enabled());
  Result<host::Buffer> a = pool.carve(1000);
  Result<host::Buffer> b = pool.carve(2000);
  ZT_REQUIRE_OK(a);
  ZT_REQUIRE_OK(b);
  ZT_CHECK(!a.value().is_view() && !b.value().is_view());
  ZT_CHECK_EQ(a.value().base_offset(), std::uint64_t{0});
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, std::uint64_t{2});
  ZT_CHECK_EQ(pool.arena_count(), std::size_t{0});
  pool.project(8);  // nothing to plan
  ZT_CHECK_EQ(pool.slack_bytes(), std::uint64_t{0});
}

ZT_TEST(ltx25_bank_pool, an_arena_leaves_the_reserve_alone_and_a_device_too_full_for_one_gives_a_smaller_one) {
  set_mock_memory("64");
  host::Context ctx = mock_context();  // a pretend device of 64 MiB
  set_mock_memory("");

  // too full: the plan's arena (a hundred slots of 4 MiB) is far over what the device has, so the ask is halved until the device has it
  {
    BankPool pool(ctx);
    Result<host::Buffer> p0 = pool.carve(2 * kMiB);
    Result<host::Buffer> p1 = pool.carve(2 * kMiB);
    ZT_REQUIRE_OK(p0);
    ZT_REQUIRE_OK(p1);
    pool.project(100);
    const std::uint64_t reserved = pool.reserved_bytes();
    Result<host::Buffer> next = pool.carve(2 * kMiB);
    ZT_REQUIRE_OK(next);
    ZT_CHECK(next.value().is_view());
    ZT_CHECK(pool.stats().halvings >= 2);
    ZT_CHECK(pool.reserved_bytes() - reserved <= 60 * kMiB);  // what the device had
    ZT_CHECK(pool.reserved_bytes() - reserved >= 2 * kMiB);
    ZT_REQUIRE_OK(p0.value().free());
    ZT_REQUIRE_OK(p1.value().free());
    ZT_REQUIRE_OK(next.value().free());
    pool.reset();
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
  }

  // a reserve: the arena the plan asks for is cut to what the device has beyond it
  {
    BankPool pool(ctx);
    Result<host::DeviceInfo> start = ctx.info();
    ZT_REQUIRE_OK(start);
    const std::uint64_t reserve = start.value().free_memory_bytes - 10 * kMiB;
    pool.set_reserve(reserve);
    Result<host::Buffer> p0 = pool.carve(kMiB);
    Result<host::Buffer> p1 = pool.carve(kMiB);
    ZT_REQUIRE_OK(p0);
    ZT_REQUIRE_OK(p1);
    pool.project(100);
    const std::uint64_t reserved = pool.reserved_bytes();
    Result<host::Buffer> next = pool.carve(kMiB);
    ZT_REQUIRE_OK(next);
    ZT_CHECK_EQ(pool.stats().halvings, std::uint32_t{0});  // the room cut it; the device did not refuse it
    ZT_CHECK(pool.reserved_bytes() - reserved <= 8 * kMiB + 256);
    Result<host::DeviceInfo> now = ctx.info();
    ZT_REQUIRE_OK(now);
    ZT_CHECK(now.value().free_memory_bytes >= reserve);
    ZT_REQUIRE_OK(p0.value().free());
    ZT_REQUIRE_OK(p1.value().free());
    ZT_REQUIRE_OK(next.value().free());
    pool.reset();
    ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
  }
}

// A shared arena the room clips is cut to what the room funds together with the private arenas of the slots it serves. Cut to the whole room it would
// take every byte down to the reserve and leave the next slot's private arena none: the bank stopped two slots in, whatever the room had held.
ZT_TEST(ltx25_bank_pool, a_shared_arena_the_room_clips_leaves_the_private_arenas_of_the_slots_it_serves_their_room) {
  set_mock_memory("64");
  host::Context ctx = mock_context();  // a pretend device of 64 MiB
  set_mock_memory("");

  BankPool pool(ctx);
  pool.begin_slot();  // slot 0: not packed, each piece an allocation of its own
  Result<host::Buffer> s0a = pool.carve(kMiB, BankUse::Shared);
  Result<host::Buffer> s0b = pool.carve(kMiB, BankUse::Shared);
  Result<host::Buffer> v0 = pool.carve(256 * 1024, BankUse::Private);
  ZT_REQUIRE_OK(s0a);
  ZT_REQUIRE_OK(s0b);
  ZT_REQUIRE_OK(v0);

  pool.begin_slot();  // slot 1: what slot 0 took is what every slot takes, 2 MiB of shared pieces and 256 KiB of private ones
  pool.project(8);    // the plan still expects 14 MiB of shared pieces
  Result<host::DeviceInfo> before = ctx.info();
  ZT_REQUIRE_OK(before);
  const std::uint64_t reserve = before.value().free_memory_bytes - 10 * kMiB;
  pool.set_reserve(reserve);  // the room is 10 MiB

  const std::uint64_t reserved = pool.reserved_bytes();
  Result<host::Buffer> s1a = pool.carve(kMiB, BankUse::Shared);
  ZT_REQUIRE_OK(s1a);
  ZT_CHECK_EQ(pool.stats().halvings, std::uint32_t{0});
  const std::uint64_t arena = pool.reserved_bytes() - reserved;
  // the room's share, 9,256,448 of the 10 MiB: it serves four slots and leaves 272 KiB (the private arena of a slot) for each of them
  const std::uint64_t slot_arena = 256 * 1024 + 16 * 1024;
  ZT_CHECK(arena >= 8 * kMiB);
  ZT_CHECK(arena <= 10 * kMiB - 4 * slot_arena + 256);
  Result<host::DeviceInfo> after = ctx.info();
  ZT_REQUIRE_OK(after);
  ZT_CHECK(after.value().free_memory_bytes >= reserve + 4 * slot_arena);

  // and the private arena of slot 1 is one arena, a view, with its room
  Result<host::Buffer> v1 = pool.carve(256 * 1024, BankUse::Private);
  ZT_REQUIRE_OK(v1);
  ZT_CHECK(v1.value().is_view());
  ZT_CHECK_EQ(pool.slot_arena_count(), std::size_t{1});

  ZT_REQUIRE_OK(s0a.value().free());
  ZT_REQUIRE_OK(s0b.value().free());
  ZT_REQUIRE_OK(v0.value().free());
  ZT_REQUIRE_OK(s1a.value().free());
  ZT_REQUIRE_OK(v1.value().free());
  pool.reset();
  ZT_CHECK_EQ(ctx.allocation_stats().live_buffers, std::uint64_t{0});
}
