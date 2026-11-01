// The hold a caller can take on a context's operations (host::OpGate, Context::op) and the gate the convolutional components install on it (host::PacedOps,
// paced_ops.hpp), on the mock plugin and with a clock the test owns, so that every number below is worked out by hand rather than measured.
//
// What is checked, in the order of the file: the cost model (op_weight) operation by operation, and the shape a pass is learned under; what Context::op does with
// a gate (the order of the calls, a refusal queueing nothing, an error after the operation, an operation that failed, installing and putting back); the gate
// PacedOps is (when it installs itself, what it asks and where, the refusal it makes, restoring the gate it found, finishing once); how many pieces it wants an
// operation cut into from what the pacer has learned; and a whole pass through Context::op against a clock that advances a millisecond per operation.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/core/paced_ops.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/core/run_ahead.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::host;

namespace {

Context mock_context() {
  static const Result<Plugin> plugin = Plugin::load(plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  Result<Context> ctx = plugin.value().create_context(0);
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

// ----------------------------------------------------------------------------------------------------- descriptions

zethus_op_desc conv_desc(std::array<std::int64_t, 3> extent, std::int64_t in, std::int64_t out, std::array<std::int64_t, 3> kernel,
                         std::array<std::int64_t, 3> pad_before = {0, 0, 0}, std::array<std::int64_t, 3> pad_after = {0, 0, 0},
                         std::array<std::int64_t, 3> stride = {1, 1, 1}, std::array<std::int64_t, 3> dilation = {1, 1, 1}, std::int64_t groups = 1) {
  zethus_op_desc d = make_op_desc();
  d.kind = ZETHUS_OP_CONV;
  d.channels_in = in;
  d.channels_out = out;
  d.groups = groups;
  for (std::size_t a = 0; a < 3; ++a) {
    d.extent[a] = extent[a];
    d.kernel[a] = kernel[a];
    d.pad_before[a] = pad_before[a];
    d.pad_after[a] = pad_after[a];
    d.stride[a] = stride[a];
    d.dilation[a] = dilation[a];
  }
  return d;
}

// A convolution that weighs exactly `weight` (a pointwise one over one position: its weight is the product of its channels).
zethus_op_desc conv_weighing(double weight) {
  return conv_desc({1, 1, 1}, 1000, static_cast<std::int64_t>(weight / 1000.0), {1, 1, 1});
}

zethus_op_desc rows_desc(zethus_op_kind kind, std::int64_t rows, std::int64_t cols) {
  zethus_op_desc d = make_op_desc();
  d.kind = kind;
  d.rows = rows;
  d.cols = cols;
  return d;
}

// ------------------------------------------------------------------------------------------------------- a context

// Three float32 buffers of eight elements: y = a + b is one ADD, and y holds a mark until one has run, so a test can tell whether an operation was queued.
class Rig {
 public:
  static constexpr std::size_t kCount = 8;
  static constexpr float kMark = -7.0F;

  Rig() : ctx_(mock_context()) {
    make(a_);
    make(b_);
    make(y_);
    std::vector<float> a(kCount), b(kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
      a[i] = static_cast<float>(i);
      b[i] = static_cast<float>(10 * i + 1);
    }
    put(*a_, a);
    put(*b_, b);
    mark();
  }

  Context& ctx() { return ctx_; }

  zethus_op_desc add_desc() const {
    zethus_op_desc d = make_op_desc();
    d.kind = ZETHUS_OP_ADD;
    d.dtype = ZETHUS_DTYPE_F32;
    d.rows = 1;
    d.cols = static_cast<std::int64_t>(kCount);
    return d;
  }

  Status add() { return ctx_.op(add_desc(), refs()); }

  void mark() { put(*y_, std::vector<float>(kCount, kMark)); }

  // y, after the device has finished.
  std::vector<float> y() {
    ZT_REQUIRE_OK(ctx_.synchronize());
    std::vector<float> out(kCount, 0.0F);
    ZT_REQUIRE_OK(ctx_.download(*y_, 0, std::as_writable_bytes(std::span<float>(out))));
    return out;
  }

  bool y_is_marked() {
    for (const float v : y()) {
      if (v != kMark) return false;
    }
    return true;
  }

  bool y_is_the_sum() {
    const std::vector<float> got = y();
    for (std::size_t i = 0; i < kCount; ++i) {
      if (got[i] != static_cast<float>(i) + static_cast<float>(10 * i + 1)) return false;
    }
    return true;
  }

 private:
  void make(std::optional<Buffer>& slot) {
    Result<Buffer> buffer = ctx_.allocate(kCount * sizeof(float));
    ZT_REQUIRE_OK(buffer);
    slot.emplace(std::move(buffer).value());
  }
  void put(const Buffer& buffer, const std::vector<float>& values) {
    ZT_REQUIRE_OK(ctx_.upload(buffer, 0, std::as_bytes(std::span<const float>(values))));
  }
  std::array<BufferRef, 3> refs() const { return {BufferRef{&*a_, 0}, BufferRef{&*b_, 0}, BufferRef{&*y_, 0}}; }

  Context ctx_;
  std::optional<Buffer> a_, b_, y_;
};

// A gate that writes down what it is asked and says what it is told to.
class RecordingGate final : public OpGate {
 public:
  Status before_op(const zethus_op_desc& d) override {
    events.push_back("before:" + std::to_string(static_cast<int>(d.kind)));
    if (refuse_before) return make_error(Errc::Cancelled, "refused before");
    return {};
  }
  Status after_op(const zethus_op_desc& d) override {
    events.push_back("after:" + std::to_string(static_cast<int>(d.kind)));
    if (fail_after) return make_error(Errc::Internal, "failed after");
    return {};
  }
  std::uint32_t slices_wanted(const zethus_op_desc&) const override { return slices; }

  std::vector<std::string> events;
  bool refuse_before{false};
  bool fail_after{false};
  std::uint32_t slices{5};
};

std::string kind_text(zethus_op_kind kind) { return std::to_string(static_cast<int>(kind)); }

// A clock the test owns, in seconds.
struct Clock {
  double now{0.0};
  RunAheadPacer::Clock fn() {
    return [this] { return now; };
  }
  void advance_ms(double ms) { now += ms / 1000.0; }
};

}  // namespace

// ================================================================================================================ the cost model

ZT_TEST(paced_ops, a_convolution_weighs_its_output_positions_times_its_taps_times_the_channels_it_reads_and_writes) {
  // [5, 4, 4] with a pad of one and a 3x3x3 kernel keeps its extent: 80 positions of 27 taps, 8 channels in and 16 out
  ZT_CHECK_EQ(op_weight(conv_desc({5, 4, 4}, 8, 16, {3, 3, 3}, {1, 1, 1}, {1, 1, 1})), 80.0 * 27.0 * 8.0 * 16.0);
  // no pad: the output is smaller by the reach of the kernel on each axis: 3 x 2 x 2 positions
  ZT_CHECK_EQ(op_weight(conv_desc({5, 4, 4}, 8, 16, {3, 3, 3})), 12.0 * 27.0 * 8.0 * 16.0);
  // a pad on one side only (the audio decoder's causal convolution: two rows before, none after, on a 3-tall kernel)
  ZT_CHECK_EQ(op_weight(conv_desc({7, 5, 1}, 2, 3, {3, 3, 1}, {2, 1, 0}, {0, 1, 0})), 7.0 * 5.0 * 1.0 * 9.0 * 2.0 * 3.0);
  // a pointwise convolution
  ZT_CHECK_EQ(op_weight(conv_desc({2, 3, 4}, 6, 5, {1, 1, 1})), 24.0 * 6.0 * 5.0);
  // each factor counts once: the channels are not summed, the taps are not added to the positions
  ZT_CHECK_EQ(op_weight(conv_desc({1, 1, 1}, 1000, 2000, {1, 1, 1})), 2.0e6);
}

ZT_TEST(paced_ops, a_convolutions_stride_dilation_and_groups_are_in_its_weight) {
  // stride 2 along the last axis over 9 positions with a 3-tap kernel: floor((9 - 3) / 2) + 1 = 4 positions
  ZT_CHECK_EQ(op_weight(conv_desc({1, 1, 9}, 2, 5, {1, 1, 3}, {0, 0, 0}, {0, 0, 0}, {1, 1, 2})), 4.0 * 3.0 * 2.0 * 5.0);
  // dilation 2 on that kernel reaches 4 positions: floor((9 - 4 - 1) / 1) + 1 = 5 positions
  ZT_CHECK_EQ(op_weight(conv_desc({1, 1, 9}, 2, 5, {1, 1, 3}, {0, 0, 0}, {0, 0, 0}, {1, 1, 1}, {1, 1, 2})), 5.0 * 3.0 * 2.0 * 5.0);
  // stride and dilation together: reach 4 + the stride of 2: floor((9 - 4 - 1) / 2) + 1 = 3 positions
  ZT_CHECK_EQ(op_weight(conv_desc({1, 1, 9}, 2, 5, {1, 1, 3}, {0, 0, 0}, {0, 0, 0}, {1, 1, 2}, {1, 1, 2})), 3.0 * 3.0 * 2.0 * 5.0);
  // groups divide the work: each output channel reads the channels of its own group
  ZT_CHECK_EQ(op_weight(conv_desc({2, 2, 2}, 8, 12, {1, 1, 1}, {0, 0, 0}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, 4)), 8.0 * 8.0 * 12.0 / 4.0);
  // a stride or a dilation the descriptor leaves at 0 is 1
  ZT_CHECK_EQ(op_weight(conv_desc({1, 1, 9}, 1, 1, {1, 1, 3}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, 0)), 7.0 * 3.0);
}

ZT_TEST(paced_ops, a_transposed_convolution_weighs_its_input_positions_times_its_taps_times_its_channels) {
  zethus_op_desc d = conv_desc({1, 2, 6}, 4, 6, {1, 1, 4});
  d.kind = ZETHUS_OP_CONV_TRANSPOSE;
  d.stride[2] = 2;
  d.pad_before[2] = 1;  // the output geometry is not what is paid for: every input position meets every tap once
  ZT_CHECK_EQ(op_weight(d), 12.0 * 4.0 * 4.0 * 6.0);
  d.groups = 2;
  ZT_CHECK_EQ(op_weight(d), 12.0 * 4.0 * 4.0 * 6.0 / 2.0);
}

ZT_TEST(paced_ops, an_operation_that_moves_each_element_once_weighs_its_elements_times_the_element_weight) {
  ZT_CHECK_EQ(kElementWeight, 16.0);
  zethus_op_desc shuffle = make_op_desc();
  shuffle.kind = ZETHUS_OP_DEPTH_TO_SPACE;
  shuffle.extent[0] = 2;
  shuffle.extent[1] = 3;
  shuffle.extent[2] = 4;
  shuffle.channels_in = 8;
  shuffle.channels_out = 1;
  ZT_CHECK_EQ(op_weight(shuffle), 24.0 * 8.0 * kElementWeight);
  ZT_CHECK_EQ(op_weight(rows_desc(ZETHUS_OP_ROW_NORM, 7, 5)), 35.0 * kElementWeight);
  ZT_CHECK_EQ(op_weight(rows_desc(ZETHUS_OP_ADD, 100, 3)), 300.0 * kElementWeight);
  ZT_CHECK_EQ(op_weight(rows_desc(ZETHUS_OP_SNAKE, 4, 1)), 4.0 * kElementWeight);
  // an operation with no columns still has a row to move
  ZT_CHECK_EQ(op_weight(rows_desc(ZETHUS_OP_GELU_TANH, 7, 0)), 7.0 * kElementWeight);
}

ZT_TEST(paced_ops, no_operation_weighs_less_than_one_and_nothing_negative_is_counted) {
  ZT_CHECK_EQ(op_weight(rows_desc(ZETHUS_OP_ADD, 0, 0)), 1.0);
  ZT_CHECK_EQ(op_weight(rows_desc(ZETHUS_OP_ADD, -5, 8)), 1.0);
  // a convolution that reads past its input (a kernel longer than the input with no pad) has no positions
  ZT_CHECK_EQ(op_weight(conv_desc({2, 1, 1}, 4, 4, {5, 1, 1})), 1.0);
  ZT_CHECK_EQ(op_weight(conv_desc({1, 1, 1}, 0, 4, {1, 1, 1})), 1.0);
  // negative channels and extents are nothing, not a negative weight that would pay a window back
  ZT_CHECK_EQ(op_weight(conv_desc({4, 4, 4}, -4, 4, {1, 1, 1})), 1.0);
  ZT_CHECK_EQ(op_weight(conv_desc({-4, 4, 4}, 4, 4, {1, 1, 1})), 1.0);
  zethus_op_desc shuffle = make_op_desc();
  shuffle.kind = ZETHUS_OP_DEPTH_TO_SPACE;
  shuffle.extent[0] = 1;
  shuffle.extent[1] = 1;
  shuffle.extent[2] = -3;
  shuffle.channels_in = 8;
  ZT_CHECK_EQ(op_weight(shuffle), 1.0);
}

ZT_TEST(paced_ops, the_shape_of_a_pass_is_the_fnv1a_hash_of_the_name_of_its_place) {
  ZT_CHECK_EQ(shape_of(""), std::uint64_t{0xcbf29ce484222325ULL});
  ZT_CHECK_EQ(shape_of("a"), std::uint64_t{0xaf63dc4c8601ec8cULL});
  ZT_CHECK_EQ(shape_of("foobar"), std::uint64_t{0x85944171f73967e8ULL});
  ZT_CHECK(shape_of("inside the video VAE decode") != shape_of("inside the audio VAE decode"));
  ZT_CHECK_EQ(shape_of("inside the vocoder"), shape_of(std::string("inside the vocoder")));
}

// =================================================================================================================== Context::op

ZT_TEST(paced_ops, a_gate_is_asked_before_an_operation_and_told_after_it_and_the_operation_runs_between) {
  Rig rig;
  RecordingGate gate;
  ZT_CHECK(rig.ctx().op_gate() == nullptr);
  ZT_CHECK(rig.ctx().set_op_gate(&gate) == nullptr);
  ZT_CHECK(rig.ctx().op_gate() == &gate);
  ZT_CHECK_OK(rig.add());
  const std::string add = kind_text(ZETHUS_OP_ADD);
  ZT_CHECK_EQ(gate.events.size(), 2U);
  if (gate.events.size() == 2U) {
    ZT_CHECK_EQ(gate.events[0], "before:" + add);
    ZT_CHECK_EQ(gate.events[1], "after:" + add);
  }
  ZT_CHECK(rig.y_is_the_sum());
  ZT_CHECK_OK(rig.add());
  ZT_CHECK_EQ(gate.events.size(), 4U);
  ZT_CHECK(rig.ctx().set_op_gate(nullptr) == &gate);
  ZT_CHECK(rig.ctx().op_gate() == nullptr);
  ZT_CHECK_OK(rig.add());
  ZT_CHECK_EQ(gate.events.size(), 4U);  // a gate taken off is not asked
}

ZT_TEST(paced_ops, a_gate_that_refuses_an_operation_queues_nothing_and_is_not_told_after) {
  Rig rig;
  RecordingGate gate;
  rig.ctx().set_op_gate(&gate);
  gate.refuse_before = true;
  ZT_CHECK_ERR_MSG(rig.add(), Errc::Cancelled, "refused before");
  ZT_CHECK_EQ(gate.events.size(), 1U);  // asked, not told
  ZT_CHECK(rig.y_is_marked());          // and the operation did not run
  gate.refuse_before = false;
  ZT_CHECK_OK(rig.add());
  ZT_CHECK(rig.y_is_the_sum());
  ZT_CHECK_EQ(gate.events.size(), 3U);
  rig.ctx().set_op_gate(nullptr);
}

ZT_TEST(paced_ops, an_error_the_gate_gives_after_an_operation_is_what_the_operation_returns) {
  Rig rig;
  RecordingGate gate;
  rig.ctx().set_op_gate(&gate);
  gate.fail_after = true;
  ZT_CHECK_ERR_MSG(rig.add(), Errc::Internal, "failed after");
  ZT_CHECK(rig.y_is_the_sum());  // the operation stays queued
  ZT_CHECK_EQ(gate.events.size(), 2U);
  rig.ctx().set_op_gate(nullptr);
}

ZT_TEST(paced_ops, an_operation_that_fails_is_not_reported_to_the_gate_as_queued) {
  Rig rig;
  RecordingGate gate;
  rig.ctx().set_op_gate(&gate);
  zethus_op_desc bad = rig.add_desc();
  bad.rows = 0;  // refused by the plugin
  Result<Buffer> a = rig.ctx().allocate(Rig::kCount * sizeof(float));
  ZT_REQUIRE_OK(a);
  const std::array<BufferRef, 3> refs{BufferRef{&a.value(), 0}, BufferRef{&a.value(), 0}, BufferRef{&a.value(), 0}};
  const Status status = rig.ctx().op(bad, refs);
  ZT_CHECK(!status.ok());
  ZT_CHECK_EQ(gate.events.size(), 1U);  // asked once, never told
  if (!gate.events.empty()) ZT_CHECK_EQ(gate.events[0], "before:" + kind_text(ZETHUS_OP_ADD));
  rig.ctx().set_op_gate(nullptr);
}

ZT_TEST(paced_ops, the_gate_of_a_context_is_its_own_and_a_gate_asks_for_one_piece_unless_it_says_otherwise) {
  Rig first, second;
  RecordingGate gate;
  first.ctx().set_op_gate(&gate);
  ZT_CHECK(first.ctx().op_gate() == &gate);
  ZT_CHECK(second.ctx().op_gate() == nullptr);
  ZT_CHECK_OK(second.add());
  ZT_CHECK(gate.events.empty());
  struct Plain final : OpGate {
    Status before_op(const zethus_op_desc&) override { return {}; }
    Status after_op(const zethus_op_desc&) override { return {}; }
  } plain;
  ZT_CHECK_EQ(plain.slices_wanted(conv_weighing(1.0e9)), 1U);
  ZT_CHECK_EQ(static_cast<const OpGate&>(gate).slices_wanted(conv_weighing(1.0)), 5U);
  first.ctx().set_op_gate(nullptr);
}

// ===================================================================================================================== PacedOps

ZT_TEST(paced_ops, a_call_with_nothing_to_ask_and_no_bound_installs_nothing) {
  Rig rig;
  {
    PacedOps none(rig.ctx(), nullptr, -1.0, "nowhere");
    ZT_CHECK(!none.installed());
    ZT_CHECK(!none.pacing());
    ZT_CHECK(rig.ctx().op_gate() == nullptr);
  }
  const std::function<bool()> empty;  // a predicate with nothing in it is no cancel
  {
    PacedOps none(rig.ctx(), &empty, 30.0, "nowhere");
    ZT_CHECK(!none.installed());
    ZT_CHECK(!none.pacing());
    ZT_CHECK(rig.ctx().op_gate() == nullptr);
  }
  // with no cancel nothing is read, so nothing is bounded, whatever the option says
  {
    PacedOps none(rig.ctx(), nullptr, 30.0, "nowhere");
    ZT_CHECK(!none.installed());
    ZT_CHECK(!none.pacing());
    ZT_CHECK_EQ(none.target_ms(), 0.0);
  }
  ZT_CHECK_OK(rig.add());
  ZT_CHECK(rig.y_is_the_sum());
}

ZT_TEST(paced_ops, a_call_with_a_cancel_installs_a_gate_that_asks_and_paces_unless_the_bound_is_off) {
  Rig rig;
  const std::function<bool()> never = [] { return false; };
  {
    PacedOps paced(rig.ctx(), &never, 12.5, "somewhere");
    ZT_CHECK(paced.installed());
    ZT_CHECK(paced.pacing());
    ZT_CHECK_EQ(paced.target_ms(), 12.5);
    ZT_CHECK(rig.ctx().op_gate() == &paced);
  }
  ZT_CHECK(rig.ctx().op_gate() == nullptr);
  {
    PacedOps asks_only(rig.ctx(), &never, 0.0, "somewhere");  // the bound is off: the gate still asks
    ZT_CHECK(asks_only.installed());
    ZT_CHECK(!asks_only.pacing());
    ZT_CHECK_EQ(asks_only.target_ms(), 0.0);
    ZT_CHECK(rig.ctx().op_gate() == &asks_only);
  }
  ZT_CHECK(rig.ctx().op_gate() == nullptr);
  {
    PacedOps automatic(rig.ctx(), &never, -1.0, "somewhere");  // negative: the variable, else thirty (the variable is not set under test)
    ZT_CHECK(automatic.pacing());
    ZT_CHECK(automatic.target_ms() > 0.0);
  }
}

ZT_TEST(paced_ops, the_gate_asks_the_cancel_before_every_operation_and_names_the_place_it_asks_from) {
  Rig rig;
  std::uint32_t asks = 0;
  const char* seen = nullptr;
  const std::function<bool()> count = [&] {
    ++asks;
    seen = current_poll_site;
    return false;
  };
  current_poll_site = "somewhere else";
  PacedOps paced(rig.ctx(), &count, 0.0, "inside the test");
  ZT_CHECK_EQ(asks, 0U);  // constructing asks nothing
  for (std::uint32_t i = 1; i <= 4; ++i) {
    ZT_CHECK_OK(rig.add());
    ZT_CHECK_EQ(asks, i);
  }
  ZT_REQUIRE(seen != nullptr);
  ZT_CHECK_EQ(std::string(seen), "inside the test");
  ZT_CHECK_EQ(std::string(current_poll_site), "inside the test");
  ZT_CHECK(rig.y_is_the_sum());
}

ZT_TEST(paced_ops, a_yes_ends_the_operation_with_cancelled_and_names_the_place_and_nothing_after_it_is_queued) {
  Rig rig;
  std::uint32_t asks = 0;
  const std::function<bool()> third = [&] { return ++asks == 3U; };
  PacedOps paced(rig.ctx(), &third, 0.0, "inside the test");
  ZT_CHECK_OK(rig.add());
  ZT_CHECK_OK(rig.add());
  rig.mark();
  const Status cancelled = rig.add();
  ZT_CHECK_ERR_MSG(cancelled, Errc::Cancelled, "cancelled inside the test");
  ZT_CHECK_EQ(asks, 3U);
  ZT_CHECK(rig.y_is_marked());  // the third was not queued
  // the gate says no longer once the predicate does: it is the job's predicate that decides, and the gate asks again
  ZT_CHECK_OK(rig.add());
  ZT_CHECK_EQ(asks, 4U);
  ZT_CHECK(rig.y_is_the_sum());
}

ZT_TEST(paced_ops, a_gate_with_no_cancel_to_ask_does_not_touch_the_poll_site) {
  Rig rig;
  PacedOps paced(rig.ctx(), nullptr, 30.0, "inside the test");
  ZT_CHECK(!paced.installed());
  current_poll_site = "left alone";
  zethus_op_desc d = rig.add_desc();
  ZT_CHECK_OK(paced.before_op(d));
  ZT_CHECK_EQ(std::string(current_poll_site), "left alone");
}

ZT_TEST(paced_ops, a_gate_given_no_site_names_the_empty_one) {
  Rig rig;
  const std::function<bool()> never = [] { return false; };
  PacedOps paced(rig.ctx(), &never, 30.0, nullptr);
  current_poll_site = "left alone";
  zethus_op_desc d = rig.add_desc();
  ZT_CHECK_OK(paced.before_op(d));
  ZT_CHECK_EQ(std::string(current_poll_site), "");  // the place an ask names is a string, and a null one is the empty one
}

ZT_TEST(paced_ops, the_gate_put_back_is_the_one_that_was_found_and_finishing_twice_does_nothing) {
  Rig rig;
  RecordingGate outer;
  const std::function<bool()> never = [] { return false; };
  rig.ctx().set_op_gate(&outer);
  {
    PacedOps inner(rig.ctx(), &never, 0.0, "inside the test");
    ZT_CHECK(rig.ctx().op_gate() == &inner);
    ZT_CHECK_OK(rig.add());
    ZT_CHECK(outer.events.empty());  // the inner gate replaced the outer one while it was there
    inner.finish();
    ZT_CHECK(!inner.installed());
    ZT_CHECK(rig.ctx().op_gate() == &outer);
    inner.finish();  // a second time: nothing, in particular not the outer gate put back over something else
    ZT_CHECK(rig.ctx().op_gate() == &outer);
    RecordingGate other;
    rig.ctx().set_op_gate(&other);
    inner.finish();  // finished already: it leaves the gate that is there alone
    ZT_CHECK(rig.ctx().op_gate() == &other);
    rig.ctx().set_op_gate(&outer);
  }  // and the destructor, finished already, does the same
  ZT_CHECK(rig.ctx().op_gate() == &outer);
  ZT_CHECK_OK(rig.add());
  ZT_CHECK_EQ(outer.events.size(), 2U);
  rig.ctx().set_op_gate(nullptr);
}

ZT_TEST(paced_ops, gates_nest_and_each_puts_back_the_one_it_replaced) {
  Rig rig;
  const std::function<bool()> never = [] { return false; };
  PacedOps first(rig.ctx(), &never, 0.0, "first");
  ZT_CHECK(rig.ctx().op_gate() == &first);
  {
    PacedOps second(rig.ctx(), &never, 0.0, "second");
    ZT_CHECK(rig.ctx().op_gate() == &second);
    ZT_CHECK_OK(rig.add());
    ZT_CHECK_EQ(std::string(current_poll_site), "second");
  }
  ZT_CHECK(rig.ctx().op_gate() == &first);
  ZT_CHECK_OK(rig.add());
  ZT_CHECK_EQ(std::string(current_poll_site), "first");
}

ZT_TEST(paced_ops, a_gate_goes_with_its_context_when_the_context_is_moved_and_the_one_moved_from_has_none) {
  RecordingGate gate;
  Context first = mock_context();
  first.set_op_gate(&gate);
  Context moved = std::move(first);
  ZT_CHECK(moved.op_gate() == &gate);
  ZT_CHECK(first.op_gate() == nullptr);  // NOLINT: a moved-from context says it has none
  RecordingGate stray;
  ZT_CHECK(first.set_op_gate(&stray) == nullptr);  // NOLINT: no gate can be put on it, and what it says it replaced is nothing
  ZT_CHECK(first.op_gate() == nullptr);            // NOLINT
  ZT_CHECK(moved.op_gate() == &gate);              // and the context the gate went to is as it was
  // by assignment the target takes the source's, and the one it had is gone with its state
  RecordingGate other;
  Context target = mock_context();
  target.set_op_gate(&other);
  target = std::move(moved);
  ZT_CHECK(target.op_gate() == &gate);
  ZT_CHECK(moved.op_gate() == nullptr);  // NOLINT
  target.set_op_gate(nullptr);
}

// ============================================================================================================== slices wanted

ZT_TEST(paced_ops, an_operation_is_cut_into_pieces_of_half_a_window_from_the_cost_the_pass_has_learned) {
  Rig rig;
  Clock clock;
  const std::function<bool()> never = [] { return false; };
  PacedOps paced(rig.ctx(), &never, 30.0, "inside the test", clock.fn());
  ZT_REQUIRE(paced.pacing());
  const zethus_op_desc probe = conv_weighing(1.0e6);

  // nothing learned: nothing to say how long it will take, so it is not cut, however large
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.0e12)), 1U);

  // a first operation of weight 1e6 takes 10 ms: 1e-5 ms a unit, learned at once (the first of a pass is drained alone to learn it)
  clock.advance_ms(10.0);
  ZT_CHECK_OK(paced.after_op(probe));
  ZT_CHECK_EQ(paced.stats().drains, 1U);
  ZT_CHECK_NEAR(paced.pacer().learned_unit_ms(shape_of("inside the test")), 1e-5, 1e-12);

  // a piece is half the target, 15 ms, 1.5e6 of weight: what fits is whole, what does not is cut into as many as it takes
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.0e6)), 1U);   // 10 ms
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.4e6)), 1U);   // 14 ms
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.6e6)), 2U);   // 16 ms
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(2.9e6)), 2U);   // 29 ms
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(3.1e6)), 3U);   // 31 ms
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(4.6e6)), 4U);   // 46 ms
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.0e7)), 7U);   // 100 ms
  // never more than a window of a hundred pieces has stopped being a unit
  ZT_CHECK_EQ(PacedOps::kMaxSlices, 64U);
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.0e9)), 64U);
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.0e12)), 64U);
  // an operation of another kind is weighed by its elements: 1e5 rows of 10 columns at 16 a element is 1.6e7, 160 ms
  ZT_CHECK_EQ(paced.slices_wanted(rows_desc(ZETHUS_OP_ADD, 100000, 10)), 11U);
}

ZT_TEST(paced_ops, the_cost_learned_is_the_cost_per_unit_of_weight_so_a_heavier_operation_is_cut_finer) {
  Rig rig;
  Clock clock;
  const std::function<bool()> never = [] { return false; };
  PacedOps paced(rig.ctx(), &never, 30.0, "inside the test", clock.fn());
  clock.advance_ms(20.0);
  ZT_CHECK_OK(paced.after_op(conv_weighing(2.0e6)));  // 1e-5 ms a unit again, from a different operation
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.6e6)), 2U);
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(3.1e6)), 3U);
  // a card half as fast: the next window shows 2e-5 a unit, believed at once, and the same operations are cut finer
  clock.advance_ms(40.0);
  ZT_CHECK_OK(paced.after_op(conv_weighing(2.0e6)));
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(1.6e6)), 3U);  // 32 ms
}

ZT_TEST(paced_ops, a_gate_that_does_not_pace_or_has_no_window_wants_nothing_cut) {
  Rig rig;
  const std::function<bool()> never = [] { return false; };
  PacedOps off(rig.ctx(), &never, 0.0, "inside the test");
  ZT_CHECK_EQ(off.slices_wanted(conv_weighing(1.0e12)), 1U);
  PacedOps none(rig.ctx(), nullptr, 30.0, "inside the test");
  ZT_CHECK_EQ(none.slices_wanted(conv_weighing(1.0e12)), 1U);
  ZT_CHECK_OK(none.after_op(conv_weighing(1.0e6)));  // inert: told, it does nothing
  ZT_CHECK_EQ(none.stats().units, 0U);
  ZT_CHECK_EQ(off.stats().units, 0U);
}

// =============================================================================================================== a whole pass

ZT_TEST(paced_ops, a_pass_through_the_context_drains_the_device_each_window_and_counts_the_last_when_it_finishes) {
  Rig rig;
  Clock clock;
  const std::function<bool()> never = [] { return false; };
  PacedOps paced(rig.ctx(), &never, 30.0, "inside the test", clock.fn());
  // every operation is 1 ms of the device's time: the first is drained alone to learn that, and each window after it holds the 30 that fit the target
  constexpr std::uint32_t kOps = 200;
  for (std::uint32_t i = 0; i < kOps; ++i) {
    clock.advance_ms(1.0);
    ZT_REQUIRE_OK(rig.add());
  }
  ZT_CHECK_EQ(paced.stats().units, kOps);
  ZT_CHECK_EQ(paced.stats().drains, 7U);  // after units 1, 31, 61, 91, 121, 151, 181
  paced.finish();                          // the last window, of 19 units, is counted
  ZT_CHECK_EQ(paced.stats().drains, 7U);   // by being closed, not drained: the host waits for the device there anyway
  ZT_CHECK_NEAR(paced.stats().longest_window_ms, 30.0, 1e-6);
  ZT_CHECK_NEAR(paced.pacer().learned_unit_ms(shape_of("inside the test")), 1.0 / static_cast<double>(op_weight(rig.add_desc())), 1e-12);
  ZT_CHECK(rig.ctx().op_gate() == nullptr);
  ZT_CHECK(rig.y_is_the_sum());
}

ZT_TEST(paced_ops, finish_gives_the_pass_back_with_its_last_window_counted_in_it) {
  Rig rig;
  Clock clock;
  const std::function<bool()> never = [] { return false; };
  PacedOps paced(rig.ctx(), &never, 30.0, "inside the test", clock.fn());
  for (std::uint32_t i = 0; i < 4; ++i) {
    clock.advance_ms(1.0);
    ZT_REQUIRE_OK(rig.add());
  }
  ZT_CHECK_EQ(paced.stats().drains, 1U);  // the first was drained alone, to learn what it costs; the three after it are one window, still open
  ZT_CHECK_NEAR(paced.stats().longest_window_ms, 1.0, 1e-6);
  clock.advance_ms(250.0);  // the device ran on after the last operation until the host saw it idle: the longest window of the pass is its last
  const RunAheadPacer::Stats& pass = paced.finish();
  ZT_CHECK(&pass == &paced.stats());
  ZT_CHECK_EQ(pass.units, 4U);
  ZT_CHECK_EQ(pass.drains, 1U);  // the last window is closed, not drained
  ZT_CHECK_NEAR(pass.longest_window_ms, 253.0, 1e-6);  // from the drain at 1 ms to the end at 254 ms
  ZT_CHECK(&paced.finish() == &pass);  // again: the same account, nothing more in it
  ZT_CHECK_NEAR(paced.finish().longest_window_ms, 253.0, 1e-6);
  ZT_CHECK_EQ(paced.finish().units, 4U);
}

ZT_TEST(paced_ops, a_pass_that_is_finished_wants_nothing_cut_though_it_has_learned_what_things_cost) {
  Rig rig;
  Clock clock;
  const std::function<bool()> never = [] { return false; };
  PacedOps paced(rig.ctx(), &never, 30.0, "inside the test", clock.fn());
  clock.advance_ms(10.0);
  ZT_CHECK_OK(paced.after_op(conv_weighing(1.0e6)));  // 1e-5 ms a unit, learned
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(3.1e6)), 3U);
  paced.finish();
  ZT_CHECK(!paced.pacing());
  ZT_CHECK_NEAR(paced.pacer().learned_unit_ms(shape_of("inside the test")), 1e-5, 1e-12);  // it still knows ...
  ZT_CHECK_EQ(paced.slices_wanted(conv_weighing(3.1e6)), 1U);                              // ... and the pass is over
}

ZT_TEST(paced_ops, a_cancel_in_the_middle_of_a_pass_leaves_the_units_before_it_counted_and_none_after) {
  Rig rig;
  Clock clock;
  std::uint32_t asks = 0;
  const std::function<bool()> at_fortieth = [&] { return ++asks == 40U; };
  PacedOps paced(rig.ctx(), &at_fortieth, 30.0, "inside the test", clock.fn());
  std::uint32_t queued = 0;
  Status last;
  for (std::uint32_t i = 0; i < 100; ++i) {
    clock.advance_ms(1.0);
    last = rig.add();
    if (!last.ok()) break;
    ++queued;
  }
  ZT_CHECK_ERR(last, Errc::Cancelled);
  ZT_CHECK_EQ(queued, 39U);
  ZT_CHECK_EQ(paced.stats().units, 39U);
  ZT_CHECK_EQ(asks, 40U);
}
