// CPU mock tests of the device UniPC sampler; no GPU/checkpoint required.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "wan22_sampler_golden.hpp"
#include "zethus/core/wan22_device_sampler.hpp"
#include "zethus/models/wan22_sampler.hpp"
#include "zt_test.hpp"

using namespace zethus;
namespace wan = zethus::models::wan22;
using Sampler = zethus::wan22::Wan22DeviceSampler;
using Options = zethus::wan22::SamplerDeviceOptions;
using Callbacks = zethus::wan22::DeviceCallbacks;

namespace {

host::Context mock_context() {
  static const auto plugin = host::Plugin::load(host::plugin_path(ZETHUS_BIN_DIR, "mock"));
  ZT_REQUIRE_OK(plugin);
  auto ctx = plugin->create_context();
  ZT_REQUIRE_OK(ctx);
  return std::move(ctx).value();
}

Status velocity(const wan::SamplerStep& step, bool negative, host::BufferRef latent,
                host::BufferRef out, const std::function<bool()>& /*cancel*/) {
  auto n = static_cast<std::size_t>(latent.buffer->size_bytes() / sizeof(float));
  std::vector<float> x(n), y(n);
  ZT_REQUIRE_OK(mock_context().download(*latent.buffer, latent.offset_bytes, std::as_writable_bytes(std::span<float>(x))));
  for (std::size_t i = 0; i < n; ++i)
    y[i] = x[i] * (step.expert == wan::Component::Low ? 0.15f : 0.1f) + step.sigma * 0.03f +
           static_cast<float>(i) * 0.007f + (negative ? -0.07f : 0.11f);
  ZT_REQUIRE_OK(mock_context().upload(*out.buffer, out.offset_bytes, std::as_bytes(std::span<const float>(y))));
  return {};
}

// A velocity that reads/writes device buffers through the context the sampler owns.
struct DeviceVelocity {
  host::Context* ctx;
  Status operator()(const wan::SamplerStep& step, bool negative, host::BufferRef latent,
                    host::BufferRef out, const std::function<bool()>& /*cancel*/) const {
    const auto n = static_cast<std::size_t>(latent.buffer->size_bytes() / sizeof(float));
    std::vector<float> x(n), y(n);
    ZT_REQUIRE_OK(ctx->download(*latent.buffer, latent.offset_bytes, std::as_writable_bytes(std::span<float>(x))));
    for (std::size_t i = 0; i < n; ++i)
      y[i] = x[i] * (step.expert == wan::Component::Low ? 0.15f : 0.1f) + step.sigma * 0.03f +
             static_cast<float>(i) * 0.007f + (negative ? -0.07f : 0.11f);
    ZT_REQUIRE_OK(ctx->upload(*out.buffer, out.offset_bytes, std::as_bytes(std::span<const float>(y))));
    return {};
  }
};

std::vector<float> fetch(host::Context& ctx, host::BufferRef ref, std::size_t n) {
  ZT_REQUIRE(ref.buffer);
  std::vector<float> v(n);
  ZT_REQUIRE_OK(ctx.download(*ref.buffer, ref.offset_bytes, std::as_writable_bytes(std::span<float>(v))));
  return v;
}

void near(std::span<const float> a, std::span<const float> b, double tol = 2e-6) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    ZT_CHECK(std::isfinite(a[i]));
    ZT_CHECK_NEAR(a[i], b[i], tol);
  }
}

Sampler create(host::Context& ctx, wan::SamplerConfig config, std::uint64_t n, Options o = {}) {
  auto s = Sampler::create(ctx, config, n, o);
  ZT_REQUIRE_OK(s);
  return std::move(s).value();
}

}  // namespace

ZT_TEST(wan22_device_sampler, host_run_matches_vendored_golden_trace) {
  auto ctx = mock_context();
  for (const auto& golden : wan22_sampler_golden::cases) {
    const auto n = golden.initial.size();
    auto sampler = create(ctx, golden.config, n);
    ZT_CHECK(!sampler.last_output().buffer);
    ZT_CHECK_EQ(sampler.fixed_elements(), n);
    DeviceVelocity vel{&ctx};
    Callbacks cb;
    cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
      return vel(step, neg, lat, out, cancel);
    };
    std::size_t completed = 0;
    cb.progress = [&](const wan::SamplerStep& step, host::BufferRef lat) {
      ZT_CHECK_EQ(step.index, completed);
      auto x = fetch(ctx, lat, n);
      near(x, golden.trace[step.index]);
      ++completed;
    };
    auto result = sampler.run(golden.initial, cb);
    ZT_REQUIRE_OK(result);
    ZT_CHECK_EQ(completed, golden.config.steps);
    near(*result, golden.trace.back());
    near(fetch(ctx, sampler.last_output(), n), golden.trace.back());
  }
}

ZT_TEST(wan22_device_sampler, device_run_matches_host_run) {
  auto ctx = mock_context();
  const auto& golden = wan22_sampler_golden::cases[0];
  const auto n = golden.initial.size();
  auto sampler = create(ctx, golden.config, n);
  DeviceVelocity vel{&ctx};
  Callbacks cb;
  cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
    return vel(step, neg, lat, out, cancel);
  };
  auto host_result = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(host_result);
  auto input_buf = ctx.allocate(n * sizeof(float));
  ZT_REQUIRE_OK(input_buf);
  ZT_REQUIRE_OK(ctx.upload(*input_buf, 0, std::as_bytes(std::span<const float>(golden.initial))));
  ZT_REQUIRE_OK(sampler.run_device({&*input_buf, 0}, cb));
  near(fetch(ctx, sampler.last_output(), n), *host_result);
}

ZT_TEST(wan22_device_sampler, create_rejects_invalid_config_and_budget) {
  auto ctx = mock_context();
  const auto baseline = ctx.allocation_stats().allocations;
  wan::SamplerConfig bad;
  bad.steps = 0;
  ZT_CHECK_ERR(Sampler::create(ctx, bad, 7), Errc::InvalidArgument);
  ZT_CHECK_ERR(Sampler::create(ctx, {16, 5.0, 900, 3.5f, 2.0f}, 0), Errc::InvalidArgument);
  Options tiny;
  tiny.budget_bytes = 1;
  ZT_CHECK_ERR(Sampler::create(ctx, {16, 5.0, 900, 3.5f, 2.0f}, 7, tiny), Errc::LimitExceeded);
  Options elems;
  elems.max_elements = 4;
  ZT_CHECK_ERR(Sampler::create(ctx, {16, 5.0, 900, 3.5f, 2.0f}, 7, elems), Errc::LimitExceeded);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, baseline);
}

ZT_TEST(wan22_device_sampler, cancellation_preserves_published_and_retry_is_fresh) {
  auto ctx = mock_context();
  const auto& golden = wan22_sampler_golden::cases[0];
  const auto n = golden.initial.size();
  auto sampler = create(ctx, golden.config, n);
  DeviceVelocity vel{&ctx};
  Callbacks cb;
  cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
    return vel(step, neg, lat, out, cancel);
  };
  auto baseline = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(baseline);
  const auto saved = fetch(ctx, sampler.last_output(), n);
  std::size_t asks = 0;
  auto success = sampler.run(golden.initial, cb, [&] { ++asks; return false; });
  ZT_REQUIRE_OK(success);
  ZT_REQUIRE(asks > 10u);
  const auto allocations = ctx.allocation_stats().allocations;
  for (std::size_t stop = 1; stop <= asks; ++stop) {
    std::size_t asked = 0;
    auto cancelled = sampler.run(golden.initial, cb, [&] { return ++asked == stop; });
    ZT_CHECK_ERR(cancelled, Errc::Cancelled);
    auto published = fetch(ctx, sampler.last_output(), n);
    ZT_CHECK(std::memcmp(published.data(), saved.data(), n * sizeof(float)) == 0);
  }
  auto retry = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(retry);
  near(*retry, *success);
  ZT_CHECK_EQ(ctx.allocation_stats().allocations, allocations);
}

ZT_TEST(wan22_device_sampler, callback_exception_returns_internal_not_rethrow) {
  auto ctx = mock_context();
  const auto& golden = wan22_sampler_golden::cases[0];
  const auto n = golden.initial.size();
  auto sampler = create(ctx, golden.config, n);
  DeviceVelocity vel{&ctx};
  Callbacks cb;
  cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
    return vel(step, neg, lat, out, cancel);
  };
  auto baseline = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(baseline);
  const auto saved = fetch(ctx, sampler.last_output(), n);
  Callbacks throwing;
  throwing.denoise = [](const auto&, bool, auto, auto, const auto&) -> Status {
    throw std::runtime_error("callback failure");
  };
  auto thrown = sampler.run(golden.initial, throwing);
  ZT_CHECK_ERR(thrown, Errc::Internal);
  auto published = fetch(ctx, sampler.last_output(), n);
  ZT_CHECK(std::memcmp(published.data(), saved.data(), n * sizeof(float)) == 0);
  auto retry = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(retry);
  near(*retry, *baseline);
}

ZT_TEST(wan22_device_sampler, nonfinite_initial_and_velocity_are_rejected) {
  auto ctx = mock_context();
  const auto& golden = wan22_sampler_golden::cases[0];
  const auto n = golden.initial.size();
  auto sampler = create(ctx, golden.config, n);
  DeviceVelocity vel{&ctx};
  Callbacks cb;
  cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
    return vel(step, neg, lat, out, cancel);
  };
  auto baseline = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(baseline);
  const auto saved = fetch(ctx, sampler.last_output(), n);
  auto bad_initial = golden.initial;
  bad_initial[0] = std::numeric_limits<float>::quiet_NaN();
  ZT_CHECK_ERR(sampler.run(bad_initial, cb), Errc::InvalidArgument);
  ZT_CHECK(std::memcmp(fetch(ctx, sampler.last_output(), n).data(), saved.data(), n * sizeof(float)) == 0);
  Callbacks nan_vel;
  nan_vel.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) -> Status {
    ZT_REQUIRE_OK(vel(step, neg, lat, out, cancel));
    float nan = std::numeric_limits<float>::quiet_NaN();
    ZT_REQUIRE_OK(ctx.upload(*out.buffer, out.offset_bytes, std::as_bytes(std::span<const float>(&nan, 1))));
    return {};
  };
  ZT_CHECK_ERR(sampler.run(golden.initial, nan_vel), Errc::Corrupt);
  ZT_CHECK(std::memcmp(fetch(ctx, sampler.last_output(), n).data(), saved.data(), n * sizeof(float)) == 0);
}

ZT_TEST(wan22_device_sampler, device_initial_rejects_alias_misalignment_and_foreign) {
  auto ctx = mock_context();
  const auto& golden = wan22_sampler_golden::cases[0];
  const auto n = golden.initial.size();
  auto sampler = create(ctx, golden.config, n);
  DeviceVelocity vel{&ctx};
  Callbacks cb;
  cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
    return vel(step, neg, lat, out, cancel);
  };
  ZT_CHECK_ERR(sampler.run_device({}, cb), Errc::InvalidArgument);
  auto buf = ctx.allocate(n * sizeof(float));
  ZT_REQUIRE_OK(buf);
  ZT_REQUIRE_OK(ctx.upload(*buf, 0, std::as_bytes(std::span<const float>(golden.initial))));
  ZT_CHECK_ERR(sampler.run_device({&*buf, 1}, cb), Errc::InvalidArgument);
  ZT_CHECK_ERR(sampler.run_device({&*buf, buf->size_bytes()}, cb), Errc::InvalidArgument);
  auto foreign_ctx = mock_context();
  auto foreign = foreign_ctx.allocate(n * sizeof(float));
  ZT_REQUIRE_OK(foreign);
  ZT_CHECK(!sampler.run_device({&*foreign, 0}, cb));
}

ZT_TEST(wan22_device_sampler, move_ownership_and_serial_rejection) {
  auto ctx = mock_context();
  const auto& golden = wan22_sampler_golden::cases[0];
  const auto n = golden.initial.size();
  auto sampler = create(ctx, golden.config, n);
  DeviceVelocity vel{&ctx};
  Callbacks cb;
  cb.denoise = [&](const auto& step, bool neg, auto lat, auto out, const auto& cancel) {
    return vel(step, neg, lat, out, cancel);
  };
  auto result = sampler.run(golden.initial, cb);
  ZT_REQUIRE_OK(result);
  const auto saved = fetch(ctx, sampler.last_output(), n);
  Sampler moved(std::move(sampler));
  ZT_CHECK(!sampler.last_output().buffer);
  ZT_CHECK_ERR(sampler.run(golden.initial, cb), Errc::InvalidHandle);
  near(fetch(ctx, moved.last_output(), n), saved);
  auto retry = moved.run(golden.initial, cb);
  ZT_REQUIRE_OK(retry);
  near(*retry, *result);
  ZT_CHECK_EQ(moved.fixed_elements(), n);
  ZT_CHECK(moved.allocated_bytes() > 0);
}