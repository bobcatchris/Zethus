#include "zethus/core/wan22_device_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

namespace zethus::wan22 {
namespace {
using Ref = host::BufferRef;
constexpr std::uint64_t kMaxElements = 0x7fffffff;
constexpr std::uint64_t kFiniteColumns = 4096;
constexpr std::size_t kTensorCount = 14;
enum Coefficient : std::size_t {
  Sigma, Guidance, CorrectRatio, CorrectWeight, CorrectRk, RhoOld, RhoCurrent,
  PredictRatio, PredictWeight, PredictRk, CoefficientCount
};
constexpr std::size_t kNegate = 0, kZero = 1, kHalf = 2, kConstants = 3;
struct StepPlan {
  std::array<float, CoefficientCount> values{};
  bool correct_second{false}, predict_second{false};
};
struct Plan {
  std::vector<SamplerStep> schedule;
  std::vector<StepPlan> steps;
  std::vector<float> coefficients;
};
Error invalid(const char* text) {
  return make_error(Errc::InvalidArgument, std::string("Wan 2.2 device sampler: ") + text);
}
Status checkpoint(const std::function<bool()>& cancel) {
  if (cancel && cancel()) return make_error(Errc::Cancelled, "Wan 2.2 device sampler: cancelled");
  return {};
}
float log_snr(float sigma) { return std::log(1.0f - sigma) - std::log(sigma); }
struct Update { float ratio, weight, h, phi; };
Update update(float from, float to) {
  const float h = log_snr(to) - log_snr(from);
  const float phi = std::expm1(-h);
  return {to / from, -(1.0f - to) * phi, h, phi};
}
bool valid_update(const Update& u) {
  return std::isfinite(u.ratio) && std::isfinite(u.weight) && std::isfinite(u.h) &&
         std::isfinite(u.phi) && u.h != 0.0f && u.phi != 0.0f;
}
Result<Plan> make_plan(const SamplerConfig& config) {
  auto schedule = models::wan22::sampler_schedule(config);
  if (!schedule) return std::move(schedule).take_error();
  Plan plan;
  plan.schedule = std::move(schedule).value();
  plan.steps.resize(config.steps);
  plan.coefficients = {-1.0f, 0.0f, 0.5f};
  std::uint32_t last_order = 1;
  for (const auto& step : plan.schedule) {
    auto& p = plan.steps[step.index];
    p.values[Sigma] = step.sigma;
    p.values[Guidance] = step.guidance;
    p.values[CorrectRk] = p.values[PredictRk] = 1.0f;
    p.values[RhoCurrent] = 0.5f;
    if (!std::isfinite(log_snr(step.sigma))) return invalid("non-finite log SNR");
    if (step.index > 0) {
      const float from = plan.schedule[step.index - 1].sigma;
      const Update c = update(from, step.sigma);
      if (!valid_update(c)) return invalid("degenerate corrector coefficients");
      p.values[CorrectRatio] = c.ratio;
      p.values[CorrectWeight] = c.weight;
      p.correct_second = last_order == 2;
      if (p.correct_second) {
        const float rk = (log_snr(plan.schedule[step.index - 2].sigma) - log_snr(from)) / c.h;
        const float hh = -c.h;
        const float phi2 = c.phi / hh - 1.0f;
        const float b1 = phi2 / c.phi;
        const float b2 = 2.0f * (phi2 / hh - 0.5f) / c.phi;
        if (!std::isfinite(rk) || rk == 0.0f || rk == 1.0f || !std::isfinite(phi2) ||
            !std::isfinite(b1) || !std::isfinite(b2)) return invalid("degenerate corrector history coefficients");
        const float rho_old = (b2 - b1) / (rk - 1.0f);
        p.values[CorrectRk] = rk;
        p.values[RhoOld] = rho_old;
        p.values[RhoCurrent] = b1 - rho_old;
      }
    }
    last_order = std::min({2u, step.index + 1, config.steps - step.index});
    if (step.sigma_next != 0.0f) {
      const Update u = update(step.sigma, step.sigma_next);
      if (!valid_update(u)) return invalid("degenerate predictor coefficients");
      p.values[PredictRatio] = u.ratio;
      p.values[PredictWeight] = u.weight;
      p.predict_second = last_order == 2;
      if (p.predict_second) {
        const float rk = (log_snr(plan.schedule[step.index - 1].sigma) - log_snr(step.sigma)) / u.h;
        if (!std::isfinite(rk) || rk == 0.0f) return invalid("degenerate predictor history coefficient");
        p.values[PredictRk] = rk;
      }
    }
    for (float value : p.values) if (!std::isfinite(value)) return invalid("non-finite scalar coefficient");
    plan.coefficients.insert(plan.coefficients.end(), p.values.begin(), p.values.end());
  }
  return plan;
}
zethus_op_desc row_op(zethus_op_kind kind, std::uint64_t rows, std::uint64_t cols = 1) {
  auto d = host::make_op_desc();
  d.kind = kind; d.dtype = ZETHUS_DTYPE_F32; d.rows = static_cast<std::int64_t>(rows);
  d.cols = static_cast<std::int64_t>(cols);
  if (kind == ZETHUS_OP_ROW_NORM) { d.flags = ZETHUS_ROWNORM_WEIGHT; d.aux_dtype = ZETHUS_DTYPE_F32; }
  if (kind == ZETHUS_OP_CONVERT_ROWS || kind == ZETHUS_OP_DIV_ROWS) d.aux_dtype = ZETHUS_DTYPE_F32;
  if (kind == ZETHUS_OP_FINITE_ROWS) d.aux_dtype = ZETHUS_DTYPE_I32;
  return d;
}
Status check_op(host::Context& ctx, const zethus_op_desc& d) {
  zethus_error error; zethus_error_init(&error);
  const auto status = ctx.api().op_check(&d, &error);
  if (status != ZETHUS_OK) return host::abi_error("op_check", status, error);
  return {};
}
Status check_ref(Ref r, std::uint64_t bytes) {
  if (!r.buffer || !r.buffer->raw() || r.offset_bytes % sizeof(float) != 0 ||
      r.buffer->base_offset() % sizeof(float) != 0 || r.offset_bytes > r.buffer->size_bytes() ||
      bytes > r.buffer->size_bytes() - r.offset_bytes ||
      r.buffer->base_offset() > std::numeric_limits<std::uint64_t>::max() - r.offset_bytes)
    return invalid("invalid initial device range or alignment");
  return {};
}
struct BusyGuard {
  bool& busy;
  explicit BusyGuard(bool& value) : busy(value) { busy = true; }
  ~BusyGuard() { busy = false; }
};
}  // namespace

#define WAN22_TRY(expression) do { auto status = (expression); if (!status) return status; } while (false)

struct Wan22DeviceSampler::Impl {
  host::Context* ctx;
  std::uint64_t elements, bytes, owned_bytes;
  Plan plan;
  enum Slot : std::size_t {
    X, Positive, Negative, Current, Previous, Older, LastSample, Next, A, B, Delta, Zero, HostInitial, Published, Count
  };
  static_assert(Count == kTensorCount);
  std::array<std::optional<host::Buffer>, Count> tensors;
  std::optional<host::Buffer> coefficients, flags;
  std::vector<std::int32_t> host_flags;
  std::optional<Error> poison;
  bool published{false}, busy{false};

  Impl(host::Context& context, std::uint64_t n, std::uint64_t allocation, Plan p)
      : ctx(&context), elements(n), bytes(n * sizeof(float)), owned_bytes(allocation), plan(std::move(p)),
        host_flags(static_cast<std::size_t>((n + kFiniteColumns - 1) / kFiniteColumns)) {}
  ~Impl() { (void)ctx->synchronize(); }
  Ref ref(Slot slot) const { return {&*tensors[slot], 0}; }
  Ref scalar(std::size_t offset) const { return {&*coefficients, offset * sizeof(float)}; }
  Ref scalar(const SamplerStep& step, Coefficient c) const {
    return scalar(kConstants + static_cast<std::size_t>(step.index) * CoefficientCount + c);
  }

  Status initialize(const std::function<bool()>& cancel) {
    for (auto& tensor : tensors) {
      WAN22_TRY(checkpoint(cancel));
      auto b = ctx->allocate(bytes);
      if (!b) return std::move(b).take_error();
      tensor.emplace(std::move(b).value());
      WAN22_TRY(checkpoint(cancel));
    }
    WAN22_TRY(checkpoint(cancel));
    auto c = ctx->allocate(plan.coefficients.size() * sizeof(float));
    if (!c) return std::move(c).take_error();
    coefficients.emplace(std::move(c).value());
    WAN22_TRY(checkpoint(cancel));
    auto f = ctx->allocate(host_flags.size() * sizeof(std::int32_t));
    if (!f) return std::move(f).take_error();
    flags.emplace(std::move(f).value());
    WAN22_TRY(checkpoint(cancel));
    WAN22_TRY(ctx->upload(*coefficients, 0, std::as_bytes(std::span<const float>(plan.coefficients))));
    WAN22_TRY(checkpoint(cancel));
    WAN22_TRY(ctx->synchronize());
    return checkpoint(cancel);
  }
  Status emit(const zethus_op_desc& d, std::initializer_list<Ref> refs, const std::function<bool()>& cancel) {
    WAN22_TRY(checkpoint(cancel));
    WAN22_TRY(ctx->op(d, std::span<const Ref>(refs.begin(), refs.size())));
    return checkpoint(cancel);
  }
  Status copy(Ref x, Ref y, const std::function<bool()>& cancel) {
    return emit(row_op(ZETHUS_OP_CONVERT_ROWS, elements), {x, y}, cancel);
  }
  Status scale(Ref x, Ref coefficient, Ref y, const std::function<bool()>& cancel) {
    return emit(row_op(ZETHUS_OP_ROW_NORM, elements), {x, y, coefficient}, cancel);
  }
  Status add(Ref x, Ref y, Ref out, const std::function<bool()>& cancel) {
    return emit(row_op(ZETHUS_OP_ADD, elements), {x, y, out}, cancel);
  }
  Status subtract(Ref x, Ref y, Ref out, const std::function<bool()>& cancel) {
    WAN22_TRY(scale(y, scalar(kNegate), ref(B), cancel));
    return add(x, ref(B), out, cancel);
  }
  Status divide(Ref x, Ref divisor, Ref y, const std::function<bool()>& cancel) {
    return emit(row_op(ZETHUS_OP_DIV_ROWS, elements), {x, y, divisor}, cancel);
  }
  Status finite(Ref x, Errc error, const char* text, const std::function<bool()>& cancel) {
    WAN22_TRY(checkpoint(cancel));
    const auto full_rows = elements / kFiniteColumns, remainder = elements % kFiniteColumns;
    if (full_rows) WAN22_TRY(emit(row_op(ZETHUS_OP_FINITE_ROWS, full_rows, kFiniteColumns), {x, {&*flags, 0}}, cancel));
    if (remainder) {
      Ref tail{x.buffer, x.offset_bytes + full_rows * kFiniteColumns * sizeof(float)};
      WAN22_TRY(emit(row_op(ZETHUS_OP_FINITE_ROWS, 1, remainder),
                     {tail, {&*flags, full_rows * sizeof(std::int32_t)}}, cancel));
    }
    WAN22_TRY(checkpoint(cancel));
    WAN22_TRY(ctx->synchronize());
    WAN22_TRY(checkpoint(cancel));
    WAN22_TRY(ctx->download(*flags, 0, std::as_writable_bytes(std::span<std::int32_t>(host_flags))));
    WAN22_TRY(checkpoint(cancel));
    if (!std::all_of(host_flags.begin(), host_flags.end(), [](auto flag) { return flag == 1; }))
      return make_error(error, std::string("Wan 2.2 device sampler: ") + text);
    return checkpoint(cancel);
  }
  Status execute(Ref initial, const DeviceCallbacks& callbacks, const std::function<bool()>& cancel) {
    WAN22_TRY(finite(initial, Errc::InvalidArgument, "non-finite initial latent", cancel));
    WAN22_TRY(copy(initial, ref(X), cancel));
    // Squaring signed zeros yields the reference's literal positive-zero first-order delta.
    WAN22_TRY(scale(ref(X), scalar(kZero), ref(Zero), cancel));
    WAN22_TRY(emit(row_op(ZETHUS_OP_MUL, elements), {ref(Zero), ref(Zero), ref(A)}, cancel));
    WAN22_TRY(copy(ref(A), ref(Zero), cancel));
    for (const auto& step : plan.schedule) {
      const auto& p = plan.steps[step.index];
      WAN22_TRY(checkpoint(cancel));
      WAN22_TRY(callbacks.denoise(step, false, ref(X), ref(Positive), cancel));
      WAN22_TRY(checkpoint(cancel));
      WAN22_TRY(finite(ref(Positive), Errc::Corrupt, "non-finite positive velocity", cancel));
      if (step.guidance != 1.0f) {
        WAN22_TRY(checkpoint(cancel));
        WAN22_TRY(callbacks.denoise(step, true, ref(X), ref(Negative), cancel));
        WAN22_TRY(checkpoint(cancel));
        WAN22_TRY(finite(ref(Negative), Errc::Corrupt, "non-finite negative velocity", cancel));
        WAN22_TRY(subtract(ref(Positive), ref(Negative), ref(A), cancel));
        WAN22_TRY(scale(ref(A), scalar(step, Guidance), ref(A), cancel));
        WAN22_TRY(add(ref(Negative), ref(A), ref(Positive), cancel));
      }
      WAN22_TRY(scale(ref(Positive), scalar(step, Sigma), ref(A), cancel));
      WAN22_TRY(subtract(ref(X), ref(A), ref(Current), cancel));
      if (step.index > 0) {
        Ref delta = ref(Zero);
        if (p.correct_second) {
          WAN22_TRY(subtract(ref(Older), ref(Previous), ref(A), cancel));
          WAN22_TRY(divide(ref(A), scalar(step, CorrectRk), ref(Delta), cancel));
          delta = ref(Delta);
        }
        WAN22_TRY(subtract(ref(Current), ref(Previous), ref(A), cancel));
        WAN22_TRY(scale(delta, scalar(step, RhoOld), ref(B), cancel));
        WAN22_TRY(scale(ref(A), scalar(step, RhoCurrent), ref(A), cancel));
        WAN22_TRY(add(ref(B), ref(A), ref(Delta), cancel));
        WAN22_TRY(scale(ref(Delta), scalar(step, CorrectWeight), ref(Delta), cancel));
        WAN22_TRY(scale(ref(LastSample), scalar(step, CorrectRatio), ref(A), cancel));
        WAN22_TRY(scale(ref(Previous), scalar(step, CorrectWeight), ref(B), cancel));
        WAN22_TRY(add(ref(A), ref(B), ref(A), cancel));
        WAN22_TRY(add(ref(A), ref(Delta), ref(X), cancel));
      }
      std::swap(tensors[Older], tensors[Previous]);
      std::swap(tensors[Previous], tensors[Current]);
      WAN22_TRY(copy(ref(X), ref(LastSample), cancel));
      if (step.sigma_next == 0.0f) {
        WAN22_TRY(copy(ref(Previous), ref(Next), cancel));
      } else {
        Ref delta = ref(Zero);
        if (p.predict_second) {
          WAN22_TRY(subtract(ref(Older), ref(Previous), ref(A), cancel));
          WAN22_TRY(divide(ref(A), scalar(step, PredictRk), ref(Delta), cancel));
          WAN22_TRY(scale(ref(Delta), scalar(kHalf), ref(Delta), cancel));
          delta = ref(Delta);
        }
        WAN22_TRY(scale(ref(X), scalar(step, PredictRatio), ref(A), cancel));
        WAN22_TRY(scale(ref(Previous), scalar(step, PredictWeight), ref(B), cancel));
        WAN22_TRY(add(ref(A), ref(B), ref(Next), cancel));
        WAN22_TRY(scale(delta, scalar(step, PredictWeight), ref(B), cancel));
        WAN22_TRY(add(ref(Next), ref(B), ref(Next), cancel));
      }
      WAN22_TRY(finite(ref(Next), Errc::Corrupt, "non-finite UniPC result", cancel));
      std::swap(tensors[X], tensors[Next]);
      WAN22_TRY(checkpoint(cancel));
      if (callbacks.progress) callbacks.progress(step, ref(X));
      WAN22_TRY(checkpoint(cancel));
    }
    return {};
  }
  Status begin(const DeviceCallbacks& callbacks) const {
    if (poison) return *poison;
    if (busy) return invalid("reentrant run");
    if (!callbacks.denoise) return invalid("denoiser required");
    return {};
  }
  Status external_initial(Ref initial) const {
    WAN22_TRY(check_ref(initial, bytes));
    for (const auto& tensor : tensors)
      if (initial.buffer->raw() == tensor->raw()) return invalid("initial aliases owned storage");
    if (initial.buffer->raw() == coefficients->raw() || initial.buffer->raw() == flags->raw())
      return invalid("initial aliases owned storage");
    return {};
  }
  Status abort(Status original) {
    auto drained = ctx->synchronize();
    if (!drained) { poison = drained.error(); return drained; }
    return original;
  }
  Status finish(const std::function<bool()>& cancel) {
    WAN22_TRY(checkpoint(cancel));
    WAN22_TRY(ctx->synchronize());
    return checkpoint(cancel);
  }
  void commit() noexcept { std::swap(tensors[X], tensors[Published]); published = true; }
};

#undef WAN22_TRY

Wan22DeviceSampler::Wan22DeviceSampler(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Wan22DeviceSampler::Wan22DeviceSampler(Wan22DeviceSampler&&) noexcept = default;
Wan22DeviceSampler& Wan22DeviceSampler::operator=(Wan22DeviceSampler&&) noexcept = default;
Wan22DeviceSampler::~Wan22DeviceSampler() = default;

Result<Wan22DeviceSampler> Wan22DeviceSampler::create(host::Context& ctx, SamplerConfig config,
                                                     std::uint64_t n, SamplerDeviceOptions options,
                                                     const std::function<bool()>& cancel) {
  auto plan = make_plan(config);
  if (!plan) return std::move(plan).take_error();
  if (!n || n > kMaxElements || !options.max_elements || options.max_elements > kMaxElements)
    return invalid("fixed element count exceeds device bound");
  if (n > options.max_elements)
    return make_error(Errc::LimitExceeded, "Wan 2.2 device sampler: fixed element count exceeds the caller's bound");
  const auto total = kTensorCount * n * sizeof(float) + plan->coefficients.size() * sizeof(float) +
                     ((n + kFiniteColumns - 1) / kFiniteColumns) * sizeof(std::int32_t);
  if (total > options.budget_bytes) return make_error(Errc::LimitExceeded, "Wan 2.2 device sampler: allocation budget exceeded");
  if (!ctx.raw()) return make_error(Errc::InvalidHandle, "Wan 2.2 device sampler: context is not live");
  if (auto s = checkpoint(cancel); !s) return std::move(s).take_error();
  for (auto kind : {ZETHUS_OP_ROW_NORM, ZETHUS_OP_CONVERT_ROWS, ZETHUS_OP_ADD, ZETHUS_OP_MUL, ZETHUS_OP_DIV_ROWS}) {
    if (auto s = check_op(ctx, row_op(kind, n)); !s) return std::move(s).take_error();
  }
  if (n / kFiniteColumns) {
    if (auto s = check_op(ctx, row_op(ZETHUS_OP_FINITE_ROWS, n / kFiniteColumns, kFiniteColumns)); !s)
      return std::move(s).take_error();
  }
  if (n % kFiniteColumns) {
    if (auto s = check_op(ctx, row_op(ZETHUS_OP_FINITE_ROWS, 1, n % kFiniteColumns)); !s)
      return std::move(s).take_error();
  }
  auto impl = std::make_unique<Impl>(ctx, n, total, std::move(plan).value());
  if (auto s = impl->initialize(cancel); !s) return impl->abort(std::move(s)).take_error();
  return Wan22DeviceSampler(std::move(impl));
}

Status Wan22DeviceSampler::run_device(Ref initial, const DeviceCallbacks& callbacks,
                                       const std::function<bool()>& cancel) {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan 2.2 device sampler: moved from");
  if (auto s = impl_->begin(callbacks); !s) return s;
  if (auto s = impl_->external_initial(initial); !s) return s;
  BusyGuard guard(impl_->busy);
  try {
    if (auto s = impl_->execute(initial, callbacks, cancel); !s) return impl_->abort(std::move(s));
    if (auto s = impl_->finish(cancel); !s) return impl_->abort(std::move(s));
    impl_->commit();
    return {};
  } catch (...) {
    return impl_->abort(make_error(Errc::Internal, "Wan 2.2 device sampler: callback threw"));
  }
}

Result<std::vector<float>> Wan22DeviceSampler::run(std::span<const float> initial, const DeviceCallbacks& callbacks,
                                                  const std::function<bool()>& cancel) {
  if (!impl_) return make_error(Errc::InvalidHandle, "Wan 2.2 device sampler: moved from");
  if (auto s = impl_->begin(callbacks); !s) return std::move(s).take_error();
  if (initial.size() != impl_->elements) return invalid("initial host extent mismatch");
  BusyGuard guard(impl_->busy);
  std::vector<float> output(initial.size());
  try {
    if (auto s = checkpoint(cancel); !s) return impl_->abort(std::move(s)).take_error();
    if (auto s = impl_->ctx->upload(*impl_->tensors[Impl::HostInitial], 0, std::as_bytes(initial)); !s)
      return impl_->abort(std::move(s)).take_error();
    if (auto s = checkpoint(cancel); !s) return impl_->abort(std::move(s)).take_error();
    if (auto s = impl_->execute(impl_->ref(Impl::HostInitial), callbacks, cancel); !s)
      return impl_->abort(std::move(s)).take_error();
    if (auto s = impl_->finish(cancel); !s) return impl_->abort(std::move(s)).take_error();
    if (auto s = impl_->ctx->download(*impl_->tensors[Impl::X], 0, std::as_writable_bytes(std::span<float>(output))); !s)
      return impl_->abort(std::move(s)).take_error();
    if (auto s = checkpoint(cancel); !s) return impl_->abort(std::move(s)).take_error();
    impl_->commit();
    return output;
  } catch (...) {
    return impl_->abort(make_error(Errc::Internal, "Wan 2.2 device sampler: callback threw")).take_error();
  }
}

host::BufferRef Wan22DeviceSampler::last_output() const noexcept {
  return impl_ && impl_->published ? impl_->ref(Impl::Published) : Ref{};
}
std::uint64_t Wan22DeviceSampler::fixed_elements() const noexcept { return impl_ ? impl_->elements : 0; }
std::uint64_t Wan22DeviceSampler::allocated_bytes() const noexcept { return impl_ ? impl_->owned_bytes : 0; }

}  // namespace zethus::wan22
