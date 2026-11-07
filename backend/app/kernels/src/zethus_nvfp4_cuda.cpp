// GEMM_NVFP4 (ABI 1.19) on the CUDA plugin: the product of two NVFP4 operands on the card's 4-bit matrix units, through cuBLASLt.
//
// The operation is defined in zethus/abi/backend.h: out[m, n] = rnd(alpha * sum over k of xv(m, k) * wv(n, k)), with xv and wv the decoded values
// of an activation as QUANT_NVFP4 wrote it and of a layer as the checkpoint stores it (E2M1 codes, an E4M3 scale for each 16 values in cuBLAS's
// swizzled 128 x 4 tiles), accumulated in float32 and not held to the bit (a matrix unit adds in its own order). cuBLASLt takes exactly these operands:
//
//     D[N, M] (column-major, which is out[M, N] row-major)  =  alpha * A^T * B
//     A = the layer's codes, a column-major [K x N] matrix with ld K, transposed;  B = the activation's codes, [K x M] with ld K
//     A's scales = the layer's swizzled bytes, B's = the activation's (CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3)
//
// alpha is a float on the device (QUANT_NVFP4 leaves the product of the two tensor scales there), so the descriptor is in device pointer mode; beta is a
// device zero kept for the purpose. Measured on the RTX 5070 Ti with the shapes of a 5376-wide block (N = K = 5376, M = 2845): 0.25 ms a product, 650
// TFLOPS, against 95 for bfloat16, and the same bytes whether alpha is passed on the host or on the device.
//
// WHAT IS PLANNED ONCE. A descriptor, three layouts and the library's chosen algorithm are made the first time a shape (M, N, K, result type) is seen
// and kept in the context (CudaContext::nvfp4_state), so a call after the first is two attribute writes (the two scale pointers, which differ per call) and
// the launch. The workspace the chosen algorithm asks for (none, for every shape measured) is one device buffer of the context, grown when a plan needs
// more, taken through the context's allocate() so that the plugin's own count of device memory (ABI 1.16) holds it.
//
// WHAT IS REFUSED. A request cuBLASLt has no algorithm for (a card without 4-bit units, a shape it declines) is Unsupported by name and carries the
// library's status; nothing is substituted: the host reads Unsupported as "decode the weight with DEQUANT_NVFP4 and use the bfloat16 GEMM", which is the same
// product with a bfloat16 activation. Every pointer must be 16-byte aligned (x, w and out are matrices the library moves in 16-byte pieces, the scales
// are read as tiles), which the plugin tells the library through its alignment preferences; a pointer that is not is Unsupported, not misread.
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>

#include "zethus/backend/ops.hpp"
#include "zethus/cuda/cuda_context.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

using backend::OpKind;
using backend::OpOperands;
using backend::OpProblem;

constexpr std::uint64_t kWorkspaceCap = std::uint64_t{64} << 20;
constexpr std::uint32_t kAlignment = 16;  // bytes: what every pointer of the operation must be a multiple of

struct Plan {
  cublasLtMatmulDesc_t desc{nullptr};
  cublasLtMatrixLayout_t a{nullptr}, b{nullptr}, c{nullptr};
  cublasLtMatmulAlgo_t algo{};
  std::size_t workspace{0};
};

// Created by the first GEMM_NVFP4 of a context; destroyed with it (before the context's memory counts, see ~CudaContext).
struct LtState {
  LtState(CudaContext& context, const CublasLtApi& library) : ctx(context), api(library) {}
  ~LtState() {
    for (auto& [key, plan] : plans) destroy(plan);
    if (handle != nullptr) (void)api.destroy(handle);
    if (workspace != nullptr) (void)ctx.release(workspace);
    if (zero != nullptr) (void)ctx.release(zero);
  }
  LtState(const LtState&) = delete;
  LtState& operator=(const LtState&) = delete;

  void destroy(Plan& plan) const {
    if (plan.desc != nullptr) (void)api.matmul_desc_destroy(plan.desc);
    if (plan.a != nullptr) (void)api.layout_destroy(plan.a);
    if (plan.b != nullptr) (void)api.layout_destroy(plan.b);
    if (plan.c != nullptr) (void)api.layout_destroy(plan.c);
    plan = Plan{};
  }

  CudaContext& ctx;
  const CublasLtApi& api;
  cublasLtHandle_t handle{nullptr};
  void* workspace{nullptr};
  std::uint64_t workspace_bytes{0};
  void* zero{nullptr};  // a float 0 on the device: beta
  std::map<std::tuple<std::int64_t, std::int64_t, std::int64_t, int>, Plan> plans;
};

cudaDataType result_type(DType type) noexcept { return type == DType::BF16 ? CUDA_R_16BF : CUDA_R_32F; }

bool aligned(const void* pointer) noexcept { return reinterpret_cast<std::uintptr_t>(pointer) % kAlignment == 0; }

Result<LtState*> state_of(CudaContext& ctx) {
  if (ctx.nvfp4_state() != nullptr) return static_cast<LtState*>(ctx.nvfp4_state().get());
  auto lt = load_cublaslt();
  if (!lt) return std::move(lt).take_error();
  auto cublas = load_cublas();  // the status names and texts of cuBLASLt's calls are cuBLAS's
  if (!cublas) return std::move(cublas).take_error();
  if (Status current = ctx.make_current(); !current.ok()) return std::move(current).take_error();
  auto state = std::make_shared<LtState>(ctx, *lt.value());
  if (const cublasStatus_t st = lt.value()->create(&state->handle); st != CUBLAS_STATUS_SUCCESS) {
    state->handle = nullptr;
    return cublaslt_failure(*cublas.value(), st, "cublasLtCreate");
  }
  auto zero = ctx.allocate(sizeof(float));
  if (!zero) return std::move(zero).take_error();
  state->zero = zero.value();
  const float zero_value = 0.0f;
  if (Status uploaded = ctx.upload(state->zero, &zero_value, sizeof zero_value); !uploaded.ok()) return std::move(uploaded).take_error();
  ctx.nvfp4_state() = state;
  return state.get();
}

Result<Plan*> plan_for(CudaContext& ctx, LtState& state, const OpProblem& p, const void* a_scales, const void* b_scales) {
  const auto key = std::make_tuple(p.rows, p.heads, p.cols, static_cast<int>(p.dtype));
  if (auto found = state.plans.find(key); found != state.plans.end()) return &found->second;

  auto cublas = load_cublas();
  if (!cublas) return std::move(cublas).take_error();
  const CublasApi& status_api = *cublas.value();
  const CublasLtApi& api = state.api;
  const std::int64_t m = p.rows, k = p.cols, n = p.heads;

  Plan plan;
  const auto fail = [&](cublasStatus_t status, const char* entry_point) -> Error {
    state.destroy(plan);
    return cublaslt_failure(status_api, status, entry_point);
  };
  if (const cublasStatus_t st = api.matmul_desc_create(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F); st != CUBLAS_STATUS_SUCCESS) {
    plan.desc = nullptr;
    return fail(st, "cublasLtMatmulDescCreate");
  }
  const cublasOperation_t transposed = CUBLAS_OP_T, plain = CUBLAS_OP_N;
  const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  const std::int32_t pointer_mode = CUBLASLT_POINTER_MODE_DEVICE;
  const struct {
    cublasLtMatmulDescAttributes_t attribute;
    const void* value;
    std::size_t size;
  } attributes[] = {
      {CUBLASLT_MATMUL_DESC_TRANSA, &transposed, sizeof transposed},
      {CUBLASLT_MATMUL_DESC_TRANSB, &plain, sizeof plain},
      {CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof scale_mode},
      {CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof scale_mode},
      {CUBLASLT_MATMUL_DESC_POINTER_MODE, &pointer_mode, sizeof pointer_mode},
  };
  for (const auto& a : attributes) {
    if (const cublasStatus_t st = api.matmul_desc_set_attribute(plan.desc, a.attribute, a.value, a.size); st != CUBLAS_STATUS_SUCCESS) {
      return fail(st, "cublasLtMatmulDescSetAttribute");
    }
  }
  // The library asks for the scale pointers when it chooses (a descriptor of block-scaled operands without them is an invalid value), so the first call's
  // go in; every call sets its own again before the launch.
  for (const auto& [attribute, pointer] : {std::pair{CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, a_scales}, std::pair{CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, b_scales}}) {
    if (const cublasStatus_t st = api.matmul_desc_set_attribute(plan.desc, attribute, &pointer, sizeof pointer); st != CUBLAS_STATUS_SUCCESS) {
      return fail(st, "cublasLtMatmulDescSetAttribute");
    }
  }
  if (const cublasStatus_t st = api.layout_create(&plan.a, CUDA_R_4F_E2M1, static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(n), k);
      st != CUBLAS_STATUS_SUCCESS) {
    plan.a = nullptr;
    return fail(st, "cublasLtMatrixLayoutCreate");
  }
  if (const cublasStatus_t st = api.layout_create(&plan.b, CUDA_R_4F_E2M1, static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(m), k);
      st != CUBLAS_STATUS_SUCCESS) {
    plan.b = nullptr;
    return fail(st, "cublasLtMatrixLayoutCreate");
  }
  if (const cublasStatus_t st = api.layout_create(&plan.c, result_type(p.dtype), static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(m), n);
      st != CUBLAS_STATUS_SUCCESS) {
    plan.c = nullptr;
    return fail(st, "cublasLtMatrixLayoutCreate");
  }

  cublasLtMatmulPreference_t preference = nullptr;
  if (const cublasStatus_t st = api.preference_create(&preference); st != CUBLAS_STATUS_SUCCESS) return fail(st, "cublasLtMatmulPreferenceCreate");
  const std::uint64_t workspace_cap = kWorkspaceCap;
  const std::uint32_t alignment = kAlignment;
  cublasStatus_t st = api.preference_set_attribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_cap, sizeof workspace_cap);
  for (const cublasLtMatmulPreferenceAttributes_t attribute :
       {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES}) {
    if (st != CUBLAS_STATUS_SUCCESS) break;
    st = api.preference_set_attribute(preference, attribute, &alignment, sizeof alignment);
  }
  cublasLtMatmulHeuristicResult_t result{};
  int found = 0;
  if (st == CUBLAS_STATUS_SUCCESS) {
    if (Status current = ctx.make_current(); !current.ok()) {
      (void)api.preference_destroy(preference);
      state.destroy(plan);
      return std::move(current).take_error();
    }
    st = api.algo_get_heuristic(state.handle, plan.desc, plan.a, plan.b, plan.c, plan.c, preference, 1, &result, &found);
  }
  (void)api.preference_destroy(preference);
  if (st != CUBLAS_STATUS_SUCCESS) return fail(st, "cublasLtMatmulAlgoGetHeuristic");
  if (found < 1) {
    state.destroy(plan);
    return make_error(Errc::Unsupported, strf("cuBLASLt has no FP4 matrix-product algorithm for M=%lld N=%lld K=%lld (%s result) on this device", 
                                              static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k), dtype_name(p.dtype)));
  }
  plan.algo = result.algo;
  plan.workspace = result.workspaceSize;
  if (plan.workspace > state.workspace_bytes) {
    // Grown to what this plan needs; a buffer in use by earlier launches on the stream is not released under them (release() waits).
    auto buffer = ctx.allocate(plan.workspace);
    if (!buffer) {
      state.destroy(plan);
      return std::move(buffer).take_error();
    }
    if (state.workspace != nullptr) (void)ctx.release(state.workspace);
    state.workspace = buffer.value();
    state.workspace_bytes = plan.workspace;
  }
  auto [slot, inserted] = state.plans.emplace(key, plan);
  (void)inserted;
  return &slot->second;
}

Status check_static(const OpProblem& p) {
  if (p.kind != OpKind::GemmNvfp4) return make_error(Errc::Internal, "the FP4 matrix-product runner was handed another operation");
  if (p.dtype != DType::F32 && p.dtype != DType::BF16) {
    return make_error(Errc::Unsupported, strf("GEMM_NVFP4 writes F32 or BF16; %s is not one of them", dtype_name(p.dtype)));
  }
  return {};
}

Status gemm_run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) {
  if (Status ok = check_static(p); !ok.ok()) return ok;
  if (o.count != 6) {
    return make_error(Errc::Internal, strf("GEMM_NVFP4: %zu operands were passed, the operation takes 6", o.count));
  }
  for (std::size_t i = 0; i < 6; ++i) {
    if (!aligned(o.ptr[i]) && i != 4) {  // alpha is a float and needs 4 only
      return make_error(Errc::Unsupported, strf("GEMM_NVFP4: operand %zu is not %u-byte aligned (the FP4 matrix units read 16-byte pieces)", i, kAlignment));
    }
  }
  auto& ctx = static_cast<CudaContext&>(base);
  auto state = state_of(ctx);
  if (!state) return std::move(state).take_error();
  // The scale pointers belong to the call, not to the plan: the layer's scales are A's, the activation's are B's.
  const void* a_scales = o.ptr[3];
  const void* b_scales = o.ptr[1];
  auto plan = plan_for(ctx, *state.value(), p, a_scales, b_scales);
  if (!plan) return std::move(plan).take_error();
  auto cublas = load_cublas();
  if (!cublas) return std::move(cublas).take_error();
  const CublasLtApi& api = state.value()->api;
  if (Status current = ctx.make_current(); !current.ok()) return current;

  if (const cublasStatus_t st = api.matmul_desc_set_attribute(plan.value()->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scales, sizeof a_scales);
      st != CUBLAS_STATUS_SUCCESS) {
    return cublaslt_failure(*cublas.value(), st, "cublasLtMatmulDescSetAttribute");
  }
  if (const cublasStatus_t st = api.matmul_desc_set_attribute(plan.value()->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scales, sizeof b_scales);
      st != CUBLAS_STATUS_SUCCESS) {
    return cublaslt_failure(*cublas.value(), st, "cublasLtMatmulDescSetAttribute");
  }
  const cublasStatus_t st = api.matmul(state.value()->handle, plan.value()->desc, o.ptr[4], o.ptr[2], plan.value()->a, o.ptr[0], plan.value()->b,
                                       state.value()->zero, o.ptr[5], plan.value()->c, o.ptr[5], plan.value()->c, &plan.value()->algo,
                                       state.value()->workspace, plan.value()->workspace, ctx.stream());
  if (st != CUBLAS_STATUS_SUCCESS) return cublaslt_failure(*cublas.value(), st, "cublasLtMatmul");
  return {};
}

// The operation runner behind this one gets every kind but GEMM_NVFP4, which is answered here and never offered to it.
class CudaOpRunnerWithNvfp4Gemm final : public backend::OpRunner {
 public:
  explicit CudaOpRunnerWithNvfp4Gemm(std::unique_ptr<backend::OpRunner> inner) : inner_(std::move(inner)) {}

  Status supports(const OpProblem& p) const override {
    if (p.kind == OpKind::GemmNvfp4) return check_static(p);
    return inner_->supports(p);
  }

  Status run(backend::DeviceContext& base, const OpProblem& p, const OpOperands& o) override {
    if (p.kind == OpKind::GemmNvfp4) return gemm_run(base, p, o);
    return inner_->run(base, p, o);
  }

 private:
  std::unique_ptr<backend::OpRunner> inner_;
};

}  // namespace

std::unique_ptr<backend::OpRunner> make_cuda_op_runner_with_nvfp4_gemm(std::unique_ptr<backend::OpRunner> inner) {
  return std::make_unique<CudaOpRunnerWithNvfp4Gemm>(std::move(inner));
}

}  // namespace zethus::cuda
