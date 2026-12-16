#include "ltx25_branch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25::detail {

Status fill_device_branches(host::Context& ctx, DType act, std::vector<DeviceBranch>& into, const std::string& what, std::uint32_t want_out,
                            std::uint32_t want_in, std::span<const LowRankFactors> factors, bool async, std::uint64_t after_mark) {
  // everything is checked before anything is written
  for (std::size_t i = 0; i < factors.size(); ++i) {
    const LowRankFactors& f = factors[i];
    const std::string who = strf("%s, adapter %zu", what.c_str(), i + 1);
    if (f.rank == 0) return make_error(Errc::InvalidArgument, who + ": the adapter has rank 0");
    if (f.in_features != want_in || f.out_features != want_out) {
      return make_error(Errc::InvalidArgument, strf("%s: its factors take %u inputs and give %u outputs, the layer takes %u and gives %u", who.c_str(),
                                                    f.in_features, f.out_features, want_in, want_out));
    }
    if (f.storage != DType::F32 && f.storage != DType::BF16 && f.storage != DType::F16) {
      return make_error(Errc::Unsupported, strf("%s: its factors are stored as %s (F32, BF16 and F16 are read)", who.c_str(), dtype_name(f.storage)));
    }
    const std::uint64_t element = dtype_size(f.storage);
    const std::uint64_t a_bytes = static_cast<std::uint64_t>(f.rank) * f.in_features * element;
    const std::uint64_t b_bytes = static_cast<std::uint64_t>(f.out_features) * f.rank * element;
    if (f.a.size() != a_bytes || f.b.size() != b_bytes) {
      return make_error(Errc::InvalidArgument, strf("%s: its factors hold %llu and %llu bytes, rank %u over [%u, %u] needs %llu and %llu", who.c_str(),
                                                    static_cast<unsigned long long>(f.a.size()), static_cast<unsigned long long>(f.b.size()), f.rank,
                                                    f.out_features, f.in_features, static_cast<unsigned long long>(a_bytes),
                                                    static_cast<unsigned long long>(b_bytes)));
    }
    if (!std::isfinite(f.factor)) return make_error(Errc::InvalidArgument, who + ": the adapter's factor is not a finite number");
  }

  into.resize(factors.size());
  for (std::size_t i = 0; i < factors.size(); ++i) {
    const LowRankFactors& f = factors[i];
    DeviceBranch& branch = into[i];
    const std::string who = strf("%s, adapter %zu", what.c_str(), i + 1);
    // one factor: into its buffer (made first, or again when the rank is larger than the one it was made for), as the activation type
    const auto put = [&](std::optional<host::Buffer>& buffer, std::span<const std::byte> bytes, std::uint64_t elements) -> Status {
      const std::uint64_t need = std::max<std::uint64_t>(elements * dtype_size(act), 16);
      if (!buffer || buffer->size_bytes() < need) {
        Result<host::Buffer> made = ctx.allocate(need);
        if (!made) {
          Error e = std::move(made).take_error();
          e.message = who + ": " + e.message;
          return e;
        }
        buffer.emplace(std::move(made).value());
      }
      std::vector<std::byte> converted;
      if (f.storage != act) converted = encode(act, decode(f.storage, bytes));
      const std::span<const std::byte> data = f.storage == act ? bytes : std::span<const std::byte>(converted);
      Status sent = async ? ctx.upload_async(*buffer, 0, data, after_mark) : ctx.upload(*buffer, 0, data);
      if (!sent.ok()) {
        Error e = std::move(sent).take_error();
        e.message = who + ": " + e.message;
        return e;
      }
      return {};
    };
    if (Status s = put(branch.a, f.a, static_cast<std::uint64_t>(f.rank) * f.in_features); !s.ok()) return s;
    if (Status s = put(branch.b, f.b, static_cast<std::uint64_t>(f.out_features) * f.rank); !s.ok()) return s;
    branch.rank = f.rank;
    branch.factor = f.factor;
  }
  return {};
}

Status add_device_branches(host::Context& ctx, const std::string& gemm_implementation, DType act, std::span<const DeviceBranch> branches,
                           std::uint32_t in, std::uint32_t out, const host::Buffer& src, std::uint64_t rows, const host::Buffer& dst,
                           DType dst_type, std::optional<host::Buffer>& scratch, double beta, std::uint32_t parts) {
  if (branches.empty()) return {};
  if (parts == 0 || out % parts != 0) {
    return make_error(Errc::InvalidArgument, strf("a branch's %u output rows do not split into %u parts", out, parts));
  }
  const std::uint32_t width = out / parts;
  std::uint32_t widest = 0;
  for (const DeviceBranch& branch : branches) widest = std::max(widest, branch.rank);
  const std::uint64_t need = std::max<std::uint64_t>(rows * widest * dtype_size(act), 16);
  if (!scratch || scratch->size_bytes() < need) {
    Result<host::Buffer> made = ctx.allocate(need);
    if (!made) return Status(std::move(made).take_error());
    scratch.emplace(std::move(made).value());
  }
  for (const DeviceBranch& branch : branches) {
    if (!branch.a || !branch.b || branch.rank == 0) return make_error(Errc::Internal, "a layer's adapter was used before its factors were uploaded");
    // t[rows, rank] = src[rows, in] . A^T, A being [rank, in]
    GemmShape down;
    down.m = static_cast<std::int64_t>(rows);
    down.n = branch.rank;
    down.k = in;
    down.trans_b = true;
    down.a = down.b = down.c = act;
    down.lda = down.ldb = in;
    down.ldc = branch.rank;
    if (Status s = run_gemm(ctx, gemm_implementation, down, {&src, 0}, {&*branch.a, 0}, {&*scratch, 0}); !s.ok()) return s;
    // dst[rows, out] += factor * t . B^T, B being [out, rank]. With `parts` > 1 each part's rows of B
    // go to their own contiguous [rows, width] block (part-major), the layout the caller adds from.
    for (std::uint32_t part = 0; part < parts; ++part) {
      GemmShape up;
      up.m = static_cast<std::int64_t>(rows);
      up.n = width;
      up.k = branch.rank;
      up.trans_b = true;
      up.a = up.b = act;
      up.c = dst_type;
      up.lda = up.ldb = branch.rank;
      up.ldc = width;
      up.alpha = branch.factor;
      up.beta = beta;
      const std::uint64_t b_offset = static_cast<std::uint64_t>(part) * width * branch.rank * dtype_size(act);
      const std::uint64_t dst_offset = static_cast<std::uint64_t>(part) * rows * width * dtype_size(dst_type);
      if (Status s = run_gemm(ctx, gemm_implementation, up, {&*scratch, 0}, {&*branch.b, b_offset}, {&dst, dst_offset}); !s.ok()) return s;
    }
  }
  return {};
}

}  // namespace zethus::ltx25::detail
