#include "zethus/models/dit2d.hpp"

#include <algorithm>
#include <array>
#include <string>

#include "zethus/runtime/strutil.hpp"

namespace zethus::models::dit2d {

namespace {

// engine_bridge.py FAMILY_SPECS, in its own order: qwen21_base 40 steps, qwen21_turbo 8, qwen21_noctq 25,
// krea_noct 8, krea2_turbo 8, krea2_raw 52 (the undistilled vendor checkpoint). Every one is kind "image" and
// every one is served on the same 32-pixel grid.
constexpr std::array<FamilySpec, 6> kFamilies{{
    {Family::Qwen21Base, "qwen21_base", 40, 32},
    {Family::Qwen21Turbo, "qwen21_turbo", 8, 32},
    {Family::Qwen21NoctQ, "qwen21_noctq", 25, 32},
    {Family::KreaNoct, "krea_noct", 8, 32},
    {Family::Krea2Turbo, "krea2_turbo", 8, 32},
    {Family::Krea2Raw, "krea2_raw", 52, 32},
}};

}  // namespace

std::span<const FamilySpec> families() noexcept { return kFamilies; }

const FamilySpec* find_family(std::string_view id) noexcept {
  for (const FamilySpec& spec : kFamilies) {
    if (spec.id == id) return &spec;
  }
  return nullptr;
}

Result<StillPlan> plan(std::string_view id, const StillRequest& request) {
  const FamilySpec* spec = find_family(id);
  if (spec == nullptr) {
    return make_error(Errc::Unsupported,
                      strf("dit2d: '%s' is not a still-image family this lane carries", std::string(id).c_str()));
  }
  if (request.width == 0 || request.height == 0) {
    return make_error(Errc::InvalidArgument,
                      strf("dit2d: a still image needs both sides above zero (%ux%u asked)", request.width, request.height));
  }
  // The engine's own rounding, down to the grid with the grid as the floor, so the picture is the one the
  // request would have rendered on the worker route.
  const auto snap = [spec](std::uint32_t side) {
    return std::max<std::uint32_t>(spec->size_snap, (side / spec->size_snap) * spec->size_snap);
  };
  StillPlan out;
  out.width = snap(request.width);
  out.height = snap(request.height);
  out.steps = request.steps == 0 ? spec->steps : request.steps;
  return out;
}

}  // namespace zethus::models::dit2d
