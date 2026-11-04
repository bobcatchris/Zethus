// The HIP surface the attention kernel sources use, backed by rdna_emu (native/tools/rdna_emu/include/rdna_emu/emu.hpp), so that
// backend/app/kernels/src/{flash,veda_sparse}_rdna*.hip and zethus_attn_entry.hip compile for the host UNCHANGED (apart from the three rewrites
// run_attn_emu.py makes and prints: the inline-asm register pins, the shared-memory declarations).
//
// This file stands in for the SDK's <hip/hip_runtime.h> and is found first because the emulator build puts its include directory ahead of any
// other. It defines nothing the kernels do not use; a kernel that starts using something else fails to compile here, which is the point.
#pragma once

#include <math.h>
#include <stdint.h>
#include <stddef.h>

#include <algorithm>

#include "rdna_emu/emu.hpp"

// ---- language keywords of the device dialect
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __shared__ static
#define __constant__ static const
// `__attribute__((amdgpu_waves_per_eu(1, 4)))` only applies to a GPU kernel and is an error on a host function: it is an occupancy hint with no value effect
#define amdgpu_waves_per_eu(...)

// The SDK's helper macros that zethus_attn_entry.hip re-defines __launch_bounds__ with.
#define select_impl_(_1, _2, impl_, ...) impl_
#define launch_bounds_impl0(requiredMaxThreadsPerBlock) __attribute__((unused))
#define launch_bounds_impl1(requiredMaxThreadsPerBlock, minBlocksPerMultiprocessor) __attribute__((unused))

// ---- grid and block coordinates: the executing fiber's
#define threadIdx (::rdna_emu::state().cur->tid)
#define blockIdx (::rdna_emu::state().bid)
#define blockDim (::rdna_emu::state().block)
#define gridDim (::rdna_emu::state().grid)

using dim3 = ::rdna_emu::Dim3;
using hipStream_t = void*;
using hipError_t = int;
inline hipError_t hipGetLastError() { return 0; }
#define hipLaunchKernelGGL(...) ((void)0)

using std::max;
using std::min;

inline void __syncthreads() { ::rdna_emu::syncthreads(); }
inline unsigned long long __ballot(int predicate) { return ::rdna_emu::ballot(predicate); }
inline int __shfl_up(int var, unsigned delta, int width = ::rdna_emu::kWaveSize) { return ::rdna_emu::shfl_up(var, delta, width); }
inline int __shfl(int var, int src_lane, int width = ::rdna_emu::kWaveSize) { return ::rdna_emu::shfl(var, src_lane, width); }

// round-to-nearest-even float operations that are never contracted into an fma (the emulator is built with -ffp-contract=off)
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }

// ---- the AMD builtins the kernels call, renamed to the emulator's
#define __builtin_amdgcn_permlanex16 ::rdna_emu::permlanex16
#define __builtin_amdgcn_perm ::rdna_emu::perm
#define __builtin_amdgcn_exp2f ::rdna_emu::exp2_approx
#define __builtin_amdgcn_readfirstlane ::rdna_emu::readfirstlane
#define __builtin_amdgcn_sched_barrier(mask) ((void)(mask))
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 ::rdna_emu::wmma_bf16_gfx11
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 ::rdna_emu::wmma_bf16_gfx12

#if EMU_GFX == 12
#define __GFX12__ 1
#else
#define __GFX11__ 1
#endif
