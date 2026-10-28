# Backend plugins: shared libraries that implement the plain-C ABI in native/abi.
#
#   common/  zethus_backend_kit: the plugin-side half of the ABI, written once (adapter, handle tables,
#            GEMM validation and the column-major mapping, the host reference arithmetic)
#   mock/    zethus_backend_mock: the host-only golden plugin with fault injection (always built)
#   hip/     zethus_backend_hip: AMD HIP runtime + rocBLAS + hipBLAS            (ZETHUS_ENABLE_HIP)
#   cuda/    zethus_backend_cuda: CUDA runtime + cuBLAS                          (ZETHUS_ENABLE_CUDA)
#
# Nothing here is linked into zethus-core: a plugin is a file the host loads by path.
add_subdirectory(common)
add_subdirectory(mock)

if(ZETHUS_ENABLE_HIP)
  add_subdirectory(hip)
endif()

if(ZETHUS_ENABLE_CUDA)
  add_subdirectory(cuda)
endif()
