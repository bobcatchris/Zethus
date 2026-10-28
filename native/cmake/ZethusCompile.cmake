# Compile policy shared by every Zethus-owned target.
#
#   zethus_target_defaults(<target>)       warnings, language level, symbol visibility, sanitizers
#   zethus_vendor_include(<target> <dir>)  vendor headers as SYSTEM, so warnings-as-errors only
#                                          applies to code this repository owns
include_guard(GLOBAL)

# One static CRT for every host binary, so a plugin never depends on a redistributable. Nothing
# crosses the plugin ABI with an owner (no allocations, no STL types), so mixing is not a risk.
# AddressSanitizer on MSVC needs the dynamic CRT, so a sanitizer build switches to it.
if(MSVC)
  if(ZETHUS_SANITIZERS)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL" CACHE STRING "" FORCE)
  else()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>" CACHE STRING "" FORCE)
  endif()
endif()

function(zethus_target_defaults target)
  set_target_properties(${target} PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
      CXX_VISIBILITY_PRESET hidden
      VISIBILITY_INLINES_HIDDEN ON
      POSITION_INDEPENDENT_CODE ON)

  if(MSVC)
    target_compile_options(${target} PRIVATE
        /W4 /utf-8 /external:W0
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:inline>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
    if(ZETHUS_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE /WX)
    endif()
    target_compile_definitions(${target} PRIVATE
        NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${target} PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wformat=2
        $<$<COMPILE_LANGUAGE:CXX>:-Wnon-virtual-dtor>
        $<$<COMPILE_LANGUAGE:CXX>:-Woverloaded-virtual>)
    if(ZETHUS_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE -Werror)
    endif()
  endif()

  zethus_apply_sanitizers(${target})
endfunction()

function(zethus_apply_sanitizers target)
  if(NOT ZETHUS_SANITIZERS)
    return()
  endif()
  if(MSVC)
    if("address" IN_LIST ZETHUS_SANITIZERS)
      target_compile_options(${target} PRIVATE /fsanitize=address)
      get_target_property(_zethus_type ${target} TYPE)
      if(NOT _zethus_type STREQUAL "STATIC_LIBRARY" AND NOT _zethus_type STREQUAL "INTERFACE_LIBRARY")
        target_link_options(${target} PRIVATE /INCREMENTAL:NO)
      endif()
    endif()
    if("undefined" IN_LIST ZETHUS_SANITIZERS)
      message(WARNING "MSVC has no UBSan; ignoring 'undefined' in ZETHUS_SANITIZERS")
    endif()
  else()
    string(REPLACE ";" "," _zethus_san "${ZETHUS_SANITIZERS}")
    target_compile_options(${target} PRIVATE -fsanitize=${_zethus_san} -fno-omit-frame-pointer)
    target_link_options(${target} PRIVATE -fsanitize=${_zethus_san})
  endif()
endfunction()

# Vendor headers (HIP, rocBLAS, hipBLAS, CUDA) are included as SYSTEM: MSVC's /external:W0 then
# silences their warnings while /W4 /WX stays strict for our own sources.
function(zethus_vendor_include target)
  foreach(_dir IN LISTS ARGN)
    target_include_directories(${target} SYSTEM PRIVATE "${_dir}")
  endforeach()
endfunction()
