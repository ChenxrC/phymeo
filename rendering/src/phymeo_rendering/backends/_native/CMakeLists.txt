cmake_minimum_required(VERSION 3.20)
project(phymeo_native LANGUAGES CXX)
find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h
  HINTS "$ENV{VULKAN_SDK}/Include" "$ENV{VULKAN_SDK}/include")
find_library(VULKAN_LIBRARY NAMES vulkan-1 vulkan
  HINTS "$ENV{VULKAN_SDK}/Lib" "$ENV{VULKAN_SDK}/lib")
find_program(GLSLANG_VALIDATOR NAMES glslang glslangValidator
  HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
if(NOT VULKAN_INCLUDE_DIR OR NOT VULKAN_LIBRARY OR NOT GLSLANG_VALIDATOR)
  message(FATAL_ERROR "Set VULKAN_INCLUDE_DIR, VULKAN_LIBRARY and GLSLANG_VALIDATOR; no SDK is downloaded")
endif()
add_library(phymeo_native SHARED renderer.cpp)
# Keep the native translation unit up to date even when Ninja misses
# localized /showIncludes output from MSVC.
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
  file(GLOB native_renderer_headers CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp")
  set_property(SOURCE renderer.cpp APPEND PROPERTY OBJECT_DEPENDS "${native_renderer_headers}")
endif()
target_compile_features(phymeo_native PRIVATE cxx_std_17)
target_include_directories(phymeo_native PRIVATE "${VULKAN_INCLUDE_DIR}")
target_link_libraries(phymeo_native PRIVATE "${VULKAN_LIBRARY}")
if(MSVC)
  target_compile_options(phymeo_native PRIVATE /W4 /EHsc)
else()
  target_compile_options(phymeo_native PRIVATE -Wall -Wextra)
endif()
set_target_properties(phymeo_native PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(configuration DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set_target_properties(phymeo_native PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY_${configuration} "${CMAKE_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_${configuration} "${CMAKE_BINARY_DIR}")
endforeach()
foreach(program native resident resident_sky resident_rayquery resident_msaa_resolve)
  foreach(stage vert frag)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/${program}.${stage}")
    set(shader_options --target-env vulkan1.1)
    if(program STREQUAL "resident_rayquery")
      set(source "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.${stage}")
      set(shader_options --target-env vulkan1.2 --glsl-version 460 -DPR_RESIDENT_RAY_QUERY=1)
    endif()
    set(output "${CMAKE_BINARY_DIR}/${program}.${stage}.spv")
    set(shader_dependencies "${source}")
    if((program STREQUAL "resident" OR program STREQUAL "resident_sky" OR program STREQUAL "resident_rayquery") AND stage STREQUAL "frag")
      list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl")
    endif()
    if((program STREQUAL "resident" OR program STREQUAL "resident_rayquery") AND stage STREQUAL "frag")
      list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl")
    endif()
    if(program STREQUAL "resident_rayquery" AND stage STREQUAL "frag")
      list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl")
    endif()
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V ${shader_options} "${source}" -o "${output}"
      DEPENDS ${shader_dependencies} VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()

# Explicit denser panel integration. Primary-visibility vertex programs are shared.
foreach(program resident resident_rayquery)
  foreach(grid 4 8)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag")
    set(shader_options --target-env vulkan1.1 -DPR_STUDIO_AREA_GRID=${grid})
    set(shader_dependencies "${source}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl")
    if(program STREQUAL "resident_rayquery")
      set(shader_options --target-env vulkan1.2 --glsl-version 460 -DPR_RESIDENT_RAY_QUERY=1 -DPR_STUDIO_AREA_GRID=${grid})
      list(APPEND shader_dependencies "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl")
    endif()
    set(output "${CMAKE_BINARY_DIR}/${program}_area${grid}.frag.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V ${shader_options} "${source}" -o "${output}"
      DEPENDS ${shader_dependencies} VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()

# Optional normal-map pipelines carry their own descriptor/resource contract.
# Plain scenes keep the original shaders and the original device limits.
foreach(program resident resident_rayquery)
  foreach(stage vert frag)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.${stage}")
    set(shader_options --target-env vulkan1.1 -DPR_RESIDENT_NORMAL_MAPS=1)
    if(program STREQUAL "resident_rayquery")
      set(shader_options --target-env vulkan1.2 --glsl-version 460 -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_NORMAL_MAPS=1)
    endif()
    set(grids 2)
    if(stage STREQUAL "frag")
      set(grids 2 4 8)
    endif()
    foreach(grid ${grids})
      set(suffix "")
      if(NOT grid EQUAL 2)
        set(suffix "_area${grid}")
      endif()
      set(output "${CMAKE_BINARY_DIR}/${program}_normal${suffix}.${stage}.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V ${shader_options} -DPR_STUDIO_AREA_GRID=${grid} "${source}" -o "${output}"
        DEPENDS "${source}"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl"
        VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()
# Optional one-bounce reflection uses the original hardware vertex shaders and
# storage tables. Neither the software nor environment-only shaders change ABI.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    set(output "${CMAKE_BINARY_DIR}/${prefix}_reflection${suffix}.frag.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
        -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_REFLECTION=1 ${normal_options}
        -DPR_STUDIO_AREA_GRID=${grid} "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()
# Diffuse-only and specular+diffuse variants share the same terminal hit tables.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(reflection plain reflection)
    set(reflection_suffix "")
    set(reflection_options "")
    if(reflection STREQUAL "reflection")
      set(reflection_suffix "_reflection")
      set(reflection_options -DPR_RESIDENT_REFLECTION=1)
    endif()
    foreach(grid 2 4 8)
      set(suffix "")
      if(NOT grid EQUAL 2)
        set(suffix "_area${grid}")
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}${reflection_suffix}_indirect${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_INDIRECT=1 ${normal_options} ${reflection_options}
          -DPR_STUDIO_AREA_GRID=${grid} "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_indirect.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()
# Progressive variants have explicit raw-linear output; old variants stay intact.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(reflection plain reflection)
    set(reflection_suffix "")
    set(reflection_options "")
    if(reflection STREQUAL "reflection")
      set(reflection_suffix "_reflection")
      set(reflection_options -DPR_RESIDENT_REFLECTION=1)
    endif()
    foreach(grid 2 4 8)
      set(suffix "")
      if(NOT grid EQUAL 2)
        set(suffix "_area${grid}")
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}${reflection_suffix}_indirect_progressive${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_INDIRECT=1 -DPR_RESIDENT_PROGRESSIVE=1 ${normal_options} ${reflection_options}
          -DPR_STUDIO_AREA_GRID=${grid} "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_indirect.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()
set(output "${CMAKE_BINARY_DIR}/resident_sky_progressive.frag.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 -DPR_RESIDENT_PROGRESSIVE=1
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_sky.frag" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_sky.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
set(output "${CMAKE_BINARY_DIR}/resident_shared_instances.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_shared_instances.comp" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_shared_instances.comp" VERBATIM)
list(APPEND shader_outputs "${output}")
set(output "${CMAKE_BINARY_DIR}/resident_progressive.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_progressive.comp" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_progressive.comp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
set(output "${CMAKE_BINARY_DIR}/resident_spatial.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_spatial.comp" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_spatial.comp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")

set(output "${CMAKE_BINARY_DIR}/resident_settling.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_settling.comp" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_settling.comp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
# Explicit split primary/secondary budget; old artifacts and compute/guide
# selections remain unchanged. Twelve fragments cover the existing HW modes.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(mode direct reflection indirect reflection_indirect indirect_progressive reflection_indirect_progressive)
    set(mode_options "")
    set(mode_suffix "")
    if(NOT mode STREQUAL "direct")
      set(mode_suffix "_${mode}")
    endif()
    if(mode MATCHES "reflection")
      list(APPEND mode_options -DPR_RESIDENT_REFLECTION=1)
    endif()
    if(mode MATCHES "indirect")
      list(APPEND mode_options -DPR_RESIDENT_INDIRECT=1)
    endif()
    if(mode MATCHES "progressive")
      list(APPEND mode_options -DPR_RESIDENT_PROGRESSIVE=1)
    endif()
    set(output "${CMAKE_BINARY_DIR}/${prefix}${mode_suffix}_area8_secondary2.frag.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
        -DPR_RESIDENT_RAY_QUERY=1 -DPR_STUDIO_AREA_GRID=8 -DPR_STUDIO_SECONDARY_GRID=2
        ${normal_options} ${mode_options} "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_indirect.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()
# A build must not silently succeed with only the DLL and no shader dependencies.
list(LENGTH shader_outputs shader_count)
if(shader_count LESS 12)
  message(FATAL_ERROR "Native shader output list is incomplete")
endif()


# Explicit single-frame scene-linear direct-light mode. Original artifacts stay
# unchanged; this bundle has its own marker and needs no hardware ray queries.
foreach(normal plain normal)
  set(prefix resident)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    set(output "${CMAKE_BINARY_DIR}/${prefix}_linear${suffix}.frag.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.1 -DPR_RESIDENT_LINEAR=1
        ${normal_options} -DPR_STUDIO_AREA_GRID=${grid}
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()
set(output "${CMAKE_BINARY_DIR}/resident_sky_linear.frag.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.1 -DPR_RESIDENT_LINEAR=1
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_sky.frag" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_sky.frag"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")

set(output "${CMAKE_BINARY_DIR}/resident_linear.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.1
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_progressive.comp" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_progressive.comp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")

# Explicit smooth-solid dielectric HDR bundle; old opaque artifacts unchanged.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric${suffix}.frag.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
        -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1
        ${normal_options} -DPR_STUDIO_AREA_GRID=${grid}
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()


# Fullscreen RGB-only camera reconstruction uses the same scene, optical and
# normal shaders; camera rays cover the entire pixel, including center misses.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric_camera${suffix}.frag.spv")
    add_custom_command(OUTPUT "${output}"
      COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
        -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_DIELECTRIC_CAMERA_PASS=1
        ${normal_options} -DPR_STUDIO_AREA_GRID=${grid}
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
        "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
    list(APPEND shader_outputs "${output}")
  endforeach()
endforeach()
set(output "${CMAKE_BINARY_DIR}/resident_dielectric_adaptive.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.1
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.comp" -o "${output}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.comp"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
# Explicit semantic FP32 mip-atlas / ray-differential camera variants.
# Legacy variants do not define this macro or reinterpret the atlas metadata.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    foreach(pass raster camera)
      set(camera_suffix "")
      set(camera_options "")
      if(pass STREQUAL "camera")
        set(camera_suffix "_camera")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1)
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric_footprint${camera_suffix}${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_RESIDENT_FOOTPRINT=1
          ${normal_options} ${camera_options} -DPR_STUDIO_AREA_GRID=${grid}
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_texture_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()
# Explicit GGX dielectric variants; legacy r0 flow and payload remain unchanged.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    foreach(pass raster camera)
      set(camera_suffix "")
      set(camera_options "")
      if(pass STREQUAL "camera")
        set(camera_suffix "_camera")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1)
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric_ggx${camera_suffix}${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_RESIDENT_GGX=1
          ${normal_options} ${camera_options} -DPR_STUDIO_AREA_GRID=${grid}
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()
# Explicit semantic FP32 mip-atlas / ray-differential camera variants.
# Legacy variants do not define this macro or reinterpret the atlas metadata.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    foreach(pass raster camera)
      set(camera_suffix "")
      set(camera_options "")
      if(pass STREQUAL "camera")
        set(camera_suffix "_camera")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1)
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric_footprint_field${camera_suffix}${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_RESIDENT_FOOTPRINT=1 -DPR_RESIDENT_FOOTPRINT_FIELD=1
          ${normal_options} ${camera_options} -DPR_STUDIO_AREA_GRID=${grid}
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_texture_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_field_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()

# Explicit semantic FP32 mip-atlas / ray-differential camera variants.
# Legacy variants do not define this macro or reinterpret the atlas metadata.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    foreach(pass raster camera)
      set(camera_suffix "")
      set(camera_options "")
      if(pass STREQUAL "camera")
        set(camera_suffix "_camera")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1)
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric_footprint_field_stratified${camera_suffix}${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_RESIDENT_FOOTPRINT=1 -DPR_RESIDENT_FOOTPRINT_FIELD=1 -DPR_RESIDENT_FIELD_STRATIFIED=1
          ${normal_options} ${camera_options} -DPR_STUDIO_AREA_GRID=${grid}
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_texture_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_field_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()


# Full ordinary environment / continuous rough-footprint variants.
foreach(kind smooth ggx)
  set(full_ggx_options "")
  set(full_ggx_suffix "")
  if(kind STREQUAL "ggx")
    set(full_ggx_options -DPR_RESIDENT_GGX=1)
    set(full_ggx_suffix "_ggx")
  endif()
# Explicit semantic FP32 mip-atlas / ray-differential camera variants.
# Legacy variants do not define this macro or reinterpret the atlas metadata.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    foreach(pass raster camera)
      set(camera_suffix "")
      set(camera_options "")
      if(pass STREQUAL "camera")
        set(camera_suffix "_camera")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1)
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric${full_ggx_suffix}_footprint_field_stratified_full${camera_suffix}${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_RESIDENT_FOOTPRINT=1 -DPR_RESIDENT_FOOTPRINT_FIELD=1 -DPR_RESIDENT_FIELD_STRATIFIED=1 -DPR_RESIDENT_FOOTPRINT_FULL=1 ${full_ggx_options}
          ${normal_options} ${camera_options} -DPR_STUDIO_AREA_GRID=${grid}
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_texture_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_field_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment_footprint.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rough_footprint.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet_jvp.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet_guard.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()



endforeach()
# Source-resolution panorama variants; old full cube family remains available.
foreach(kind smooth ggx)
  set(full_ggx_options "")
  set(full_ggx_suffix "")
  if(kind STREQUAL "ggx")
    set(full_ggx_options -DPR_RESIDENT_GGX=1)
    set(full_ggx_suffix "_ggx")
  endif()
# Explicit semantic FP32 mip-atlas / ray-differential camera variants.
# Legacy variants do not define this macro or reinterpret the atlas metadata.
foreach(normal plain normal)
  set(prefix resident_rayquery)
  set(normal_options "")
  if(normal STREQUAL "normal")
    set(prefix resident_rayquery_normal)
    set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
  endif()
  foreach(grid 2 4 8)
    set(suffix "")
    if(NOT grid EQUAL 2)
      set(suffix "_area${grid}")
    endif()
    set(passes raster camera)
    if(kind STREQUAL "ggx")
      list(APPEND passes camera_sliced)
    endif()
    foreach(pass IN LISTS passes)
      set(camera_suffix "")
      set(camera_options "")
      if(pass STREQUAL "camera")
        set(camera_suffix "_camera")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1)
      elseif(pass STREQUAL "camera_sliced")
        set(camera_suffix "_camera_sliced")
        set(camera_options -DPR_DIELECTRIC_CAMERA_PASS=1 -DPR_CAMERA_SAMPLE_SLICES=1)
      endif()
      set(output "${CMAKE_BINARY_DIR}/${prefix}_dielectric${full_ggx_suffix}_footprint_field_stratified_full_pano${camera_suffix}${suffix}.frag.spv")
      add_custom_command(OUTPUT "${output}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 --glsl-version 460
          -DPR_RESIDENT_RAY_QUERY=1 -DPR_RESIDENT_LINEAR=1 -DPR_RESIDENT_DIELECTRIC=1 -DPR_RESIDENT_FOOTPRINT=1 -DPR_RESIDENT_FOOTPRINT_FIELD=1 -DPR_RESIDENT_FIELD_STRATIFIED=1 -DPR_RESIDENT_FOOTPRINT_FULL=1 -DPR_RESIDENT_PANORAMA_ENV=1 ${full_ggx_options}
          ${normal_options} ${camera_options} -DPR_STUDIO_AREA_GRID=${grid}
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag" -o "${output}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident.frag"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_texture_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_field_filtering.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment_footprint.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_panorama_footprint.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rough_footprint.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet_jvp.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_microfacet_guard.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_candidates.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_shadow_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_main_precision.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_transport.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_guides.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_adaptive.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_dielectric_spawn.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_rayquery.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_reflection.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_studio.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_normal.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_environment.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_display.glsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders/resident_msaa.glsl" VERBATIM)
      list(APPEND shader_outputs "${output}")
    endforeach()
  endforeach()
endforeach()



endforeach()
# Opaque footprint shaders share the vertex ABI and the semantic mip atlas with
# dielectric ABI1. Keep legacy fragment shaders available for older captures.
set(raster_shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/../_shaders")
foreach(program resident resident_rayquery)
  set(modes direct linear)
  set(target_options --target-env vulkan1.1)
  if(program STREQUAL "resident_rayquery")
    set(modes direct reflection indirect reflection_indirect indirect_progressive reflection_indirect_progressive
              indirect_contact reflection_indirect_contact indirect_transport reflection_indirect_transport reflection_indirect_transport_lighting
              reflection_indirect_transport_lighting_reuse)
    set(target_options --target-env vulkan1.2 --glsl-version 460 -DPR_RESIDENT_RAY_QUERY=1)
  endif()
  foreach(normal plain normal)
    set(prefix "${program}")
    set(normal_options "")
    if(normal STREQUAL "normal")
      set(prefix "${program}_normal")
      set(normal_options -DPR_RESIDENT_NORMAL_MAPS=1)
    endif()
    foreach(mode IN LISTS modes)
      set(mode_options "")
      set(mode_suffix "")
      if(NOT mode STREQUAL "direct")
        set(mode_suffix "_${mode}")
        string(REPLACE "_" ";" features "${mode}")
        foreach(feature IN LISTS features)
          string(TOUPPER "${feature}" define)
          if(feature STREQUAL "lighting")
            list(APPEND mode_options -DPR_LIGHTING_MRT=1)
          else()
            list(APPEND mode_options "-DPR_RESIDENT_${define}=1")
          endif()
        endforeach()
      endif()
      foreach(grid 2 4 8 8_secondary2)
        set(suffix "_area${grid}")
        set(grid_options "-DPR_STUDIO_AREA_GRID=${grid}")
        if(grid STREQUAL "2")
          set(suffix "")
        elseif(grid STREQUAL "8_secondary2")
          if(NOT program STREQUAL "resident_rayquery")
            continue()
          endif()
          set(grid_options -DPR_STUDIO_AREA_GRID=8 -DPR_STUDIO_SECONDARY_GRID=2)
        endif()
        set(reuse_deps "")
        if(mode MATCHES "_reuse$")
          set(reuse_deps "${raster_shader_dir}/resident_lighting_reuse.glsl")
        endif()
        set(raster_dependencies "${raster_shader_dir}/resident.frag" "${raster_shader_dir}/resident_raster_footprint.glsl" ${reuse_deps}
            "${raster_shader_dir}/resident_texture_filtering.glsl" "${raster_shader_dir}/resident_normal.glsl"
            "${raster_shader_dir}/resident_studio.glsl" "${raster_shader_dir}/resident_environment.glsl"
            "${raster_shader_dir}/resident_reflection.glsl" "${raster_shader_dir}/resident_rayquery.glsl"
            "${raster_shader_dir}/resident_indirect.glsl" "${raster_shader_dir}/resident_display.glsl"
            "${raster_shader_dir}/resident_msaa.glsl" "${raster_shader_dir}/resident_transport.glsl")
        set(stages frag)
        if(mode MATCHES "_lighting")
          list(APPEND stages comp)
          if(mode MATCHES "_reuse$")
            list(APPEND stages wave.comp cache.comp)
          endif()
        endif()
        foreach(stage IN LISTS stages)
          set(trace_options "")
          set(trace_deps "")
          if(NOT stage STREQUAL "frag")
            set(trace_options -S comp -DPR_LIGHTING_TRACE=1)
            set(trace_deps "${raster_shader_dir}/resident_lighting_trace.glsl")
            if(stage STREQUAL "wave.comp" OR stage STREQUAL "cache.comp")
              list(APPEND trace_options -DPR_LIGHTING_WAVE=1)
              list(APPEND trace_deps "${raster_shader_dir}/resident_wavefront.glsl")
            endif()
            if(stage STREQUAL "cache.comp")
              list(APPEND trace_options -DPR_LIGHTING_CACHE=1)
              list(APPEND trace_deps "${raster_shader_dir}/resident_reflection_cache.glsl")
            endif()
          endif()
          set(output "${CMAKE_BINARY_DIR}/${prefix}_footprint${mode_suffix}${suffix}.${stage}.spv")
          add_custom_command(OUTPUT "${output}"
            COMMAND "${GLSLANG_VALIDATOR}" -V ${target_options} -DPR_RASTER_FOOTPRINT=1
              ${normal_options} ${mode_options} ${grid_options} ${trace_options}
              "${raster_shader_dir}/resident.frag" -o "${output}"
            DEPENDS ${raster_dependencies} ${trace_deps} VERBATIM)
          list(APPEND shader_outputs "${output}")
        endforeach()
        if(mode STREQUAL "reflection_indirect_transport_lighting" AND grid STREQUAL "2")
          set(output "${CMAKE_BINARY_DIR}/${prefix}_visibility.frag.spv")
          add_custom_command(OUTPUT "${output}"
            COMMAND "${GLSLANG_VALIDATOR}" -V ${target_options} -DPR_RASTER_FOOTPRINT=1
              ${normal_options} ${mode_options} -DPR_LIGHTING_VISIBILITY=1
              "${raster_shader_dir}/resident.frag" -o "${output}"
            DEPENDS ${raster_dependencies} VERBATIM)
          list(APPEND shader_outputs "${output}")
        endif()
      endforeach()
    endforeach()
  endforeach()
endforeach()
set(output "${CMAKE_BINARY_DIR}/lighting_accumulate_reuse.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 -DPR_RESIDENT_REUSE=1
    "${raster_shader_dir}/lighting_accumulate.comp" -o "${output}"
  DEPENDS "${raster_shader_dir}/lighting_accumulate.comp" "${raster_shader_dir}/lighting_resolve.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
set(output "${CMAKE_BINARY_DIR}/resident_sky_lighting.frag.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 -DPR_LIGHTING_MRT=1
    "${raster_shader_dir}/resident_sky.frag" -o "${output}"
  DEPENDS "${raster_shader_dir}/resident_sky.frag" "${raster_shader_dir}/resident_environment.glsl"
    "${raster_shader_dir}/resident_display.glsl" "${raster_shader_dir}/resident_msaa.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
set(output "${CMAKE_BINARY_DIR}/resident_sky_visibility.frag.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 -DPR_LIGHTING_MRT=1 -DPR_LIGHTING_VISIBILITY=1
    "${raster_shader_dir}/resident_sky.frag" -o "${output}"
  DEPENDS "${raster_shader_dir}/resident_sky.frag" "${raster_shader_dir}/resident_environment.glsl"
    "${raster_shader_dir}/resident_display.glsl" "${raster_shader_dir}/resident_msaa.glsl" VERBATIM)
list(APPEND shader_outputs "${output}")
set(output "${CMAKE_BINARY_DIR}/lighting_temporal_motion.comp.spv")
add_custom_command(OUTPUT "${output}"
  COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2 -DPR_REFLECTION_MOTION=1
    "${raster_shader_dir}/lighting_temporal.comp" -o "${output}"
  DEPENDS "${raster_shader_dir}/lighting_temporal.comp" VERBATIM)
list(APPEND shader_outputs "${output}")
foreach(stage accumulate filter temporal queue queue_resolve)
  set(output "${CMAKE_BINARY_DIR}/lighting_${stage}.comp.spv")
  add_custom_command(OUTPUT "${output}"
    COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.2
      "${raster_shader_dir}/lighting_${stage}.comp" -o "${output}"
    DEPENDS "${raster_shader_dir}/lighting_${stage}.comp" "${raster_shader_dir}/lighting_resolve.glsl" VERBATIM)
  list(APPEND shader_outputs "${output}")
endforeach()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/native_shader_manifest.txt"
  CONTENT "$<JOIN:${shader_outputs},\n>\n")
add_custom_target(native_shaders ALL DEPENDS ${shader_outputs})
add_dependencies(phymeo_native native_shaders)
