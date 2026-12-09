cmake_minimum_required(VERSION 3.20)
project(phymeo_instanced_floor LANGUAGES CXX)
find_package(Vulkan REQUIRED)
find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslang HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
add_library(phymeo_floor SHARED floor.cpp)
target_compile_features(phymeo_floor PRIVATE cxx_std_17)
target_link_libraries(phymeo_floor PRIVATE Vulkan::Vulkan ${CMAKE_DL_LIBS})
set_target_properties(phymeo_floor PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
foreach(configuration DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set_target_properties(phymeo_floor PROPERTIES RUNTIME_OUTPUT_DIRECTORY_${configuration} "${CMAKE_CURRENT_BINARY_DIR}")
endforeach()
function(add_floor_shader filename shader)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${filename}.spv")
  add_custom_command(OUTPUT "${out}" COMMAND "${GLSLANG_VALIDATOR}"
    -V --target-env vulkan1.1 ${ARGN} "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" -o "${out}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${shader}" "${CMAKE_CURRENT_SOURCE_DIR}/floor_light.glsl"
      "${CMAKE_CURRENT_SOURCE_DIR}/floor_model.glsl" VERBATIM)
  set(outputs ${outputs} "${out}" PARENT_SCOPE)
endfunction()

# The camera vertex ABI is unchanged. Legacy hosts still look up the original
# shadow filenames and expose just a 64-byte camera push constant to vertices.
add_floor_shader(floor.vert floor.vert)
add_floor_shader(shared_floor.vert floor.vert -DFLOOR_SHARED_MATRICES=1)
add_floor_shader(floor.frag floor.frag)
add_floor_shader(floor_shadow.vert floor_shadow.vert)
add_floor_shader(shared_floor_shadow.vert floor_shadow.vert -DFLOOR_SHARED_MATRICES=1)
add_floor_shader(v2_floor.frag floor.frag -DFLOOR_SHADOW_REGION=1)
add_floor_shader(v2_floor_shadow.vert floor_shadow.vert -DFLOOR_SHADOW_REGION=1)
add_floor_shader(v2_shared_floor_shadow.vert floor_shadow.vert -DFLOOR_SHADOW_REGION=1 -DFLOOR_SHARED_MATRICES=1)
add_custom_target(floor_shaders ALL DEPENDS ${outputs})
add_dependencies(phymeo_floor floor_shaders)

include(GNUInstallDirs)
install(TARGETS phymeo_floor RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
if(WIN32)
  install(FILES ${outputs} DESTINATION "${CMAKE_INSTALL_BINDIR}")
else()
  install(FILES ${outputs} DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
