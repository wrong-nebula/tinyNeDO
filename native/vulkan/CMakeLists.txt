cmake_minimum_required(VERSION 3.24)
project(tinynedo_vulkan LANGUAGES C CXX)

include(CTest)
include(FetchContent)

find_package(Vulkan 1.3 REQUIRED COMPONENTS glslangValidator)
find_program(SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)

set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui" CACHE PATH "Dear ImGui source directory")
set(VK_INC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Vulkan-Headers/include" CACHE PATH "Vulkan headers")
if(NOT EXISTS "${IMGUI_DIR}/imgui.cpp" OR NOT EXISTS "${VK_INC}/vulkan/vulkan.h")
    message(FATAL_ERROR "Missing submodules. Run: git submodule update --init --recursive")
endif()

find_package(glfw3 3.3 CONFIG QUIET)
if(NOT TARGET glfw)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 7b6aead9fb88b3623e3b3725ebb42670cbe4c579 # 3.4
    )
    FetchContent_MakeAvailable(glfw)
endif()

set(SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(GLOB SHADERS CONFIGURE_DEPENDS shaders/*.comp shaders/*.vert shaders/*.frag)
set(SPVS)
foreach(SHADER IN LISTS SHADERS)
    get_filename_component(SHADER_NAME "${SHADER}" NAME)
    string(REGEX REPLACE "\\.comp$" "" SHADER_NAME "${SHADER_NAME}")
    set(SPV "${SPV_DIR}/${SHADER_NAME}.spv")
    add_custom_command(OUTPUT "${SPV}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPV_DIR}"
        COMMAND Vulkan::glslangValidator -V --target-env vulkan1.3 "${SHADER}" -o "${SPV}"
        COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${SPV}"
        DEPENDS "${SHADER}"
        VERBATIM
    )
    list(APPEND SPVS "${SPV}")
endforeach()
foreach(STAGE coopmat coopmat32)
    set(SHADER "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nedo_update_${STAGE}.comp")
    set(SPV "${SPV_DIR}/nedo_update_${STAGE}_64.spv")
    add_custom_command(OUTPUT "${SPV}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPV_DIR}"
        COMMAND Vulkan::glslangValidator -V --target-env vulkan1.3 -DUPDATE_VERTS=64 "${SHADER}" -o "${SPV}"
        COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${SPV}"
        DEPENDS "${SHADER}"
        VERBATIM
    )
    list(APPEND SPVS "${SPV}")
endforeach()
set(COOPMAT2_PROBE "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/coopmat2_probe.comp")
file(WRITE "${COOPMAT2_PROBE}"
    "#version 450\n#extension GL_NV_cooperative_matrix2 : require\nlayout(local_size_x=1) in;\nvoid main() {}\n")
execute_process(
    COMMAND "${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE}" -V --target-env vulkan1.3
        "${COOPMAT2_PROBE}" -o "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/coopmat2_probe.spv"
    RESULT_VARIABLE COOPMAT2_RESULT
    OUTPUT_QUIET ERROR_QUIET
)
if(COOPMAT2_RESULT EQUAL 0)
    message(STATUS "CoopMat2 shaders enabled")
    foreach(STAGE encode update)
        set(SHADER "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nedo_${STAGE}_coopmat32.comp")
        set(SPV "${SPV_DIR}/nedo_${STAGE}_coopmat2.spv")
        add_custom_command(OUTPUT "${SPV}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPV_DIR}"
            COMMAND Vulkan::glslangValidator -V --target-env vulkan1.3 -DCOOPMAT2=1 "${SHADER}" -o "${SPV}"
            COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${SPV}"
            DEPENDS "${SHADER}"
            VERBATIM
        )
        list(APPEND SPVS "${SPV}")
    endforeach()
    set(SHADER "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nedo_update_coopmat32.comp")
    set(SPV "${SPV_DIR}/nedo_update_coopmat2_64.spv")
    add_custom_command(OUTPUT "${SPV}"
        COMMAND Vulkan::glslangValidator -V --target-env vulkan1.3 -DCOOPMAT2=1 -DUPDATE_VERTS=64 "${SHADER}" -o "${SPV}"
        COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${SPV}"
        DEPENDS "${SHADER}"
        VERBATIM
    )
    list(APPEND SPVS "${SPV}")
else()
    message(STATUS "CoopMat2 shaders disabled: glslangValidator lacks GL_NV_cooperative_matrix2 support")
endif()
add_custom_target(tinynedo_shaders ALL DEPENDS ${SPVS})

add_library(tinynedo_vulkan STATIC src/tinynedo_vulkan.cpp)
target_compile_features(tinynedo_vulkan PUBLIC cxx_std_17)
target_include_directories(tinynedo_vulkan PUBLIC include "${VK_INC}")
target_link_libraries(tinynedo_vulkan PUBLIC Vulkan::Vulkan)

add_library(tinynedo_imgui STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp"
)
target_compile_features(tinynedo_imgui PUBLIC cxx_std_17)
target_include_directories(tinynedo_imgui PUBLIC "${IMGUI_DIR}" "${IMGUI_DIR}/backends" "${VK_INC}")
target_link_libraries(tinynedo_imgui PUBLIC glfw Vulkan::Vulkan)

set(TINYNEDO_APPS bench_vulkan bench_scenes_vulkan test_parity_vulkan conformance_vulkan demo_vulkan)
foreach(APP IN LISTS TINYNEDO_APPS)
    add_executable(${APP} "${APP}.cpp")
    target_link_libraries(${APP} PRIVATE tinynedo_vulkan)
    add_dependencies(${APP} tinynedo_shaders)
    set_target_properties(${APP} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endforeach()
target_link_libraries(demo_vulkan PRIVATE tinynedo_imgui)

if(MSVC)
    foreach(TARGET tinynedo_vulkan tinynedo_imgui ${TINYNEDO_APPS})
        target_compile_definitions(${TARGET} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
        target_compile_options(${TARGET} PRIVATE /utf-8 /permissive-)
    endforeach()
else()
    foreach(TARGET tinynedo_vulkan ${TINYNEDO_APPS})
        target_compile_options(${TARGET} PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
    endforeach()
endif()

get_filename_component(DEFAULT_WEIGHTS "${CMAKE_CURRENT_SOURCE_DIR}/../../weights/tiny_nedo_v3_w32.f16.bin" ABSOLUTE)
set(TINYNEDO_WEIGHTS "${DEFAULT_WEIGHTS}" CACHE FILEPATH "Tiny-NeDO FP16 weights")
foreach(APP IN LISTS TINYNEDO_APPS)
    target_compile_definitions(${APP} PRIVATE
        TINYNEDO_DEFAULT_WEIGHTS="${TINYNEDO_WEIGHTS}"
        TINYNEDO_DEFAULT_SPV_DIR="${SPV_DIR}"
    )
endforeach()
set_property(TARGET demo_vulkan PROPERTY VS_DEBUGGER_COMMAND_ARGUMENTS
    "--weights \"${TINYNEDO_WEIGHTS}\" --spv \"${SPV_DIR}\"")
foreach(APP bench_vulkan test_parity_vulkan)
    set_property(TARGET ${APP} PROPERTY VS_DEBUGGER_COMMAND_ARGUMENTS
        "\"${TINYNEDO_WEIGHTS}\" \"${SPV_DIR}\"")
endforeach()
if(BUILD_TESTING)
    add_test(NAME parity COMMAND test_parity_vulkan)
    add_test(NAME storage_device COMMAND test_parity_vulkan
        "${TINYNEDO_WEIGHTS}" "${SPV_DIR}" -1 --storage-only)
    set_tests_properties(storage_device PROPERTIES
        ENVIRONMENT "TINYNEDO_VK_MEMORY=device"
        TIMEOUT 60
        RUN_SERIAL TRUE
    )
    set_tests_properties(parity PROPERTIES
        TIMEOUT 300
        RUN_SERIAL TRUE
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    )
endif()
add_custom_target(demo
    COMMAND "$<TARGET_FILE:demo_vulkan>" --weights "${TINYNEDO_WEIGHTS}" --spv "${SPV_DIR}"
    DEPENDS demo_vulkan
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL
    VERBATIM
)
add_custom_target(run
    COMMAND "$<TARGET_FILE:bench_vulkan>" "${TINYNEDO_WEIGHTS}" "${SPV_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/vulkan_benchmark.json"
    DEPENDS bench_vulkan
    USES_TERMINAL
    VERBATIM
)
