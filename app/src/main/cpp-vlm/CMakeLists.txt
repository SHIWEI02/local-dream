cmake_minimum_required(VERSION 3.18)
project(vlm_core C CXX)

# Standalone on-device VLM HTTP engine (libvlm_core.so).
# Deliberately independent of ../cpp/CMakeLists.txt so it does NOT require the
# Qualcomm QNN SDK: it links only MNN (LLM + vision via LLM_SUPPORT_VISION).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CPP_3RDPARTY "${CMAKE_CURRENT_SOURCE_DIR}/../cpp/3rdparty")
set(MNN_ROOT_DIR "${CPP_3RDPARTY}/MNN")

set(MNN_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(MNN_SEP_BUILD OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_LLM ON CACHE BOOL "" FORCE)
set(MNN_BUILD_OPENCV ON CACHE BOOL "" FORCE)
set(MNN_BUILD_LLM_OMNI OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_AUDIO OFF CACHE BOOL "" FORCE)
set(MNN_IMGCODECS OFF CACHE BOOL "" FORCE)
set(MNN_LLM_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MNN_LLM_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(LLM_SUPPORT_HTTP_RESOURCE OFF CACHE BOOL "" FORCE)

set(MNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_CONVERTER OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_QUANTOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TRAIN OFF CACHE BOOL "" FORCE)
set(MNN_EVALUATION OFF CACHE BOOL "" FORCE)
set(MNN_JNI OFF CACHE BOOL "" FORCE)

set(MNN_OPENCL OFF CACHE BOOL "" FORCE)
set(MNN_OPENGL OFF CACHE BOOL "" FORCE)
set(MNN_VULKAN OFF CACHE BOOL "" FORCE)

set(MNN_LOW_MEMORY ON CACHE BOOL "" FORCE)
set(MNN_SUPPORT_TRANSFORMER_FUSE ON CACHE BOOL "" FORCE)
set(MNN_BUILD_FOR_ANDROID ON CACHE BOOL "" FORCE)
# Same switch the SD engine uses when building an executable binary that will
# be launched via ProcessBuilder (adds -pie -fPIE and skips header-copy hooks).
set(MNN_BUILD_FOR_ANDROID_COMMAND ON CACHE BOOL "" FORCE)
set(MNN_USE_LOGCAT OFF CACHE BOOL "" FORCE)

add_subdirectory("${MNN_ROOT_DIR}" "${CMAKE_BINARY_DIR}/mnn_build" EXCLUDE_FROM_ALL)

add_executable(vlm_core vlm_server.cpp)

set_target_properties(vlm_core PROPERTIES
    OUTPUT_NAME "libvlm_core.so"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/${CMAKE_ANDROID_ARCH_ABI}"
    SUFFIX ""
)

target_include_directories(vlm_core PRIVATE
    ${MNN_ROOT_DIR}/include
    ${MNN_ROOT_DIR}/tools/cv/include
    ${MNN_ROOT_DIR}/transformers/llm/engine/include
    ${CPP_3RDPARTY}/cpp-httplib
    ${CPP_3RDPARTY}/json/include
    ${CPP_3RDPARTY}/json/include/nlohmann
    ${CPP_3RDPARTY}/stb
)

# MNN builds itself with -fno-exceptions/-fno-rtti in its own subdirectory;
# our translation unit uses exceptions for JSON/HTTP error handling.
target_compile_options(vlm_core PRIVATE -O3 -fexceptions -frtti -Wall -Wno-unused-parameter)

target_link_options(vlm_core PRIVATE
    "-pie"
    "-Wl,--gc-sections"
    "-Wl,-z,max-page-size=16384"
)

# Link MNN (static archive embeds llm and MNNOpenCV objects when MNN_SEP_BUILD=OFF)
# plus platform libs. MNN also propagates log/m/android/Threads PUBLIC.
target_link_libraries(vlm_core PRIVATE MNN log android dl m)
