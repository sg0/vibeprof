cmake_minimum_required(VERSION 3.18)
project(vibeprof_all C CXX)

# One build for both parts of the repository:
#   VIBEPROF_BUILD_PROFILER  the profiler in vibeprof/ (libvibeprof.so, tools' test programs) -> build/vibeprof/
#   VIBEPROF_BUILD_LLM       vibeprof_llm, the llama.cpp-based engine (needs LLAMA_CPP_DIR)     -> build/
# The profiler can also be built on its own: cmake -S vibeprof -B vibeprof/build
option(VIBEPROF_BUILD_PROFILER "build the profiler (vibeprof/)" ON)
option(VIBEPROF_BUILD_LLM      "build vibeprof_llm (needs llama.cpp)" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if (VIBEPROF_BUILD_PROFILER)
    add_subdirectory(vibeprof)
endif()

if (VIBEPROF_BUILD_LLM)
    find_package(MPI REQUIRED COMPONENTS CXX)
    find_package(Threads REQUIRED)

    # Path to a llama.cpp source checkout. It is built in-tree as *static* libraries
    # so llama.cpp runs inside each MPI process (no server). Pass GPU options straight
    # through, e.g. -DGGML_CUDA=ON, -DGGML_HIP=ON, -DGGML_SYCL=ON, -DGGML_VULKAN=ON.
    set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp" CACHE PATH "llama.cpp source directory")
    if (NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
        message(FATAL_ERROR "llama.cpp not found at LLAMA_CPP_DIR=${LLAMA_CPP_DIR} "
                            "(set -DLLAMA_CPP_DIR=..., or -DVIBEPROF_BUILD_LLM=OFF to build only the profiler)")
    endif()

    set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
    set(LLAMA_CURL            OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)   # common_speculative, common_sampler, chat templates
    add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

    # GPU-direct KV transfer (--kv-transport device) needs llama.cpp with the split-state API from
    # patches/llama.cpp-state-seq-split.patch; without it the build still works with --kv-transport host.
    file(READ "${LLAMA_CPP_DIR}/include/llama.h" _llama_h)
    string(FIND "${_llama_h}" "LLAMA_STATE_SEQ_SPLIT_API" _split_pos)
    if (_split_pos EQUAL -1)
        message(STATUS "vibeprof-llm: split-state API not found in llama.cpp: --kv-transport device unavailable "
                       "(apply patches/llama.cpp-state-seq-split.patch to enable it)")
    else()
        message(STATUS "vibeprof-llm: split-state API found: --kv-transport device available")
    endif()

    add_executable(vibeprof_llm src/vibeprof_llm.cpp)
    target_link_libraries(vibeprof_llm PRIVATE llama-common llama ggml MPI::MPI_CXX Threads::Threads)
    # HPE Cray PE: the wrappers link MPI and other PE libraries by name, without a run path, so the engine
    # would pick up whatever the run-time modules put on LD_LIBRARY_PATH. Record the build environment's
    # PE library directories (CRAY_LD_LIBRARY_PATH) as a run path, so an engine built under PrgEnv-gnu
    # still finds its MPI (libmpi_gnu_*) inside a job that loads another PrgEnv for the application.
    if (DEFINED ENV{CRAY_LD_LIBRARY_PATH})
        string(REPLACE ":" ";" _pe_rpath "$ENV{CRAY_LD_LIBRARY_PATH}")
        list(FILTER _pe_rpath EXCLUDE REGEX "^$")
        set_target_properties(vibeprof_llm PROPERTIES BUILD_RPATH "${_pe_rpath}" INSTALL_RPATH "${_pe_rpath}")
    endif()
    install(TARGETS vibeprof_llm RUNTIME DESTINATION bin)
endif()
