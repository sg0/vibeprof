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

if (DEFINED ENV{PE_ENV} OR DEFINED ENV{CRAYPE_VERSION})
    set(_vibeprof_is_cray ON)
else()
    set(_vibeprof_is_cray OFF)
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
    # HPE Cray PE: the wrappers link MPI and other PE libraries by name, without a run path, so at run time
    # the engine would take whatever the job's modules put on LD_LIBRARY_PATH. When the application uses
    # another PrgEnv (e.g. PrgEnv-nvidia), its Cray MPICH directory has no libmpi_gnu_*. Record the build
    # environment's library directories as the engine's run path (DT_RPATH, which also covers the MPI
    # library's own dependencies): MPICH_DIR/lib, the -L directories the wrapper links with, the PE
    # library path, and the compiler's runtime (libstdc++, libgomp) when it is not in the system directories.
    option(VIBEPROF_LLM_RPATH "record the build environment's MPI and runtime library directories in vibeprof_llm"
           ${_vibeprof_is_cray})
    if (VIBEPROF_LLM_RPATH)
        set(_rp "")
        foreach (_d "$ENV{MPICH_DIR}" "$ENV{CRAY_MPICH_DIR}")
            if (_d AND IS_DIRECTORY "${_d}/lib")
                list(APPEND _rp "${_d}/lib")
            endif()
        endforeach()
        if (DEFINED ENV{PE_ENV})
            execute_process(COMMAND ${CMAKE_CXX_COMPILER} --cray-print-opts=libs
                            OUTPUT_VARIABLE _libs ERROR_QUIET RESULT_VARIABLE _r OUTPUT_STRIP_TRAILING_WHITESPACE)
            if (_r EQUAL 0)
                string(REGEX MATCHALL "-L[^ ,]+" _ls "${_libs}")
                foreach (_l ${_ls})
                    string(SUBSTRING "${_l}" 2 -1 _d)
                    if (IS_DIRECTORY "${_d}")
                        list(APPEND _rp "${_d}")
                    endif()
                endforeach()
            endif()
        endif()
        string(REPLACE ":" ";" _pe "$ENV{CRAY_LD_LIBRARY_PATH}")
        list(APPEND _rp ${_pe})
        foreach (_lib libstdc++.so.6 libgomp.so.1)
            execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=${_lib}
                            OUTPUT_VARIABLE _f ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
            if (IS_ABSOLUTE "${_f}" AND EXISTS "${_f}")
                get_filename_component(_f "${_f}" REALPATH)
                get_filename_component(_d "${_f}" DIRECTORY)
                if (NOT _d MATCHES "^/(usr/)?lib(64)?(/x86_64-linux-gnu)?$")
                    list(APPEND _rp "${_d}")
                endif()
            endif()
        endforeach()
        list(FILTER _rp EXCLUDE REGEX "^$")
        list(REMOVE_DUPLICATES _rp)
        if (_rp)
            set_target_properties(vibeprof_llm PROPERTIES BUILD_RPATH "${_rp}" INSTALL_RPATH "${_rp}")
            target_link_options(vibeprof_llm PRIVATE "LINKER:--disable-new-dtags")
            string(REPLACE ";" ":" _rps "${_rp}")
            message(STATUS "vibeprof-llm: run path ${_rps}")
        endif()
    endif()
    # The build environment's library path, for running the engine from a job that loads other modules
    # (vibeprof_report.py puts it in front of LD_LIBRARY_PATH for the LLM step only).
    file(WRITE "${CMAKE_BINARY_DIR}/vibeprof_llm.env" "LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}\n")
    install(TARGETS vibeprof_llm RUNTIME DESTINATION bin)
endif()
