# SmartVet phase 2: llama.cpp (pinned tag, cloned by CI into phone_app/third_party/llama.cpp) + a small JNI bridge.
# Build options follow llama.cpp examples/llama.android (CPU backends as loadable variants -> best ARM kernels at run time).
cmake_minimum_required(VERSION 3.22)
project("smartvet_llm" LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

set(GGML_SYSTEM_ARCH "ARM")
set(GGML_CPU_KLEIDIAI ON)
set(GGML_OPENMP ON)

set(LLAMA_SRC ${CMAKE_CURRENT_LIST_DIR}/../../../../third_party/llama.cpp)
if(NOT EXISTS ${LLAMA_SRC}/CMakeLists.txt)
    message(FATAL_ERROR "llama.cpp source missing at ${LLAMA_SRC} (CI clones it; see ci/phone_app.yml)")
endif()
add_subdirectory(${LLAMA_SRC} build-llama)

add_library(smartvet_llm SHARED smartvet_llm.cpp)
target_include_directories(smartvet_llm PRIVATE
        ${LLAMA_SRC}/include ${LLAMA_SRC}/common ${LLAMA_SRC}/ggml/include)
target_link_libraries(smartvet_llm llama llama-common android log)
