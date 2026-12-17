# 如果 CMake 找不到 CUDA，
# 可以加上 -T "cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9" 來指定
# -T 是 CMake 的 toolset 參數，會傳給 Visual Studio 產生器，用來指定要用哪一套編譯工具
#
# 如果改用 Ninja，要換成 -DCMAKE_CUDA_COMPILER=".../v12.9/bin/nvcc.exe"
cmake_minimum_required(VERSION 3.18)

# 預設 GPU 架構：沒指定就編譯成本機 GPU 的架構 (需 CMake >= 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(CudaRender LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

# GLM：優先用 vcpkg / find_package，找不到時可用 -DGLM_INCLUDE_DIR=... 手動指定
find_package(glm CONFIG QUIET)
if(NOT glm_FOUND)
    set(GLM_INCLUDE_DIR "" CACHE PATH "Path to GLM headers (folder containing glm/glm.hpp)")
    if(NOT EXISTS "${GLM_INCLUDE_DIR}/glm/glm.hpp")
        message(FATAL_ERROR "GLM not found. Use vcpkg (vcpkg.json) or pass -DGLM_INCLUDE_DIR=<path>.")
    endif()
endif()

add_library(Render SHARED
    main.cpp
    buffer.cpp
    render.cu
)

target_include_directories(Render PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(glm_FOUND)
    target_link_libraries(Render PRIVATE glm::glm)
else()
    target_include_directories(Render PRIVATE ${GLM_INCLUDE_DIR})
endif()

target_link_libraries(Render PRIVATE CUDA::cudart_static)

set_target_properties(Render PROPERTIES
    # 原本的 extern "C" 函式沒有 __declspec(dllexport)，讓 CMake 自動匯出所有符號
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    CUDA_RUNTIME_LIBRARY Static
    POSITION_INDEPENDENT_CODE ON
    # 輸出成 libRender.dll / libRender.so，跟原本 compile.sh 一樣放在原始碼資料夾
    PREFIX ""
    OUTPUT_NAME libRender
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}
    RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_CURRENT_SOURCE_DIR}
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}
    LIBRARY_OUTPUT_DIRECTORY_DEBUG ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(Render PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O2>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/O2>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-O2>
)
