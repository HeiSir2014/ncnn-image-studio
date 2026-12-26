cmake_policy(SET CMP0091 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

cmake_minimum_required(VERSION 3.14)
project(kandinsky-sr-ncnn-vulkan LANGUAGES CXX)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)
endif()

set(FLUX3_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../flux3-ncnn-vulkan/src" CACHE PATH "Path to flux3-ncnn-vulkan/src")
set(FLUX3_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../flux3-ncnn-vulkan/build" CACHE PATH "Path to prebuilt flux3-ncnn-vulkan/build")

set(KSR_CORE_SOURCES
    ksr_ops.cpp
    ksr_vae.cpp
    ksr_pipeline.cpp
    ${FLUX3_SRC_DIR}/quant_gemm.cpp
    ${FLUX3_SRC_DIR}/image_io.cpp
)

add_executable(kandinsky-sr-ncnn-vulkan main.cpp ${KSR_CORE_SOURCES})

set(KSR_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${FLUX3_SRC_DIR}
    ${FLUX3_SRC_DIR}/ncnn/src
    ${FLUX3_BUILD_DIR}/ncnn/src
    ${FLUX3_BUILD_DIR}/deps-install/include
)

target_include_directories(kandinsky-sr-ncnn-vulkan PRIVATE ${KSR_INCLUDES})

if(MSVC)
    target_compile_options(kandinsky-sr-ncnn-vulkan PRIVATE /GR-)
    target_compile_definitions(kandinsky-sr-ncnn-vulkan PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(kandinsky-sr-ncnn-vulkan PRIVATE -fno-rtti)
endif()

if(WIN32)
    set(KSR_NCNN_LIB_DIR "${FLUX3_BUILD_DIR}/ncnn/src/Release")
    set(KSR_GLSLANG_LIB_DIR "${FLUX3_BUILD_DIR}/ncnn/glslang/glslang/Release")
    set(KSR_OSDEP_LIB_DIR "${FLUX3_BUILD_DIR}/ncnn/glslang/glslang/OSDependent/Windows/Release")
    set(KSR_SPIRV_LIB_DIR "${FLUX3_BUILD_DIR}/ncnn/glslang/SPIRV/Release")
    set(KSR_CODEC_LIB_DIR "${FLUX3_BUILD_DIR}/deps-install/lib")
    target_link_directories(kandinsky-sr-ncnn-vulkan PRIVATE
        ${KSR_NCNN_LIB_DIR}
        ${KSR_GLSLANG_LIB_DIR}
        ${KSR_OSDEP_LIB_DIR}
        ${KSR_SPIRV_LIB_DIR}
        ${KSR_CODEC_LIB_DIR}
    )
    set(KSR_OPTIONAL_GLSLANG_LIBS "")
    foreach(_lib MachineIndependent GenericCodeGen OSDependent)
        find_library(KSR_OPT_${_lib} NAMES ${_lib}
            PATHS ${KSR_GLSLANG_LIB_DIR} ${KSR_OSDEP_LIB_DIR}
            NO_DEFAULT_PATH)
        if(KSR_OPT_${_lib})
            list(APPEND KSR_OPTIONAL_GLSLANG_LIBS "${KSR_OPT_${_lib}}")
        endif()
    endforeach()
    target_link_libraries(kandinsky-sr-ncnn-vulkan PRIVATE
        ncnn
        glslang
        ${KSR_OPTIONAL_GLSLANG_LIBS}
        SPIRV
        libpng18_static
        jpeg-static
        libwebp
        libsharpyuv
        zlibstatic
        ole32
        windowscodecs
    )
else()
    find_package(OpenMP)
    set(KSR_GLSLANG_LIB_DIR "${FLUX3_BUILD_DIR}/ncnn/glslang/glslang")
    set(KSR_OSDEP_LIB_DIR "${FLUX3_BUILD_DIR}/ncnn/glslang/glslang/OSDependent/Unix")
    target_link_directories(kandinsky-sr-ncnn-vulkan PRIVATE
        ${FLUX3_BUILD_DIR}/ncnn/src
        ${KSR_GLSLANG_LIB_DIR}
        ${KSR_OSDEP_LIB_DIR}
        ${FLUX3_BUILD_DIR}/ncnn/glslang/SPIRV
        ${FLUX3_BUILD_DIR}/deps-install/lib
        ${FLUX3_BUILD_DIR}/deps-install/lib64
    )
    set(KSR_OPTIONAL_GLSLANG_LIBS "")
    foreach(_lib MachineIndependent GenericCodeGen OSDependent)
        find_library(KSR_OPT_${_lib} NAMES ${_lib}
            PATHS ${KSR_GLSLANG_LIB_DIR} ${KSR_OSDEP_LIB_DIR}
            NO_DEFAULT_PATH)
        if(KSR_OPT_${_lib})
            list(APPEND KSR_OPTIONAL_GLSLANG_LIBS "${KSR_OPT_${_lib}}")
        endif()
    endforeach()
    set(KSR_CODEC_LIBS png jpeg webp sharpyuv z)
    set(KSR_GLSLANG_LIBS glslang ${KSR_OPTIONAL_GLSLANG_LIBS} SPIRV)
    if(APPLE)
        set(MOLTENVK_LIB "" CACHE FILEPATH "Optional static libMoltenVK.a")
        target_link_libraries(kandinsky-sr-ncnn-vulkan PRIVATE
            ncnn
            ${KSR_GLSLANG_LIBS}
            ${KSR_CODEC_LIBS}
        )
        if(MOLTENVK_LIB AND EXISTS "${MOLTENVK_LIB}")
            target_link_libraries(kandinsky-sr-ncnn-vulkan PRIVATE
                "${MOLTENVK_LIB}"
                "-framework Metal"
                "-framework Foundation"
                "-framework QuartzCore"
                "-framework CoreGraphics"
                "-framework IOSurface"
                "-framework AppKit"
                "-framework IOKit"
            )
        endif()
    else()
        target_link_libraries(kandinsky-sr-ncnn-vulkan PRIVATE
            ncnn
            ${KSR_GLSLANG_LIBS}
            ${KSR_CODEC_LIBS}
            pthread dl
        )
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(kandinsky-sr-ncnn-vulkan PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
