add_library(tensor
    tensor.cpp
    tensor_pool.cpp
)

option(ENABLE_TENSOR_AVX "Enable AVX2 tensor kernels" ON)
option(ENABLE_OPENMP "Enable OpenMP parallel loops" ON)

if(ENABLE_TENSOR_AVX)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|X86_64|AMD64|amd64|x64|X64|i[3-6]86")
        if(MSVC)
            target_compile_options(tensor PRIVATE /arch:AVX2)
        else()
            target_compile_options(tensor PRIVATE -mavx2)
        endif()
    endif()
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(tensor PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(tensor PUBLIC GOD_USE_OPENMP=1)
    endif()
endif()

target_include_directories(tensor PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
