add_library(autodiff
    node.cpp
)

target_include_directories(autodiff PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(autodiff PUBLIC tensor)

if(ENABLE_OPENMP)
    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(autodiff PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(autodiff PUBLIC GOD_USE_OPENMP=1)
    endif()
endif()
