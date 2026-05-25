add_library(serialization
    serializer.cpp
)

target_include_directories(serialization PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(serialization PUBLIC tensor autodiff layers)
