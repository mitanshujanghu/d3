add_library(automl
    data_analyzer.cpp
    model_selector.cpp
    training_selector.cpp
)

target_include_directories(automl PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(automl PUBLIC tensor)
