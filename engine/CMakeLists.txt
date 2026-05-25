add_library(engine
    engine.cpp
    device.cpp
    ann_model.cpp
    cnn_model.cpp
    sequential.cpp
    auto_model.cpp
)


target_include_directories(engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(engine PUBLIC tensor autodiff layers trainer serialization automl)
