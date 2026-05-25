cmake_minimum_required(VERSION 3.16)
project(NeuralEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
    add_compile_options(/W4)
    add_compile_options($<$<NOT:$<CONFIG:Debug>>:/O2>)
else()
    add_compile_options(-Wall -Wextra -O2)
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found; parallel kernels enabled where supported.")
else()
    message(STATUS "OpenMP not found; building without OpenMP support.")
endif()

add_subdirectory(autodiff)
add_subdirectory(tensor)
add_subdirectory(layers)
add_subdirectory(serialization)
add_subdirectory(trainer)
add_subdirectory(engine)
add_subdirectory(automl)

# Consolidated test suite covering all test scenarios
add_executable(test_master_all tests/test_master_all.cpp)
target_include_directories(test_master_all PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_master_all tensor autodiff layers trainer engine)

# Optional: Dedicated benchmark tool for performance profiling
add_executable(test_week5_benchmark tests/test_week5_benchmark.cpp)
target_include_directories(test_week5_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_week5_benchmark tensor autodiff layers trainer engine)

# Dedicated benchmark test with BatchNorm/Dropout integration
add_executable(test_benchmark tests/test_benchmark.cpp)
target_include_directories(test_benchmark PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_benchmark tensor autodiff layers trainer engine)

# Dedicated Week 6 feature tests
add_executable(test_week6_all tests/test_week6_all.cpp)
target_include_directories(test_week6_all PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_week6_all tensor autodiff layers trainer engine)

# Dedicated Week 7 performance scaling tests
add_executable(test_week7_performance tests/test_week7_performance.cpp)
target_include_directories(test_week7_performance PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_week7_performance tensor autodiff layers trainer engine)

# Dedicated Week 8 serialization and checkpoint tests
add_executable(test_week8_serialization tests/test_week8_serialization.cpp)
target_include_directories(test_week8_serialization PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_week8_serialization tensor autodiff layers serialization trainer engine)

# Dedicated transformer block tests
add_executable(test_transformer tests/test_transformer.cpp)
target_include_directories(test_transformer PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_transformer tensor autodiff layers serialization trainer engine)

add_executable(test_sequence_models tests/test_sequence_models.cpp)
target_include_directories(test_sequence_models PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_sequence_models tensor autodiff layers serialization trainer engine)

add_executable(test_automl
    tests/test_automl.cpp
    automl/data_analyzer.cpp
    automl/model_selector.cpp
    automl/training_selector.cpp
)
target_include_directories(test_automl PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_automl tensor autodiff layers trainer engine automl)

# Tooling and usability features
add_executable(test_tools
    tests/test_tools.cpp
    tools/graph_exporter.cpp
    tools/plotter.cpp
    tools/config_loader.cpp
    tools/cli.cpp
)
target_include_directories(test_tools PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_tools tensor autodiff layers serialization trainer engine)

add_executable(train
    tools/train_main.cpp
    tools/cli.cpp
    tools/config_loader.cpp
    tools/graph_exporter.cpp
    tools/plotter.cpp
)
target_include_directories(train PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(train tensor autodiff layers serialization trainer engine)

add_executable(train_webapp
    tools/web_server.cpp
    tools/tabular_workbench.cpp
    tools/graph_exporter.cpp
    tools/plotter.cpp
)
target_include_directories(train_webapp PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(train_webapp tensor autodiff layers serialization trainer engine)
target_compile_definitions(train_webapp PRIVATE TRAINING_UI_FILE="${CMAKE_SOURCE_DIR}/web/index.html")

if(OpenMP_CXX_FOUND)
    target_link_libraries(test_week7_performance OpenMP::OpenMP_CXX)
    target_link_libraries(test_week8_serialization OpenMP::OpenMP_CXX)
    target_link_libraries(test_transformer OpenMP::OpenMP_CXX)
    target_link_libraries(test_sequence_models OpenMP::OpenMP_CXX)
    target_link_libraries(test_automl OpenMP::OpenMP_CXX)
    target_link_libraries(test_tools OpenMP::OpenMP_CXX)
    target_link_libraries(train OpenMP::OpenMP_CXX)
    target_link_libraries(train_webapp OpenMP::OpenMP_CXX)
endif()

if(WIN32)
    target_link_libraries(test_master_all gdiplus)
    target_link_libraries(test_week6_all gdiplus)
    target_link_libraries(test_week7_performance gdiplus)
    target_link_libraries(test_week8_serialization gdiplus)
    target_link_libraries(test_transformer gdiplus)
    target_link_libraries(test_sequence_models gdiplus)
    target_link_libraries(test_automl gdiplus)
    target_link_libraries(test_tools gdiplus)
    target_link_libraries(train gdiplus)
    target_link_libraries(train_webapp gdiplus)
endif()
