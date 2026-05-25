add_library(layers
    dense.cpp
    dense_relu.cpp
    relu.cpp
    sigmoid.cpp
    multihead_attention.cpp
    positional_encoding.cpp
    layer_norm.cpp
    transformer_block.cpp
    conv2d.cpp
    maxpool2d.cpp
    embedding.cpp
    flatten.cpp
    rnn.cpp
    lstm.cpp
    gru.cpp
    batchnorm.cpp
    dropout.cpp
)

target_include_directories(layers PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(layers PUBLIC tensor autodiff)
