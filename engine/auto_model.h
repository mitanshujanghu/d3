#pragma once

#include "../tensor/tensor.h"
#include <string>
#include "sequential.h"
#include "../layers/dense.h"
#include "../layers/relu.h"
#include "../layers/dense_relu.h"
#include "../layers/conv2d.h"
#include "../layers/maxpool2d.h"
#include "../layers/flatten.h"
#include "../layers/gru.h"
#include "../layers/lstm.h"
#include "../layers/rnn.h"
#include "../layers/transformer_block.h"
#include "../trainer/trainer.h"
#include "../automl/data_analyzer.h"
#include "../automl/training_selector.h"

class AutoModel final {
private:
    Sequential* model = nullptr;
    Trainer trainer;

    void build_ann(int input_size, int output_size);
    void build_cnn(int height, int width, int output_size);
    void build_rnn(int input_size, int hidden_size);
    void build_lstm(int input_size, int hidden_size);
    void build_gru(int input_size, int hidden_size);
    void build_transformer(int d_model, int num_heads);

public:
    AutoModel() = default;

    // Disable copy (prevents double delete)
    AutoModel(const AutoModel&) = delete;
    AutoModel& operator=(const AutoModel&) = delete;

    // Enable move
    AutoModel(AutoModel&& other) noexcept;
    AutoModel& operator=(AutoModel&& other) noexcept;

    ~AutoModel();

    Node* forward(Node* x);
    void parameters(std::vector<Node*>& params);

    void fit(const Tensor& X,
             const Tensor& Y,
             int epochs = 50,
             float lr = 0.01f,
             int batch_size = 1);

    void save(const std::string& path);
    void load(const std::string& path);

    float evaluate_loss(const Tensor& X, const Tensor& Y);
};
