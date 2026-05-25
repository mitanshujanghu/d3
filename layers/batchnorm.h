#pragma once

#include "layer.h"
#include <map>
#include <string>

class BatchNorm final : public Layer {
private:
    int features;
    float eps;
    float momentum;
    bool training = true;

    Tensor running_mean;
    Tensor running_var;

    Node* gamma = nullptr;
    Node* beta = nullptr;

public:
    explicit BatchNorm(int features, float eps = 1e-5f, float momentum = 0.9f);

    BatchNorm(const BatchNorm&) = delete;
    BatchNorm& operator=(const BatchNorm&) = delete;

    BatchNorm(BatchNorm&& other) noexcept;
    BatchNorm& operator=(BatchNorm&& other) noexcept;

    ~BatchNorm();

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    void set_training(bool enabled) override {
        training = enabled;
    }
};
