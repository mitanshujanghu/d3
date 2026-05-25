#pragma once
#include "layer.h"
#include <map>
#include <string>
#include <vector>

class Dense final : public Layer {
private:
    Node* W = nullptr;
    Node* b = nullptr;

    int in_features;
    int out_features;

public:
    Dense(int in_features, int out_features);

    // Disable copy (prevents double delete)
    Dense(const Dense&) = delete;
    Dense& operator=(const Dense&) = delete;

    // Enable move
    Dense(Dense&& other) noexcept;
    Dense& operator=(Dense&& other) noexcept;

    ~Dense();

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    Node* weights() { return W; }
    Node* bias() { return b; }

    int input_dim() const { return in_features; }
    int output_dim() const { return out_features; }
};
