#pragma once

#include "layer.h"
#include <map>
#include <string>
#include <vector>

class MultiHeadAttention final : public Layer {
private:
    int d_model;
    int num_heads;
    int head_dim;

    Node* W_q = nullptr;
    Node* W_k = nullptr;
    Node* W_v = nullptr;
    Node* W_o = nullptr;

public:
    MultiHeadAttention(int d_model, int num_heads);

    MultiHeadAttention(const MultiHeadAttention&) = delete;
    MultiHeadAttention& operator=(const MultiHeadAttention&) = delete;

    MultiHeadAttention(MultiHeadAttention&& other) noexcept;
    MultiHeadAttention& operator=(MultiHeadAttention&& other) noexcept;

    ~MultiHeadAttention() override;

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;

    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
