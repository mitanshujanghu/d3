#pragma once

#include "layer.h"
#include <map>
#include <string>
#include <vector>

class MultiHeadAttention;
class PositionalEncoding;
class LayerNorm;
class Dense;
class ReLU;

class TransformerBlock final : public Layer {
private:
    int d_model;
    int num_heads;
    int ff_dim;
    int max_len;

    MultiHeadAttention* mha = nullptr;
    PositionalEncoding* pos_enc = nullptr;
    LayerNorm* norm1 = nullptr;
    Dense* ffn1 = nullptr;
    ReLU* relu = nullptr;
    Dense* ffn2 = nullptr;
    LayerNorm* norm2 = nullptr;

public:
    TransformerBlock(int d_model, int num_heads, int ff_dim = -1, int max_len = 512);

    TransformerBlock(const TransformerBlock&) = delete;
    TransformerBlock& operator=(const TransformerBlock&) = delete;

    TransformerBlock(TransformerBlock&& other) noexcept;
    TransformerBlock& operator=(TransformerBlock&& other) noexcept;

    ~TransformerBlock() override;

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;

    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
