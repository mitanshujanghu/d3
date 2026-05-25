#pragma once

#include "layer.h"
#include <map>
#include <string>
#include <vector>

class LayerNorm final : public Layer {
private:
    int d_model;
    float eps;

    Node* gamma = nullptr;
    Node* beta = nullptr;

public:
    LayerNorm(int d_model, float eps = 1e-5f);

    LayerNorm(const LayerNorm&) = delete;
    LayerNorm& operator=(const LayerNorm&) = delete;

    LayerNorm(LayerNorm&& other) noexcept;
    LayerNorm& operator=(LayerNorm&& other) noexcept;

    ~LayerNorm() override;

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;

    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
