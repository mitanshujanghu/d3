#pragma once

#include "layer.h"
#include "../tensor/tensor.h"
#include <map>
#include <string>
#include <vector>

class GRU final : public Layer {
private:
    int input_size;
    int hidden_size;

    Node* Wxz = nullptr;
    Node* Whz = nullptr;
    Node* bz = nullptr;

    Node* Wxr = nullptr;
    Node* Whr = nullptr;
    Node* br = nullptr;

    Node* Wxh = nullptr;
    Node* Whh = nullptr;
    Node* bh = nullptr;

    Tensor hidden_state;

public:
    GRU(int input_size, int hidden_size);

    GRU(const GRU&) = delete;
    GRU& operator=(const GRU&) = delete;

    GRU(GRU&& other) noexcept;
    GRU& operator=(GRU&& other) noexcept;

    ~GRU() override;

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    void reset_state();
};
