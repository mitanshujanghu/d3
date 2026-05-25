#pragma once

#include "layer.h"
#include "dense.h"
#include <map>
#include <string>

class DenseReLU final : public Layer {
private:
    Dense dense;

public:
    DenseReLU(int in_features, int out_features)
        : dense(in_features, out_features) {}

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;

    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
