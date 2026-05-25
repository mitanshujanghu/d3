#pragma once

#include "layer.h"
#include <map>
#include <string>

class PositionalEncoding final : public Layer {
private:
    int d_model;
    int max_len;
    Tensor pe;

public:
    PositionalEncoding(int d_model, int max_len = 512);

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;

    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
