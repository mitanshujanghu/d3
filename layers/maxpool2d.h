#pragma once

#include "layer.h"
#include <map>
#include <string>

class MaxPool2D final : public Layer {
private:
    int kernel;
    int stride;

public:
    explicit MaxPool2D(int kernel, int stride = -1);

    MaxPool2D(const MaxPool2D&) = delete;
    MaxPool2D& operator=(const MaxPool2D&) = delete;

    MaxPool2D(MaxPool2D&&) = default;
    MaxPool2D& operator=(MaxPool2D&&) = default;

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
