#pragma once

#include "layer.h"
#include <map>
#include <string>

class Flatten final : public Layer {
public:
    Flatten() = default;

    Flatten(const Flatten&) = delete;
    Flatten& operator=(const Flatten&) = delete;

    Flatten(Flatten&&) = default;
    Flatten& operator=(Flatten&&) = default;

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;
    std::string layer_type() const override { return "Flatten"; }
    std::map<std::string, int> get_config() const override { return {}; }
};
