#pragma once
#include "layer.h"
#include <map>
#include <string>

class ReLU final : public Layer {
public:
    ReLU() = default;

    // Prevent copy (consistent with other layers)
    ReLU(const ReLU&) = delete;
    ReLU& operator=(const ReLU&) = delete;

    // Allow move
    ReLU(ReLU&&) = default;
    ReLU& operator=(ReLU&&) = default;

    ~ReLU() override = default;

    Node* forward(Node* input) override;

    // ReLU has no learnable parameters
    void parameters(std::vector<Node*>&) override {}
    std::string layer_type() const override { return "ReLU"; }
    std::map<std::string, int> get_config() const override { return {}; }
};
