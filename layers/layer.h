#pragma once
#include <map>
#include <string>
#include <vector>
#include "../autodiff/node.h"
#include "../tensor/tensor.h"

class Layer {
public:
    Layer() = default;

    // Prevent copying (layers manage raw Node pointers)
    Layer(const Layer&) = delete;
    Layer& operator=(const Layer&) = delete;

    // Allow move
    Layer(Layer&&) = default;
    Layer& operator=(Layer&&) = default;

    virtual ~Layer() = default;

    virtual Node* forward(Node* input) = 0;
    virtual void parameters(std::vector<Node*>& params) = 0;

    virtual std::vector<Tensor*> get_weights() {
        return {};
    }

    virtual std::string layer_type() const {
        return "Layer";
    }

    virtual std::map<std::string, int> get_config() const {
        return {};
    }

    virtual void set_training(bool enabled) {
        (void)enabled;
    }
};
