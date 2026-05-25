#pragma once
#include <vector>
#include "node.h"

class Model {
public:
    Model() = default;

    // Prevent accidental copy
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // Allow move
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;

    virtual ~Model() = default;

    virtual Node* forward(Node* x) = 0;
    virtual void parameters(std::vector<Node*>& params) = 0;

    virtual void set_training(bool enabled) {
        (void)enabled;
    }

    void train() {
        set_training(true);
    }

    void eval() {
        set_training(false);
    }
};
