#pragma once
#include "layer.h"

class Sigmoid : public Layer {
public:
    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>&) override {
        // no parameters
    }
};
