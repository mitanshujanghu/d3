#pragma once

#include "layer.h"
#include <map>
#include <string>

class Dropout final : public Layer {
private:
    float p;
    Tensor mask;
    bool training;

public:
    explicit Dropout(float drop_prob = 0.5f);

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;

    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    void set_training(bool enabled) override {
        training = enabled;
    }
};
