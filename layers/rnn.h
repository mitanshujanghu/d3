#pragma once
#include "layer.h"
#include "../tensor/tensor.h"
#include <map>
#include <string>
#include <vector>

class SimpleRNN final : public Layer {
private:
    int input_size;
    int hidden_size;

    Node* Wx = nullptr;  // input weight
    Node* Wh = nullptr;  // hidden weight
    Node* b  = nullptr;  // bias

    Tensor hidden_state;  // persistent tensor state

public:
    SimpleRNN(int input_size, int hidden_size);

    SimpleRNN(const SimpleRNN&) = delete;
    SimpleRNN& operator=(const SimpleRNN&) = delete;

    SimpleRNN(SimpleRNN&& other) noexcept;
    SimpleRNN& operator=(SimpleRNN&& other) noexcept;

    ~SimpleRNN();

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    void reset_state();
};
