#pragma once

#include "layer.h"
#include "../tensor/tensor.h"
#include <map>
#include <string>
#include <vector>

class LSTM final : public Layer {
private:
    int input_size;
    int hidden_size;

    Node* Wxi = nullptr;
    Node* Whi = nullptr;
    Node* bi = nullptr;

    Node* Wxf = nullptr;
    Node* Whf = nullptr;
    Node* bf = nullptr;

    Node* Wxg = nullptr;
    Node* Whg = nullptr;
    Node* bg = nullptr;

    Node* Wxo = nullptr;
    Node* Who = nullptr;
    Node* bo = nullptr;

    Tensor hidden_state;
    Tensor cell_state;

public:
    LSTM(int input_size, int hidden_size);

    LSTM(const LSTM&) = delete;
    LSTM& operator=(const LSTM&) = delete;

    LSTM(LSTM&& other) noexcept;
    LSTM& operator=(LSTM&& other) noexcept;

    ~LSTM() override;

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    void reset_state();
};
