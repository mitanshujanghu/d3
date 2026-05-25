#pragma once

#include "layer.h"
#include <map>
#include <string>

class Embedding final : public Layer {
private:
    int vocab_size;
    int embed_dim;
    Node* weights_node = nullptr;

public:
    Embedding(int vocab_size, int embed_dim);

    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;

    Embedding(Embedding&& other) noexcept;
    Embedding& operator=(Embedding&& other) noexcept;

    ~Embedding();

    Node* forward(Node* input) override;
    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;

    Node* weights() { return weights_node; }
};
