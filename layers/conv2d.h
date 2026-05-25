#pragma once
#include "layer.h"
#include <map>
#include <string>
#include <vector>

class Conv2D final : public Layer {
private:
    int in_channels;
    int out_channels;
    int kernel_size;
    int stride;
    int padding;

    Node* W = nullptr;  // [out_channels, in_channels, k, k]
    Node* b = nullptr;  // [out_channels]

public:
    explicit Conv2D(int kernel_size,
                    int in_channels = 1,
                    int out_channels = 1,
                    int stride = 1,
                    int padding = 0);

    // Disable copy (prevents double delete)
    Conv2D(const Conv2D&) = delete;
    Conv2D& operator=(const Conv2D&) = delete;

    // Enable move
    Conv2D(Conv2D&& other) noexcept;
    Conv2D& operator=(Conv2D&& other) noexcept;

    ~Conv2D();

    Node* forward(Node* input) override;

    void parameters(std::vector<Node*>& params) override;
    std::vector<Tensor*> get_weights() override;
    std::string layer_type() const override;
    std::map<std::string, int> get_config() const override;
};
