#pragma once
#include "model.h"
#include "../layers/conv2d.h"
#include "../layers/relu.h"
#include "../layers/maxpool2d.h"
#include "../layers/flatten.h"
#include "../layers/dense_relu.h"
#include "../layers/dense.h"

class CNNModel : public Model {
private:
    Conv2D conv;
    ReLU relu;
    MaxPool2D pool;
    Flatten flatten;
    DenseReLU head1;
    Dense head2;

public:
    CNNModel(int in_channels,
             int height,
             int width,
             int out_classes)
        : conv(3, in_channels, 4, 1, 1),
          pool(2, 2),
          head1(4 * ((height - 2) / 2 + 1) * ((width - 2) / 2 + 1), 16),
          head2(16, out_classes)
    {
    }

    Node* forward(Node* x) override {
        x = conv.forward(x);
        x = relu.forward(x);
        x = pool.forward(x);
        x = flatten.forward(x);
        x = head1.forward(x);
        x = head2.forward(x);
        return x;
    }

    void parameters(std::vector<Node*>& params) override {
        conv.parameters(params);
        head1.parameters(params);
        head2.parameters(params);
    }
};
