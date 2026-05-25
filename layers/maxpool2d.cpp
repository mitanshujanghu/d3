#include "maxpool2d.h"

#include <cassert>

MaxPool2D::MaxPool2D(int k, int s)
    : kernel(k),
      stride(s > 0 ? s : k)
{
    assert(kernel > 0);
    assert(stride > 0);
}

Node* MaxPool2D::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 4 && "MaxPool2D expects [N,C,H,W] input.");
    return new MaxPool2DNode(input, kernel, stride);
}

void MaxPool2D::parameters(std::vector<Node*>& params)
{
    (void)params;
}

std::string MaxPool2D::layer_type() const
{
    return "MaxPool2D";
}

std::map<std::string, int> MaxPool2D::get_config() const
{
    return {
        {"kernel", kernel},
        {"stride", stride}
    };
}
