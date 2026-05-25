#include "dense_relu.h"
#include "../autodiff/node.h"

Node* DenseReLU::forward(Node* input)
{
    if (!input || input->value.shape.size() != 2) {
        Node* z = dense.forward(input);
        return new ReLUNode(z);
    }

    return new FusedDenseReLUNode(input, dense.weights(), dense.bias());
}

void DenseReLU::parameters(std::vector<Node*>& params)
{
    dense.parameters(params);
}

std::vector<Tensor*> DenseReLU::get_weights()
{
    return dense.get_weights();
}

std::string DenseReLU::layer_type() const
{
    return "DenseReLU";
}

std::map<std::string, int> DenseReLU::get_config() const
{
    return {
        {"in", dense.input_dim()},
        {"out", dense.output_dim()}
    };
}
