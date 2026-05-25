#include "flatten.h"

#include <cassert>

Node* Flatten::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() >= 2 && "Flatten expects tensor rank >= 2.");
    return new FlattenNode(input);
}

void Flatten::parameters(std::vector<Node*>& params)
{
    (void)params;
}
