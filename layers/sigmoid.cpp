#include "sigmoid.h"
#include "../autodiff/node.h"
#include <cmath>

class SigmoidNode : public Node {
public:
    SigmoidNode(Node* input)
        : Node(Tensor(input->value.shape))   // <-- CALL BASE CONSTRUCTOR
    {
        parents.push_back(input);

        for (int i = 0; i < value.size(); ++i) {
            float x = input->value.data[i];
            value.data[i] = 1.0f / (1.0f + std::exp(-x));
        }

        grad = Tensor(value.shape);
    }

    void backward() override {
        Node* input = parents[0];

        for (int i = 0; i < grad.size(); ++i) {
            float s = value.data[i];
            input->grad.data[i] += grad.data[i] * s * (1.0f - s);
        }
    }
};

Node* Sigmoid::forward(Node* input) {
    return new SigmoidNode(input);
}
