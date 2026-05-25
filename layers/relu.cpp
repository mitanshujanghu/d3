#include "relu.h"

Node* ReLU::forward(Node* input)
{
    if (input && input->parents.size() == 2) {
        auto* add = dynamic_cast<AddNode*>(input);
        if (add) {
            Node* left = add->parents[0];
            Node* right = add->parents[1];

            auto* mm_left = dynamic_cast<MatMulNode*>(left);
            auto* mm_right = dynamic_cast<MatMulNode*>(right);

            MatMulNode* mm = nullptr;
            Node* bias = nullptr;

            if (mm_left) {
                mm = mm_left;
                bias = right;
            } else if (mm_right) {
                mm = mm_right;
                bias = left;
            }

            if (mm && mm->parents.size() == 2 &&
                bias &&
                bias->value.shape.size() == 2 &&
                bias->value.shape[0] == 1) {
                Node* mm_input = mm->parents[0];
                Node* mm_weight = mm->parents[1];

                if (mm_input->value.shape.size() == 2 &&
                    mm_weight->value.shape.size() == 2 &&
                    mm_input->value.shape[1] == mm_weight->value.shape[0] &&
                    bias->value.shape[1] == mm_weight->value.shape[1]) {
                    return new FusedDenseReLUNode(mm_input, mm_weight, bias);
                }
            }
        }
    }

    return new ReLUNode(input);
}
