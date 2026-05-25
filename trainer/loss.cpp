#include "loss.h"
#include "node.h"
#include <cmath>
#include <algorithm>

MSELossNode::MSELossNode(Node* pred, Node* target)
    : Node(Tensor({1}))
{
    parents.push_back(pred);
    parents.push_back(target);

    const int n = pred->value.size();
    float sum_sq = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float diff = pred->value.data[i] - target->value.data[i];
        sum_sq += diff * diff;
    }
    value.data[0] = sum_sq / static_cast<float>(n);
}

void MSELossNode::backward()
{
    Node* pred = parents[0];
    Node* target = parents[1];

    const int n = pred->value.size();
    if (n <= 0) {
        return;
    }

    const float scale = 2.0f * grad.data[0] / static_cast<float>(n);
    for (int i = 0; i < n; ++i) {
        const float diff = pred->value.data[i] - target->value.data[i];
        pred->grad.data[i] += scale * diff;
    }
}


Node* MSELoss::forward(Node* pred, Node* target) {
    return new MSELossNode(pred, target);
}

// ---------------- BCE ----------------
// BCE = -[ y*log(p) + (1-y)*log(1-p) ]
Node* BCELoss::forward(Node* pred, Node* target) {

    const std::vector<int>& shape = pred->value.shape;

    // eps constant for numerical stability
    Tensor eps_tensor(shape);
    for (int i = 0; i < eps_tensor.size(); ++i)
        eps_tensor.data[i] = 1e-7f;
    LeafNode* eps = new LeafNode(eps_tensor);

    // Clamp: p + eps
    Node* p_safe = new AddNode(pred, eps);

    // log(p)
    Node* log_p = new LogNode(p_safe);

    // 1 - p
    Tensor one_tensor(shape);
    for (int i = 0; i < one_tensor.size(); ++i)
        one_tensor.data[i] = 1.0f;
    LeafNode* one = new LeafNode(one_tensor);

    Tensor minus_one_tensor(shape);
    for (int i = 0; i < minus_one_tensor.size(); ++i)
        minus_one_tensor.data[i] = -1.0f;
    LeafNode* minus_one = new LeafNode(minus_one_tensor);

    Node* neg_p = new MulNode(pred, minus_one);
    Node* one_minus_p = new AddNode(one, neg_p);

    // Clamp: (1 - p) + eps
    Node* one_minus_p_safe = new AddNode(one_minus_p, eps);

    Node* log_one_minus_p = new LogNode(one_minus_p_safe);

    // y * log(p)
    Node* term1 = new MulNode(target, log_p);

    // (1-y)
    Node* neg_target = new MulNode(target, minus_one);
    Node* one_minus_y = new AddNode(one, neg_target);

    // (1-y) * log(1-p)
    Node* term2 = new MulNode(one_minus_y, log_one_minus_p);

    // per-element BCE terms
    Node* sum = new AddNode(term1, term2);

    // -sum (still elementwise)
    Node* per_elem_loss = new MulNode(sum, minus_one);

    // Reduce to scalar mean BCE
    Node* total = new SumNode(per_elem_loss);

    Tensor inv_n_tensor({1});
    inv_n_tensor.data[0] = 1.0f / static_cast<float>(pred->value.size());
    Node* inv_n = new LeafNode(inv_n_tensor);

    return new MulNode(total, inv_n);
}

// ---------------- Softmax + Cross Entropy ----------------
SoftmaxCENode::SoftmaxCENode(Node* logits, Node* target)
    : Node(Tensor({1}))
{
    parents.push_back(logits);
    parents.push_back(target);

    int n = logits->value.size();
    softmax.resize(n);

    // ---- Stable softmax ----
    float max_logit = logits->value.data[0];
    for (int i = 1; i < n; ++i)
        max_logit = std::max(max_logit, logits->value.data[i]);

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        softmax[i] = std::exp(logits->value.data[i] - max_logit);
        sum += softmax[i];
    }

    for (int i = 0; i < n; ++i)
        softmax[i] /= sum;

    // ---- Cross entropy loss ----
    float loss_val = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (target->value.data[i] > 0.0f) {
            loss_val -= std::log(softmax[i]);
        }
    }

    value.data[0] = loss_val;
}

void SoftmaxCENode::backward() {
    Node* logits = parents[0];
    Node* target = parents[1];

    int n = logits->value.size();

    for (int i = 0; i < n; ++i) {
        logits->grad.data[i] += softmax[i] - target->value.data[i];
    }
}

// Factory
Node* SoftmaxCELoss::forward(Node* logits, Node* target) {
    return new SoftmaxCENode(logits, target);
}

Node* CrossEntropyWithLogitsLoss::forward(Node* logits,
                                          Node* target,
                                          float label_smoothing)
{
    return new CrossEntropyWithLogitsNode(logits, target, label_smoothing);
}