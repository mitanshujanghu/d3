#pragma once
#include "node.h"

// ---------------- MSE ----------------
class MSELoss {
public:
    Node* forward(Node* pred, Node* target);
};

class MSELossNode : public Node {
public:
    MSELossNode(Node* pred, Node* target);
    void backward() override;
};

// ---------------- BCE ----------------
class BCELoss {
public:
    Node* forward(Node* pred, Node* target);
};

// ---------------- Softmax + CE ----------------
class SoftmaxCELoss {
public:
    Node* forward(Node* logits, Node* target);
};

class CrossEntropyWithLogitsLoss {
public:
    Node* forward(Node* logits,
                  Node* target,
                  float label_smoothing = 0.0f);
};

class SoftmaxCENode : public Node {
public:
    SoftmaxCENode(Node* logits, Node* target);
    void backward() override;

private:
    std::vector<float> softmax;
};

