#pragma once
#include "../tensor/tensor.h"
#include <vector>
#include <cstddef>

class Node {
public:
    Tensor value;
    Tensor grad;
    std::vector<Node*> parents;

    static void* operator new(std::size_t sz);
    static void operator delete(void* ptr) noexcept;
    static void operator delete(void* ptr, std::size_t sz) noexcept;

    Node(const Tensor& val);
    virtual void backward() = 0;
    virtual ~Node() {}
};

class LeafNode : public Node {
public:
    LeafNode(const Tensor& val);
    void backward() override;
};

class AddNode : public Node {
public:
    AddNode(Node* a, Node* b);
    void backward() override;
};

class MulNode : public Node {
public:
    MulNode(Node* a, Node* b);
    void backward() override;
};

class MatMulNode : public Node {
public:
    MatMulNode(Node* a, Node* b);
    void backward() override;
};

class ReLUNode : public Node {
public:
    ReLUNode(Node* x);
    void backward() override;
};

class FusedDenseReLUNode : public Node {
public:
    FusedDenseReLUNode(Node* input, Node* weights, Node* bias);
    void backward() override;
};

class Conv2DNode : public Node {
private:
    int stride;
    int padding;

public:
    Conv2DNode(Node* input,
               Node* weights,
               Node* bias,
               int stride,
               int padding);
    void backward() override;
};

class MaxPool2DNode : public Node {
private:
    int kernel;
    int stride;
    std::vector<int> argmax_indices;

public:
    MaxPool2DNode(Node* input, int kernel, int stride);
    void backward() override;
};

class EmbeddingNode : public Node {
public:
    EmbeddingNode(Node* indices, Node* weights);
    void backward() override;
};

class FlattenNode : public Node {
private:
    std::vector<int> original_shape;

public:
    explicit FlattenNode(Node* x);
    void backward() override;
};

class ReshapeNode : public Node {
private:
    std::vector<int> original_shape;

public:
    ReshapeNode(Node* x, const std::vector<int>& new_shape);
    void backward() override;
};

class CrossEntropyWithLogitsNode : public Node {
private:
    std::vector<float> softmax;
    int batch_size;
    int class_count;
    float label_smoothing;

public:
    CrossEntropyWithLogitsNode(Node* logits,
                               Node* target,
                               float label_smoothing);
    void backward() override;
};

class LogNode : public Node {
public:
    LogNode(Node* x);
    void backward() override;
};

class ExpNode : public Node {
public:
    ExpNode(Node* x);
    void backward() override;
};

//
// Week 3 — Conv support
//
class IndexedMulNode : public Node {
private:
    int input_index;
    int weight_index;

public:
    IndexedMulNode(Node* input,
                   Node* weight,
                   int input_index,
                   int weight_index);

    void backward() override;
};

//
// Week 3 — RNN support
//
class TanhNode : public Node {
public:
    TanhNode(Node* x);
    void backward() override;
};

void safe_backward(Node* loss);
void build_execution_order(Node* root, std::vector<Node*>& topo);
void safe_backward_with_order(Node* loss, const std::vector<Node*>& topo);

Node* optimize_graph(Node* root);

void collect_graph_nodes(Node* root,
                         std::vector<Node*>& out_nodes);

void cleanup_graph(Node* root,
                   const std::vector<Node*>& keep_alive);
//
// ============================================================
// SUM NODE
// ============================================================
//

class SumNode : public Node {
public:
    SumNode(Node* x);
    void backward() override;
};
