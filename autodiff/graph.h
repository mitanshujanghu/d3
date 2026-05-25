#pragma once
#include "node.h"
#include <vector>

inline void clear_grads(Node* node, std::vector<Node*>& visited) {
    for (Node* v : visited) {
        if (v == node) {
            return;
        }
    }

    visited.push_back(node);

    for (int i = 0; i < node->grad.size(); ++i) {
        node->grad.data[i] = 0.0f;
    }

    for (Node* p : node->parents) {
        clear_grads(p, visited);
    }
}

inline void backward_all(Node* output) {
    std::vector<Node*> visited;
    clear_grads(output, visited);

    output->grad.data[0] = 1.0f;

    std::vector<Node*> stack = {output};

    while (!stack.empty()) {
        Node* n = stack.back();
        stack.pop_back();
        n->backward();

        for (Node* p : n->parents)
            stack.push_back(p);
    }
}
