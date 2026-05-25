#include "graph_exporter.h"

#include "../autodiff/node.h"

#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

std::string node_kind(const Node* node)
{
    if (dynamic_cast<const LeafNode*>(node) != nullptr) return "Leaf";
    if (dynamic_cast<const AddNode*>(node) != nullptr) return "Add";
    if (dynamic_cast<const MulNode*>(node) != nullptr) return "Mul";
    if (dynamic_cast<const MatMulNode*>(node) != nullptr) return "MatMul";
    if (dynamic_cast<const ReLUNode*>(node) != nullptr) return "ReLU";
    if (dynamic_cast<const FusedDenseReLUNode*>(node) != nullptr) return "FusedDenseReLU";
    if (dynamic_cast<const Conv2DNode*>(node) != nullptr) return "Conv2D";
    if (dynamic_cast<const MaxPool2DNode*>(node) != nullptr) return "MaxPool2D";
    if (dynamic_cast<const EmbeddingNode*>(node) != nullptr) return "Embedding";
    if (dynamic_cast<const FlattenNode*>(node) != nullptr) return "Flatten";
    if (dynamic_cast<const ReshapeNode*>(node) != nullptr) return "Reshape";
    if (dynamic_cast<const CrossEntropyWithLogitsNode*>(node) != nullptr) return "CrossEntropyWithLogits";
    if (dynamic_cast<const LogNode*>(node) != nullptr) return "Log";
    if (dynamic_cast<const ExpNode*>(node) != nullptr) return "Exp";
    if (dynamic_cast<const IndexedMulNode*>(node) != nullptr) return "IndexedMul";
    if (dynamic_cast<const TanhNode*>(node) != nullptr) return "Tanh";
    if (dynamic_cast<const SumNode*>(node) != nullptr) return "Sum";
    return "Node";
}

std::string shape_text(const Node* node)
{
    std::string out = "[";
    for (size_t i = 0; i < node->value.shape.size(); ++i) {
        out += std::to_string(node->value.shape[i]);
        if (i + 1 < node->value.shape.size()) {
            out += ",";
        }
    }
    out += "]";
    return out;
}

} // namespace

bool GraphExporter::export_to_dot(Node* root, const std::string& filename)
{
    if (root == nullptr) {
        return false;
    }

    std::vector<Node*> nodes;
    build_execution_order(root, nodes);

    std::ofstream out(filename, std::ios::trunc);
    if (!out) {
        return false;
    }

    std::unordered_map<Node*, int> ids;
    ids.reserve(nodes.size());

    for (size_t i = 0; i < nodes.size(); ++i) {
        ids[nodes[i]] = static_cast<int>(i);
    }

    out << "digraph G {\n";
    out << "  rankdir=LR;\n";

    for (Node* node : nodes) {
        const int id = ids[node];
        out << "  node" << id << " [label=\""
            << node_kind(node) << "\\n" << shape_text(node)
            << "\", shape=box];\n";
    }

    for (Node* node : nodes) {
        const int child = ids[node];
        for (Node* parent : node->parents) {
            auto it = ids.find(parent);
            if (it == ids.end()) {
                continue;
            }
            out << "  node" << it->second << " -> node" << child << ";\n";
        }
    }

    out << "}\n";
    return true;
}
