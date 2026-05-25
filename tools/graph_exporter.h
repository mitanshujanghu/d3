#pragma once

#include <string>

class Node;

class GraphExporter {
public:
    static bool export_to_dot(Node* root, const std::string& filename);
};
