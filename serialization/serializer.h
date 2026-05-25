#pragma once

#include <string>
#include <vector>

class Layer;
class Sequential;

namespace serializer {

void save_weights(const Sequential& model, const std::string& path);
void load_weights(Sequential& model, const std::string& path);
std::string export_json(const Sequential& model);
std::vector<Layer*> build_layers_from_json(const std::string& json_text);

} // namespace serializer
