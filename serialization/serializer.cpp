#include "serializer.h"

#include "../engine/sequential.h"
#include "../layers/batchnorm.h"
#include "../layers/conv2d.h"
#include "../layers/dense.h"
#include "../layers/dense_relu.h"
#include "../layers/dropout.h"
#include "../layers/embedding.h"
#include "../layers/flatten.h"
#include "../layers/gru.h"
#include "../layers/layer_norm.h"
#include "../layers/lstm.h"
#include "../layers/maxpool2d.h"
#include "../layers/multihead_attention.h"
#include "../layers/positional_encoding.h"
#include "../layers/relu.h"
#include "../layers/rnn.h"
#include "../layers/transformer_block.h"

#include <cstdint>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace {

void write_u32(std::ofstream& out, std::uint32_t value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

std::uint32_t read_u32(std::ifstream& in)
{
    std::uint32_t value = 0;
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

void write_string(std::ofstream& out, const std::string& value)
{
    write_u32(out, static_cast<std::uint32_t>(value.size()));
    if (!value.empty()) {
        out.write(value.data(), static_cast<std::streamsize>(value.size()));
    }
}

std::string read_string(std::ifstream& in)
{
    const std::uint32_t len = read_u32(in);
    std::string value;
    value.resize(len);
    if (len > 0) {
        in.read(&value[0], static_cast<std::streamsize>(len));
    }
    return value;
}

void write_tensor(std::ofstream& out, const Tensor& tensor)
{
    write_u32(out, static_cast<std::uint32_t>(tensor.shape.size()));
    for (int dim : tensor.shape) {
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }

    const std::uint32_t size = static_cast<std::uint32_t>(tensor.size());
    write_u32(out, size);
    if (size > 0) {
        out.write(reinterpret_cast<const char*>(tensor.data),
                  static_cast<std::streamsize>(size * sizeof(float)));
    }
}

void read_tensor(std::ifstream& in, Tensor& tensor)
{
    const std::uint32_t rank = read_u32(in);
    std::vector<int> shape(rank);
    for (std::uint32_t i = 0; i < rank; ++i) {
        in.read(reinterpret_cast<char*>(&shape[i]), sizeof(shape[i]));
    }

    const std::uint32_t size = read_u32(in);
    if (shape != tensor.shape) {
        throw std::runtime_error("Weight shape mismatch during load.");
    }
    if (size != static_cast<std::uint32_t>(tensor.size())) {
        throw std::runtime_error("Weight data size mismatch during load.");
    }

    if (size > 0) {
        in.read(reinterpret_cast<char*>(tensor.data),
                static_cast<std::streamsize>(size * sizeof(float)));
    }
}

int extract_required_int(const std::string& object_text, const std::string& key)
{
    std::regex key_re("\\\"" + key + "\\\"\\s*:\\s*(-?[0-9]+)");
    std::smatch match;
    if (!std::regex_search(object_text, match, key_re)) {
        throw std::runtime_error("Missing required config key: " + key);
    }
    return std::stoi(match[1].str());
}

int extract_optional_int(const std::string& object_text,
                         const std::string& key,
                         int fallback)
{
    std::regex key_re("\\\"" + key + "\\\"\\s*:\\s*(-?[0-9]+)");
    std::smatch match;
    if (!std::regex_search(object_text, match, key_re)) {
        return fallback;
    }
    return std::stoi(match[1].str());
}

Layer* make_layer_from_config(const std::string& type, const std::string& object_text)
{
    if (type == "Dense") {
        const int in = extract_required_int(object_text, "in");
        const int out = extract_required_int(object_text, "out");
        return new Dense(in, out);
    }

    if (type == "DenseReLU") {
        const int in = extract_required_int(object_text, "in");
        const int out = extract_required_int(object_text, "out");
        return new DenseReLU(in, out);
    }

    if (type == "ReLU") {
        return new ReLU();
    }

    if (type == "Flatten") {
        return new Flatten();
    }

    if (type == "Conv2D") {
        const int kernel = extract_required_int(object_text, "kernel");
        const int in_channels = extract_optional_int(object_text, "in_channels", 1);
        const int out_channels = extract_optional_int(object_text, "out_channels", 1);
        const int stride = extract_optional_int(object_text, "stride", 1);
        const int padding = extract_optional_int(object_text, "padding", 0);
        return new Conv2D(kernel, in_channels, out_channels, stride, padding);
    }

    if (type == "MaxPool2D") {
        const int kernel = extract_required_int(object_text, "kernel");
        const int stride = extract_optional_int(object_text, "stride", kernel);
        return new MaxPool2D(kernel, stride);
    }

    if (type == "SimpleRNN") {
        const int input_size = extract_required_int(object_text, "input_size");
        const int hidden_size = extract_required_int(object_text, "hidden_size");
        return new SimpleRNN(input_size, hidden_size);
    }

    if (type == "LSTM") {
        const int input_size = extract_required_int(object_text, "input_size");
        const int hidden_size = extract_required_int(object_text, "hidden_size");
        return new LSTM(input_size, hidden_size);
    }

    if (type == "GRU") {
        const int input_size = extract_required_int(object_text, "input_size");
        const int hidden_size = extract_required_int(object_text, "hidden_size");
        return new GRU(input_size, hidden_size);
    }

    if (type == "Embedding") {
        const int vocab_size = extract_required_int(object_text, "vocab_size");
        const int embed_dim = extract_required_int(object_text, "embed_dim");
        return new Embedding(vocab_size, embed_dim);
    }

    if (type == "Dropout") {
        const int p_x1000 = extract_optional_int(object_text, "p_x1000", 500);
        const float p = static_cast<float>(p_x1000) / 1000.0f;
        return new Dropout(p);
    }

    if (type == "BatchNorm") {
        const int features = extract_required_int(object_text, "features");
        const int eps_x1e6 = extract_optional_int(object_text, "eps_x1e6", 10);
        const int momentum_x1000 = extract_optional_int(object_text, "momentum_x1000", 900);
        const float eps = static_cast<float>(eps_x1e6) / 1000000.0f;
        const float momentum = static_cast<float>(momentum_x1000) / 1000.0f;
        return new BatchNorm(features, eps, momentum);
    }

    if (type == "MultiHeadAttention") {
        const int d_model = extract_required_int(object_text, "d_model");
        const int num_heads = extract_required_int(object_text, "num_heads");
        return new MultiHeadAttention(d_model, num_heads);
    }

    if (type == "PositionalEncoding") {
        const int d_model = extract_required_int(object_text, "d_model");
        const int max_len = extract_optional_int(object_text, "max_len", 512);
        return new PositionalEncoding(d_model, max_len);
    }

    if (type == "LayerNorm") {
        const int d_model = extract_required_int(object_text, "d_model");
        const int eps_x1e6 = extract_optional_int(object_text, "eps_x1e6", 10);
        const float eps = static_cast<float>(eps_x1e6) / 1000000.0f;
        return new LayerNorm(d_model, eps);
    }

    if (type == "TransformerBlock") {
        const int d_model = extract_required_int(object_text, "d_model");
        const int num_heads = extract_required_int(object_text, "num_heads");
        const int ff_dim = extract_optional_int(object_text, "ff_dim", d_model * 4);
        const int max_len = extract_optional_int(object_text, "max_len", 512);
        return new TransformerBlock(d_model, num_heads, ff_dim, max_len);
    }

    throw std::runtime_error("Unsupported layer type in JSON: " + type);
}

} // namespace

namespace serializer {

void save_weights(const Sequential& model, const std::string& path)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open weight file for writing: " + path);
    }

    static const char kMagic[] = "GODW8NN1";
    out.write(kMagic, sizeof(kMagic));

    const auto& layers = model.get_layers();
    write_u32(out, static_cast<std::uint32_t>(layers.size()));

    for (const Layer* layer : layers) {
        write_string(out, layer->layer_type());

        std::vector<Tensor*> weights = const_cast<Layer*>(layer)->get_weights();
        write_u32(out, static_cast<std::uint32_t>(weights.size()));
        for (const Tensor* tensor : weights) {
            write_tensor(out, *tensor);
        }
    }
}

void load_weights(Sequential& model, const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open weight file for reading: " + path);
    }

    char magic[9] = {};
    in.read(magic, 9);
    if (std::string(magic) != std::string("GODW8NN1")) {
        throw std::runtime_error("Invalid model weight file magic header.");
    }

    std::vector<Layer*>& layers = model.get_layers();
    const std::uint32_t layer_count = read_u32(in);
    if (layer_count != static_cast<std::uint32_t>(layers.size())) {
        throw std::runtime_error("Layer count mismatch during weight load.");
    }

    for (std::uint32_t i = 0; i < layer_count; ++i) {
        const std::string file_type = read_string(in);
        Layer* layer = layers[i];
        if (layer->layer_type() != file_type) {
            throw std::runtime_error("Layer type mismatch during weight load.");
        }

        const std::uint32_t tensor_count = read_u32(in);
        std::vector<Tensor*> layer_weights = layer->get_weights();
        if (tensor_count != static_cast<std::uint32_t>(layer_weights.size())) {
            throw std::runtime_error("Tensor count mismatch during weight load.");
        }

        for (std::uint32_t t = 0; t < tensor_count; ++t) {
            read_tensor(in, *layer_weights[t]);
        }
    }
}

std::string export_json(const Sequential& model)
{
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"layers\": [\n";

    const auto& layers = model.get_layers();
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const Layer* layer = layers[i];
        const auto cfg = layer->get_config();

        oss << "    {\"type\": \"" << layer->layer_type() << "\"";
        for (const auto& kv : cfg) {
            oss << ", \"" << kv.first << "\": " << kv.second;
        }
        oss << "}";

        if (i + 1 < layers.size()) {
            oss << ",";
        }
        oss << "\n";
    }

    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

std::vector<Layer*> build_layers_from_json(const std::string& json_text)
{
    std::vector<Layer*> layers;

    const std::size_t list_start = json_text.find('[');
    const std::size_t list_end = json_text.rfind(']');
    if (list_start == std::string::npos || list_end == std::string::npos || list_end <= list_start) {
        throw std::runtime_error("Invalid JSON architecture format.");
    }

    const std::string body = json_text.substr(list_start + 1, list_end - list_start - 1);
    std::size_t pos = 0;

    while (pos < body.size()) {
        const std::size_t obj_start = body.find('{', pos);
        if (obj_start == std::string::npos) {
            break;
        }

        int depth = 0;
        std::size_t obj_end = obj_start;
        for (; obj_end < body.size(); ++obj_end) {
            if (body[obj_end] == '{') {
                ++depth;
            } else if (body[obj_end] == '}') {
                --depth;
                if (depth == 0) {
                    break;
                }
            }
        }

        if (obj_end >= body.size()) {
            throw std::runtime_error("Invalid JSON object in architecture list.");
        }

        const std::string object_text = body.substr(obj_start, obj_end - obj_start + 1);
        std::regex type_re("\\\"type\\\"\\s*:\\s*\\\"([^\\\"]+)\\\"");
        std::smatch match;
        if (!std::regex_search(object_text, match, type_re)) {
            throw std::runtime_error("Layer object missing type field.");
        }

        layers.push_back(make_layer_from_config(match[1].str(), object_text));
        pos = obj_end + 1;
    }

    return layers;
}

} // namespace serializer
