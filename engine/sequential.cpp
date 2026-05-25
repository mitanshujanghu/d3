#include "../trainer/loss.h"
#include "../trainer/optimizer.h"
#include "../autodiff/node.h"
#include "../tensor/tensor.h"
#include "sequential.h"
#include "../serialization/serializer.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

// ------------------------------------------------------------
// Move Constructor
// ------------------------------------------------------------
Sequential::Sequential(Sequential&& other) noexcept
{
    layers = std::move(other.layers);
    other.layers.clear();
}

// ------------------------------------------------------------
// Move Assignment
// ------------------------------------------------------------
Sequential& Sequential::operator=(Sequential&& other) noexcept
{
    if (this != &other) {

        for (auto layer : layers)
            delete layer;

        layers = std::move(other.layers);
        other.layers.clear();
    }

    return *this;
}

// ------------------------------------------------------------
// Add layer
// ------------------------------------------------------------
void Sequential::add(Layer* layer) {
    layers.push_back(layer);
}

// ------------------------------------------------------------
// Forward
// ------------------------------------------------------------
Node* Sequential::forward(Node* x) {
    Node* out = x;
    for (auto layer : layers)
        out = layer->forward(out);
    return out;
}

// ------------------------------------------------------------
// Collect parameters
// ------------------------------------------------------------
void Sequential::parameters(std::vector<Node*>& params) {
    for (auto layer : layers)
        layer->parameters(params);
}

void Sequential::set_training(bool enabled) {
    for (auto layer : layers) {
        layer->set_training(enabled);
    }
}

void Sequential::clear()
{
    for (Layer* layer : layers) {
        delete layer;
    }
    layers.clear();
}

void Sequential::save(const std::string& path)
{
    serializer::save_weights(*this, path);

    const std::string json_path = path + ".json";
    std::ofstream json_out(json_path, std::ios::trunc);
    json_out << serializer::export_json(*this);
}

void Sequential::load(const std::string& path)
{
    const std::string json_path = path + ".json";
    std::ifstream json_in(json_path);
    if (!json_in) {
        throw std::runtime_error("Sequential::load failed to open JSON config: " + json_path);
    }

    std::stringstream buffer;
    buffer << json_in.rdbuf();

    std::vector<Layer*> rebuilt = serializer::build_layers_from_json(buffer.str());

    clear();
    for (Layer* layer : rebuilt) {
        add(layer);
    }

    serializer::load_weights(*this, path);
}

// ------------------------------------------------------------
// Destructor
// ------------------------------------------------------------
Sequential::~Sequential() {
    clear();
}

// ------------------------------------------------------------
// Legacy FIT (kept for compatibility)
// ------------------------------------------------------------
void Sequential::fit(const std::vector<float>& X,
                     const std::vector<float>& Y,
                     int epochs,
                     float lr)
{
    bool binary = true;
    for (float y : Y) {
        if (!(y == 0.0f || y == 1.0f)) {
            binary = false;
            break;
        }
    }

    Adam optimizer(lr);

    float initial_loss = 0.0f;
    float final_loss = 0.0f;

    for (int epoch = 0; epoch < epochs; ++epoch) {

        float epoch_loss = 0.0f;

        for (int i = 0; i < X.size(); ++i) {

            Tensor input_tensor({1,1});
            input_tensor.data[0] = X[i];

            Tensor target_tensor({1,1});
            target_tensor.data[0] = Y[i];

            LeafNode input_node(input_tensor);
            LeafNode target_node(target_tensor);

            Node* output = forward(&input_node);

            Node* loss = nullptr;

            if (binary) {
                BCELoss bce;
                loss = bce.forward(output, &target_node);
            } else {
                MSELoss mse;
                loss = mse.forward(output, &target_node);
            }

            // safe_backward now initializes gradients internally
            safe_backward(loss);

            std::vector<Node*> param_nodes;
            parameters(param_nodes);

            std::vector<Tensor*> params;
            std::vector<Tensor> grads;

            for (Node* p : param_nodes) {
                params.push_back(&p->value);
                grads.push_back(p->grad);
            }

            optimizer.step(params, grads);

            cleanup_graph(loss, param_nodes);

            epoch_loss += loss->value.data[0];
        }

        if (epoch == 0)
            initial_loss = epoch_loss;

        if (epoch == epochs - 1)
            final_loss = epoch_loss;
    }

    std::cout << "Initial loss: " << initial_loss << "\n";
    std::cout << "Final loss: " << final_loss << "\n";
}
