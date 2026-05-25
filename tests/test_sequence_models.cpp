#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "autodiff/node.h"
#include "engine/sequential.h"
#include "layers/dense.h"
#include "layers/gru.h"
#include "layers/lstm.h"
#include "trainer/loss.h"
#include "trainer/trainer.h"

namespace {

bool all_finite(const Tensor& tensor)
{
    for (int i = 0; i < tensor.size(); ++i) {
        if (!std::isfinite(tensor.data[i])) {
            return false;
        }
    }
    return true;
}

Tensor make_sequence_input(int batch, int seq_len, int features)
{
    Tensor tensor({batch, seq_len, features});
    for (int i = 0; i < tensor.size(); ++i) {
        tensor.data[i] = static_cast<float>(((i * 13 + 5) % 31) - 15) * 0.05f;
    }
    return tensor;
}

template <typename LayerT>
bool test_sequence_shape_and_finiteness(const std::string& name)
{
    Sequential model;
    model.add(new LayerT(3, 5));

    Tensor x_value = make_sequence_input(2, 4, 3);
    Node* x = new LeafNode(x_value);
    Node* out = model.forward(x);

    const bool ok = out->value.shape.size() == 2
        && out->value.shape[0] == 2
        && out->value.shape[1] == 5
        && all_finite(out->value);

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(out, params);

    std::cout << "[" << name << "] output shape: "
              << (ok ? "ok" : "bad") << "\n";
    return ok;
}

template <typename LayerT>
bool test_sequence_gradient_flow(const std::string& name)
{
    Sequential model;
    model.add(new LayerT(3, 4));

    Tensor x_value = make_sequence_input(2, 5, 3);
    Tensor y_value({2, 4});
    for (int i = 0; i < y_value.size(); ++i) {
        y_value.data[i] = 0.0f;
    }

    Node* x = new LeafNode(x_value);
    Node* y = new LeafNode(y_value);
    Node* out = model.forward(x);

    MSELoss mse;
    Node* loss = mse.forward(out, y);
    safe_backward(loss);

    std::vector<Node*> params;
    model.parameters(params);

    bool has_nonzero_grad = false;
    for (Node* param : params) {
        for (int i = 0; i < param->grad.size(); ++i) {
            const float g = param->grad.data[i];
            if (!std::isfinite(g)) {
                cleanup_graph(loss, params);
                return false;
            }
            if (std::fabs(g) > 1e-8f) {
                has_nonzero_grad = true;
            }
        }
    }

    cleanup_graph(loss, params);
    std::cout << "[" << name << "] gradient flow: "
              << (has_nonzero_grad ? "ok" : "missing") << "\n";
    return has_nonzero_grad;
}

template <typename LayerT>
bool test_sequence_overfit(const std::string& name)
{
    Tensor x_value = make_sequence_input(8, 3, 2);
    Tensor y_value({8, 4});

    for (int b = 0; b < 8; ++b) {
        float sum = 0.0f;
        for (int t = 0; t < 3; ++t) {
            for (int f = 0; f < 2; ++f) {
                sum += x_value.data[b * 3 * 2 + t * 2 + f];
            }
        }
        for (int j = 0; j < 4; ++j) {
            y_value.data[b * 4 + j] = 0.25f * sum + 0.05f * static_cast<float>(j);
        }
    }

    Sequential model;
    model.add(new LayerT(2, 6));
    model.add(new Dense(6, 4));

    Trainer trainer;
    trainer.set_static_graph_mode(true);

    Node* x0 = new LeafNode(x_value);
    Node* y0 = new LeafNode(y_value);
    Node* o0 = model.forward(x0);
    MSELoss mse;
    Node* l0 = mse.forward(o0, y0);
    const float before = l0->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(l0, params);

    trainer.train(model, x_value, y_value, 35, 0.01f, 4);

    Node* x1 = new LeafNode(x_value);
    Node* y1 = new LeafNode(y_value);
    Node* o1 = model.forward(x1);
    Node* l1 = mse.forward(o1, y1);
    const float after = l1->value.data[0];

    params.clear();
    model.parameters(params);
    cleanup_graph(l1, params);

    std::cout << "[" << name << "] tiny overfit loss: " << before << " -> " << after << "\n";
    return std::isfinite(before) && std::isfinite(after) && after < before;
}

template <typename LayerT>
bool test_sequence_serialization(const std::string& name, const std::string& file_stem)
{
    std::filesystem::create_directories("/tmp/cpp_project_sequence_tests");
    const std::string base_path = "/tmp/cpp_project_sequence_tests/" + file_stem;

    Sequential saved;
    saved.add(new LayerT(3, 4));

    std::vector<Node*> params;
    saved.parameters(params);
    for (int p = 0; p < static_cast<int>(params.size()); ++p) {
        for (int i = 0; i < params[p]->value.size(); ++i) {
            params[p]->value.data[i] = static_cast<float>(((p + 2) * (i + 1)) % 19 - 9) * 0.02f;
        }
    }

    saved.save(base_path);

    Sequential loaded;
    loaded.load(base_path);

    Tensor x_value = make_sequence_input(2, 4, 3);
    Node* x_saved = new LeafNode(x_value);
    Node* out_saved = saved.forward(x_saved);

    Node* x_loaded = new LeafNode(x_value);
    Node* out_loaded = loaded.forward(x_loaded);

    bool ok = out_saved->value.shape == out_loaded->value.shape;
    if (ok) {
        for (int i = 0; i < out_saved->value.size(); ++i) {
            if (std::fabs(out_saved->value.data[i] - out_loaded->value.data[i]) > 1e-5f) {
                ok = false;
                break;
            }
        }
    }

    params.clear();
    saved.parameters(params);
    cleanup_graph(out_saved, params);

    params.clear();
    loaded.parameters(params);
    cleanup_graph(out_loaded, params);

    std::filesystem::remove(base_path);
    std::filesystem::remove(base_path + ".json");

    std::cout << "[" << name << "] serialization: " << (ok ? "ok" : "bad") << "\n";
    return ok;
}

} // namespace

int main()
{
    int passed = 0;
    int total = 0;

    auto run = [&](const char* label, bool (*fn)()) {
        ++total;
        const bool ok = fn();
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << label << "\n";
        if (ok) {
            ++passed;
        }
    };

    run("test_lstm_shape_and_finiteness", []() { return test_sequence_shape_and_finiteness<LSTM>("LSTM"); });
    run("test_lstm_gradient_flow", []() { return test_sequence_gradient_flow<LSTM>("LSTM"); });
    run("test_lstm_overfit", []() { return test_sequence_overfit<LSTM>("LSTM"); });
    run("test_lstm_serialization", []() { return test_sequence_serialization<LSTM>("LSTM", "lstm_roundtrip.nn"); });

    run("test_gru_shape_and_finiteness", []() { return test_sequence_shape_and_finiteness<GRU>("GRU"); });
    run("test_gru_gradient_flow", []() { return test_sequence_gradient_flow<GRU>("GRU"); });
    run("test_gru_overfit", []() { return test_sequence_overfit<GRU>("GRU"); });
    run("test_gru_serialization", []() { return test_sequence_serialization<GRU>("GRU", "gru_roundtrip.nn"); });

    std::cout << "[Sequence] Passed " << passed << " / " << total << " tests.\n";
    return (passed == total) ? 0 : 1;
}
