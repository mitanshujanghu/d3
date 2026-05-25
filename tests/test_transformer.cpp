#include <cmath>
#include <iostream>
#include <vector>

#include "autodiff/node.h"
#include "engine/sequential.h"
#include "layers/layer_norm.h"
#include "layers/transformer_block.h"
#include "trainer/loss.h"
#include "trainer/trainer.h"

namespace {

bool approx(float a, float b, float eps = 1e-4f)
{
    return std::fabs(a - b) <= eps;
}

bool all_finite(const Tensor& t)
{
    for (int i = 0; i < t.size(); ++i) {
        if (!std::isfinite(t.data[i])) {
            return false;
        }
    }
    return true;
}

Tensor make_random_like(int batch, int seq_len, int dim)
{
    Tensor t({batch, seq_len, dim});
    for (int i = 0; i < t.size(); ++i) {
        t.data[i] = static_cast<float>(((i * 17 + 3) % 29) - 14) * 0.05f;
    }
    return t;
}

void set_deterministic_params(Sequential& model)
{
    std::vector<Node*> params;
    model.parameters(params);

    for (int p = 0; p < static_cast<int>(params.size()); ++p) {
        Node* param = params[p];
        for (int i = 0; i < param->value.size(); ++i) {
            param->value.data[i] = static_cast<float>(((p + 1) * (i + 3)) % 23 - 11) * 0.01f;
        }
    }
}

bool test_transformer_shape()
{
    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Tensor x_val = make_random_like(2, 5, 16);
    Node* x = new LeafNode(x_val);
    Node* out = model.forward(x);

    const bool ok = out->value.shape.size() == 3
        && out->value.shape[0] == 2
        && out->value.shape[1] == 5
        && out->value.shape[2] == 16;

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(out, params);
    return ok;
}

bool test_transformer_forward_no_nan()
{
    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Tensor x_val = make_random_like(2, 5, 16);
    Node* x = new LeafNode(x_val);
    Node* out = model.forward(x);

    const bool ok = all_finite(out->value);

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(out, params);
    return ok;
}

bool test_transformer_gradient_flow()
{
    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Tensor x_val = make_random_like(2, 5, 16);
    Tensor y_val({2, 5, 16});
    for (int i = 0; i < y_val.size(); ++i) {
        y_val.data[i] = 0.0f;
    }

    Node* x = new LeafNode(x_val);
    Node* y = new LeafNode(y_val);
    Node* out = model.forward(x);

    MSELoss mse;
    Node* loss = mse.forward(out, y);
    safe_backward(loss);

    std::vector<Node*> params;
    model.parameters(params);

    bool has_nonzero_grad = false;
    for (Node* p : params) {
        for (int i = 0; i < p->grad.size(); ++i) {
            const float g = p->grad.data[i];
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
    return has_nonzero_grad;
}

bool test_transformer_overfit_tiny_identity()
{
    Tensor x_val = make_random_like(8, 4, 16);
    Tensor y_val = x_val.clone();

    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Trainer trainer;
    trainer.set_static_graph_mode(true);

    Node* x0 = new LeafNode(x_val);
    Node* y0 = new LeafNode(y_val);
    Node* o0 = model.forward(x0);
    MSELoss mse;
    Node* l0 = mse.forward(o0, y0);
    const float before = l0->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(l0, params);

    trainer.train(model, x_val, y_val, 30, 0.005f, 4);

    Node* x1 = new LeafNode(x_val);
    Node* y1 = new LeafNode(y_val);
    Node* o1 = model.forward(x1);
    Node* l1 = mse.forward(o1, y1);
    const float after = l1->value.data[0];

    params.clear();
    model.parameters(params);
    cleanup_graph(l1, params);

    std::cout << "[Transformer] tiny overfit loss: " << before << " -> " << after << "\n";
    return std::isfinite(before) && std::isfinite(after) && after < before;
}

bool test_multihead_effect()
{
    Sequential one_head;
    one_head.add(new TransformerBlock(16, 1));

    Sequential four_heads;
    four_heads.add(new TransformerBlock(16, 4));

    set_deterministic_params(one_head);
    set_deterministic_params(four_heads);

    Tensor x_val = make_random_like(2, 5, 16);

    Node* x1 = new LeafNode(x_val);
    Node* o1 = one_head.forward(x1);

    Node* x4 = new LeafNode(x_val);
    Node* o4 = four_heads.forward(x4);

    if (o1->value.shape != o4->value.shape) {
        std::vector<Node*> p1;
        std::vector<Node*> p4;
        one_head.parameters(p1);
        four_heads.parameters(p4);
        cleanup_graph(o1, p1);
        cleanup_graph(o4, p4);
        return false;
    }

    float mean_abs_diff = 0.0f;
    for (int i = 0; i < o1->value.size(); ++i) {
        mean_abs_diff += std::fabs(o1->value.data[i] - o4->value.data[i]);
    }
    mean_abs_diff /= static_cast<float>(o1->value.size());

    std::vector<Node*> p1;
    std::vector<Node*> p4;
    one_head.parameters(p1);
    four_heads.parameters(p4);
    cleanup_graph(o1, p1);
    cleanup_graph(o4, p4);

    return std::isfinite(mean_abs_diff) && mean_abs_diff > 1e-6f;
}

bool test_positional_encoding_effect()
{
    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Tensor x_val({1, 6, 16});
    for (int s = 0; s < 6; ++s) {
        for (int d = 0; d < 16; ++d) {
            x_val.data[s * 16 + d] = 0.25f;
        }
    }

    Node* x = new LeafNode(x_val);
    Node* out = model.forward(x);

    bool found_difference = false;
    for (int s = 1; s < 6 && !found_difference; ++s) {
        float mean_abs_diff = 0.0f;
        for (int d = 0; d < 16; ++d) {
            const float a = out->value.data[d];
            const float b = out->value.data[s * 16 + d];
            mean_abs_diff += std::fabs(a - b);
        }
        mean_abs_diff /= 16.0f;
        if (mean_abs_diff > 1e-6f) {
            found_difference = true;
        }
    }

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(out, params);

    return found_difference;
}

bool test_layernorm_statistics()
{
    LayerNorm ln(16);
    Tensor x_val = make_random_like(2, 4, 16);

    Node* x = new LeafNode(x_val);
    Node* out = ln.forward(x);

    if (!all_finite(out->value)) {
        std::vector<Node*> params;
        ln.parameters(params);
        cleanup_graph(out, params);
        return false;
    }

    const int batch = out->value.shape[0];
    const int seq_len = out->value.shape[1];
    const int d_model = out->value.shape[2];

    bool ok = true;
    for (int b = 0; b < batch && ok; ++b) {
        for (int s = 0; s < seq_len && ok; ++s) {
            const int base = (b * seq_len + s) * d_model;

            float mean = 0.0f;
            for (int d = 0; d < d_model; ++d) {
                mean += out->value.data[base + d];
            }
            mean /= static_cast<float>(d_model);

            float var = 0.0f;
            for (int d = 0; d < d_model; ++d) {
                const float v = out->value.data[base + d] - mean;
                var += v * v;
            }
            var /= static_cast<float>(d_model);

            if (!approx(mean, 0.0f, 2e-3f) || !approx(var, 1.0f, 2e-2f)) {
                ok = false;
            }
        }
    }

    std::vector<Node*> params;
    ln.parameters(params);
    cleanup_graph(out, params);

    return ok;
}

bool test_residual_connection_effect()
{
    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Tensor x1_val = make_random_like(2, 5, 16);
    Tensor x2_val = x1_val.clone();
    for (int i = 0; i < x2_val.size(); ++i) {
        if (i % 7 == 0) {
            x2_val.data[i] += 0.01f;
        }
    }

    Node* x1 = new LeafNode(x1_val);
    Node* o1 = model.forward(x1);

    Node* x2 = new LeafNode(x2_val);
    Node* o2 = model.forward(x2);

    float input_delta = 0.0f;
    float output_delta = 0.0f;
    float out_vs_in = 0.0f;
    for (int i = 0; i < x1_val.size(); ++i) {
        input_delta += std::fabs(x2_val.data[i] - x1_val.data[i]);
        output_delta += std::fabs(o2->value.data[i] - o1->value.data[i]);
        out_vs_in += std::fabs(o1->value.data[i] - x1_val.data[i]);
    }
    input_delta /= static_cast<float>(x1_val.size());
    output_delta /= static_cast<float>(x1_val.size());
    out_vs_in /= static_cast<float>(x1_val.size());

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(o1, params);
    cleanup_graph(o2, params);

    return std::isfinite(input_delta)
        && std::isfinite(output_delta)
        && std::isfinite(out_vs_in)
        && input_delta > 0.0f
        && output_delta > 1e-6f
        && out_vs_in > 1e-6f;
}

bool test_batch_independence()
{
    Sequential model;
    model.add(new TransformerBlock(16, 4));

    Tensor x_val({3, 5, 16});
    Tensor sample = make_random_like(1, 5, 16);
    const int sample_size = 5 * 16;

    for (int b = 0; b < 3; ++b) {
        for (int i = 0; i < sample_size; ++i) {
            x_val.data[b * sample_size + i] = sample.data[i];
        }
    }

    Node* x = new LeafNode(x_val);
    Node* out = model.forward(x);

    bool ok = true;
    for (int b = 1; b < 3 && ok; ++b) {
        for (int i = 0; i < sample_size; ++i) {
            const float ref = out->value.data[i];
            const float cur = out->value.data[b * sample_size + i];
            if (!approx(ref, cur, 1e-5f)) {
                ok = false;
                break;
            }
        }
    }

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(out, params);

    return ok;
}

} // namespace

int main()
{
    int passed = 0;
    int total = 0;

    auto run = [&](const char* name, bool (*fn)()) {
        ++total;
        const bool ok = fn();
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
        if (ok) {
            ++passed;
        }
    };

    run("test_transformer_shape", test_transformer_shape);
    run("test_transformer_forward_no_nan", test_transformer_forward_no_nan);
    run("test_transformer_gradient_flow", test_transformer_gradient_flow);
    run("test_transformer_overfit_tiny_identity", test_transformer_overfit_tiny_identity);
    run("test_multihead_effect", test_multihead_effect);
    run("test_positional_encoding_effect", test_positional_encoding_effect);
    run("test_layernorm_statistics", test_layernorm_statistics);
    run("test_residual_connection_effect", test_residual_connection_effect);
    run("test_batch_independence", test_batch_independence);

    std::cout << "[Transformer] Passed " << passed << " / " << total << " tests.\n";
    return (passed == total) ? 0 : 1;
}
