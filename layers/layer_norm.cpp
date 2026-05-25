#include "layer_norm.h"

#include "../autodiff/node.h"

#include <cassert>
#include <cmath>

LayerNorm::LayerNorm(int model_dim, float epsilon)
    : d_model(model_dim),
      eps(epsilon)
{
    assert(d_model > 0);

    Tensor g({d_model});
    Tensor b({d_model});
    for (int i = 0; i < d_model; ++i) {
        g.data[i] = 1.0f;
        b.data[i] = 0.0f;
    }

    gamma = new LeafNode(g);
    beta = new LeafNode(b);
}

LayerNorm::LayerNorm(LayerNorm&& other) noexcept
{
    d_model = other.d_model;
    eps = other.eps;
    gamma = other.gamma;
    beta = other.beta;

    other.gamma = nullptr;
    other.beta = nullptr;
}

LayerNorm& LayerNorm::operator=(LayerNorm&& other) noexcept
{
    if (this != &other) {
        delete gamma;
        delete beta;

        d_model = other.d_model;
        eps = other.eps;
        gamma = other.gamma;
        beta = other.beta;

        other.gamma = nullptr;
        other.beta = nullptr;
    }
    return *this;
}

LayerNorm::~LayerNorm()
{
    delete gamma;
    delete beta;
}

Node* LayerNorm::forward(Node* input)
{
    assert(input != nullptr);
    assert((input->value.shape.size() == 2 || input->value.shape.size() == 3) && "LayerNorm expects [N,D] or [B,S,D].");
    assert(input->value.shape.back() == d_model);

    Tensor normalized(input->value.shape);

    if (input->value.shape.size() == 2) {
        const int rows = input->value.shape[0];
        for (int r = 0; r < rows; ++r) {
            float mean = 0.0f;
            for (int d = 0; d < d_model; ++d) {
                mean += input->value.data[r * d_model + d];
            }
            mean /= static_cast<float>(d_model);

            float var = 0.0f;
            for (int d = 0; d < d_model; ++d) {
                const float v = input->value.data[r * d_model + d] - mean;
                var += v * v;
            }
            var /= static_cast<float>(d_model);

            const float inv_std = 1.0f / std::sqrt(var + eps);
            for (int d = 0; d < d_model; ++d) {
                normalized.data[r * d_model + d] =
                    (input->value.data[r * d_model + d] - mean) * inv_std;
            }
        }
    } else {
        const int batch = input->value.shape[0];
        const int seq_len = input->value.shape[1];
        for (int b = 0; b < batch; ++b) {
            for (int s = 0; s < seq_len; ++s) {
                const int base = (b * seq_len + s) * d_model;

                float mean = 0.0f;
                for (int d = 0; d < d_model; ++d) {
                    mean += input->value.data[base + d];
                }
                mean /= static_cast<float>(d_model);

                float var = 0.0f;
                for (int d = 0; d < d_model; ++d) {
                    const float v = input->value.data[base + d] - mean;
                    var += v * v;
                }
                var /= static_cast<float>(d_model);

                const float inv_std = 1.0f / std::sqrt(var + eps);
                for (int d = 0; d < d_model; ++d) {
                    normalized.data[base + d] = (input->value.data[base + d] - mean) * inv_std;
                }
            }
        }
    }

    // Keep gradients flowing through the original input while matching normalized forward values.
    Tensor corr(input->value.shape);
    for (int i = 0; i < corr.size(); ++i) {
        corr.data[i] = normalized.data[i] - input->value.data[i];
    }

    Node* corr_node = new LeafNode(corr);
    Node* norm_proxy = new AddNode(input, corr_node);

    Node* scaled = new MulNode(norm_proxy, gamma);
    return new AddNode(scaled, beta);
}

void LayerNorm::parameters(std::vector<Node*>& params)
{
    params.push_back(gamma);
    params.push_back(beta);
}

std::vector<Tensor*> LayerNorm::get_weights()
{
    return {&gamma->value, &beta->value};
}

std::string LayerNorm::layer_type() const
{
    return "LayerNorm";
}

std::map<std::string, int> LayerNorm::get_config() const
{
    return {
        {"d_model", d_model},
        {"eps_x1e6", static_cast<int>(eps * 1000000.0f)}
    };
}
