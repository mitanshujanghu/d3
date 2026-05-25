#include "batchnorm.h"

#include "../autodiff/node.h"

#include <cassert>
#include <cmath>
#include <utility>

BatchNorm::BatchNorm(int features, float eps, float momentum)
    : features(features),
      eps(eps),
      momentum(momentum),
      running_mean({1, features}),
      running_var({1, features})
{
    assert(features > 0);
    assert(momentum >= 0.0f && momentum <= 1.0f);

    for (int i = 0; i < features; ++i) {
        running_mean.data[i] = 0.0f;
        running_var.data[i] = 1.0f;
    }

    Tensor gamma_t({1, features});
    Tensor beta_t({1, features});

    for (int i = 0; i < features; ++i) {
        gamma_t.data[i] = 1.0f;
        beta_t.data[i] = 0.0f;
    }

    gamma = new LeafNode(gamma_t);
    beta = new LeafNode(beta_t);
}

BatchNorm::BatchNorm(BatchNorm&& other) noexcept
{
    features = other.features;
    eps = other.eps;
    momentum = other.momentum;
    training = other.training;
    running_mean = std::move(other.running_mean);
    running_var = std::move(other.running_var);
    gamma = other.gamma;
    beta = other.beta;

    other.gamma = nullptr;
    other.beta = nullptr;
}

BatchNorm& BatchNorm::operator=(BatchNorm&& other) noexcept
{
    if (this != &other) {
        delete gamma;
        delete beta;

        features = other.features;
        eps = other.eps;
        momentum = other.momentum;
        training = other.training;
        running_mean = std::move(other.running_mean);
        running_var = std::move(other.running_var);
        gamma = other.gamma;
        beta = other.beta;

        other.gamma = nullptr;
        other.beta = nullptr;
    }

    return *this;
}

BatchNorm::~BatchNorm()
{
    delete gamma;
    delete beta;
}

Node* BatchNorm::forward(Node* input)
{
    assert(input);
    assert(input->value.shape.size() == 2);
    assert(input->value.shape[1] == features);

    const int batch = input->value.shape[0];

    Tensor mean_t({1, features});
    Tensor inv_std_t({1, features});
    Tensor minus_one_t({1, features});

    for (int f = 0; f < features; ++f) {
        float stat_mean = 0.0f;
        float stat_var = 1.0f;

        if (training) {
            float batch_mean = 0.0f;
            for (int b = 0; b < batch; ++b) {
                batch_mean += input->value.data[b * features + f];
            }
            batch_mean /= static_cast<float>(batch);

            float batch_var = 0.0f;
            for (int b = 0; b < batch; ++b) {
                float d = input->value.data[b * features + f] - batch_mean;
                batch_var += d * d;
            }
            batch_var /= static_cast<float>(batch);

            running_mean.data[f] =
                momentum * running_mean.data[f] + (1.0f - momentum) * batch_mean;
            running_var.data[f] =
                momentum * running_var.data[f] + (1.0f - momentum) * batch_var;

            stat_mean = batch_mean;
            stat_var = batch_var;
        } else {
            stat_mean = running_mean.data[f];
            stat_var = running_var.data[f];
        }

        mean_t.data[f] = stat_mean;
        inv_std_t.data[f] = 1.0f / std::sqrt(stat_var + eps);
        minus_one_t.data[f] = -1.0f;
    }

    Node* mean_node = new LeafNode(mean_t);
    Node* inv_std_node = new LeafNode(inv_std_t);
    Node* minus_one = new LeafNode(minus_one_t);

    Node* neg_mean = new MulNode(mean_node, minus_one);
    Node* centered = new AddNode(input, neg_mean);
    Node* normalized = new MulNode(centered, inv_std_node);
    Node* scaled = new MulNode(normalized, gamma);
    return new AddNode(scaled, beta);
}

void BatchNorm::parameters(std::vector<Node*>& params)
{
    params.push_back(gamma);
    params.push_back(beta);
}

std::vector<Tensor*> BatchNorm::get_weights()
{
    return {&gamma->value, &beta->value, &running_mean, &running_var};
}

std::string BatchNorm::layer_type() const
{
    return "BatchNorm";
}

std::map<std::string, int> BatchNorm::get_config() const
{
    return {
        {"features", features},
        {"eps_x1e6", static_cast<int>(eps * 1000000.0f + 0.5f)},
        {"momentum_x1000", static_cast<int>(momentum * 1000.0f + 0.5f)}
    };
}
