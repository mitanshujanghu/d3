#include "positional_encoding.h"

#include "../autodiff/node.h"

#include <cassert>
#include <cmath>

PositionalEncoding::PositionalEncoding(int model_dim, int max_length)
    : d_model(model_dim),
      max_len(max_length),
      pe({max_length, model_dim})
{
    assert(d_model > 0);
    assert(max_len > 0);

    for (int pos = 0; pos < max_len; ++pos) {
        for (int i = 0; i < d_model; ++i) {
            const int pair_idx = i / 2;
            const float denom = std::pow(10000.0f, (2.0f * static_cast<float>(pair_idx)) / static_cast<float>(d_model));
            const float angle = static_cast<float>(pos) / denom;
            pe.data[pos * d_model + i] = (i % 2 == 0) ? std::sin(angle) : std::cos(angle);
        }
    }
}

Node* PositionalEncoding::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 3 && "PositionalEncoding expects [batch, seq, d_model].");
    assert(input->value.shape[2] == d_model);

    const int batch = input->value.shape[0];
    const int seq_len = input->value.shape[1];
    assert(seq_len <= max_len);

    Tensor pe_batch({batch, seq_len, d_model});
    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int d = 0; d < d_model; ++d) {
                pe_batch.data[(b * seq_len + s) * d_model + d] = pe.data[s * d_model + d];
            }
        }
    }

    Node* pe_node = new LeafNode(pe_batch);
    return new AddNode(input, pe_node);
}

void PositionalEncoding::parameters(std::vector<Node*>& params)
{
    (void)params;
}

std::string PositionalEncoding::layer_type() const
{
    return "PositionalEncoding";
}

std::map<std::string, int> PositionalEncoding::get_config() const
{
    return {
        {"d_model", d_model},
        {"max_len", max_len}
    };
}
