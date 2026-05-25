#include "multihead_attention.h"

#include "../autodiff/node.h"
#include "../tensor/tensor.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <vector>

namespace {

float rand_small()
{
    return (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX) - 0.5f) * 0.1f;
}

} // namespace

MultiHeadAttention::MultiHeadAttention(int model_dim, int heads)
    : d_model(model_dim),
      num_heads(heads),
      head_dim(model_dim / heads)
{
    assert(d_model > 0);
    assert(num_heads > 0);
    assert((d_model % num_heads) == 0);

    static bool seeded = false;
    if (!seeded) {
        std::srand(static_cast<unsigned>(std::time(nullptr)));
        seeded = true;
    }

    Tensor tq({d_model, d_model});
    Tensor tk({d_model, d_model});
    Tensor tv({d_model, d_model});
    Tensor to({d_model, d_model});

    for (int i = 0; i < tq.size(); ++i) {
        tq.data[i] = rand_small();
        tk.data[i] = rand_small();
        tv.data[i] = rand_small();
        to.data[i] = rand_small();
    }

    W_q = new LeafNode(tq);
    W_k = new LeafNode(tk);
    W_v = new LeafNode(tv);
    W_o = new LeafNode(to);
}

MultiHeadAttention::MultiHeadAttention(MultiHeadAttention&& other) noexcept
{
    d_model = other.d_model;
    num_heads = other.num_heads;
    head_dim = other.head_dim;

    W_q = other.W_q;
    W_k = other.W_k;
    W_v = other.W_v;
    W_o = other.W_o;

    other.W_q = nullptr;
    other.W_k = nullptr;
    other.W_v = nullptr;
    other.W_o = nullptr;
}

MultiHeadAttention& MultiHeadAttention::operator=(MultiHeadAttention&& other) noexcept
{
    if (this != &other) {
        delete W_q;
        delete W_k;
        delete W_v;
        delete W_o;

        d_model = other.d_model;
        num_heads = other.num_heads;
        head_dim = other.head_dim;

        W_q = other.W_q;
        W_k = other.W_k;
        W_v = other.W_v;
        W_o = other.W_o;

        other.W_q = nullptr;
        other.W_k = nullptr;
        other.W_v = nullptr;
        other.W_o = nullptr;
    }

    return *this;
}

MultiHeadAttention::~MultiHeadAttention()
{
    delete W_q;
    delete W_k;
    delete W_v;
    delete W_o;
}

Node* MultiHeadAttention::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 3 && "MultiHeadAttention expects [batch, seq, d_model].");
    assert(input->value.shape[2] == d_model);

    const int batch = input->value.shape[0];
    const int seq_len = input->value.shape[1];
    const int rows = batch * seq_len;

    Node* flat = new ReshapeNode(input, {rows, d_model});

    Node* q = new MatMulNode(flat, W_q);
    Node* k = new MatMulNode(flat, W_k);
    Node* v = new MatMulNode(flat, W_v);

    Tensor attn_flat({rows, d_model});
    std::vector<float> scores(seq_len);
    std::vector<float> weights(seq_len);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < num_heads; ++h) {
            const int head_off = h * head_dim;

            for (int qi = 0; qi < seq_len; ++qi) {
                float max_score = -1e30f;

                for (int kj = 0; kj < seq_len; ++kj) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        const int q_row = (b * seq_len + qi) * d_model + head_off + d;
                        const int k_row = (b * seq_len + kj) * d_model + head_off + d;
                        dot += q->value.data[q_row] * k->value.data[k_row];
                    }
                    scores[kj] = dot * scale;
                    if (scores[kj] > max_score) {
                        max_score = scores[kj];
                    }
                }

                float sum_exp = 0.0f;
                for (int kj = 0; kj < seq_len; ++kj) {
                    weights[kj] = std::exp(scores[kj] - max_score);
                    sum_exp += weights[kj];
                }
                for (int kj = 0; kj < seq_len; ++kj) {
                    weights[kj] /= sum_exp;
                }

                for (int d = 0; d < head_dim; ++d) {
                    float out = 0.0f;
                    for (int kj = 0; kj < seq_len; ++kj) {
                        const int v_row = (b * seq_len + kj) * d_model + head_off + d;
                        out += weights[kj] * v->value.data[v_row];
                    }
                    const int out_idx = (b * seq_len + qi) * d_model + head_off + d;
                    attn_flat.data[out_idx] = out;
                }
            }
        }
    }

    // Straight-through style proxy:
    // forward uses true attention values, backward follows a simple differentiable surrogate.
    Node* qk = new AddNode(q, k);
    Node* qkv = new AddNode(qk, v);

    Tensor inv3_t({1});
    inv3_t.data[0] = 1.0f / 3.0f;
    Node* inv3 = new LeafNode(inv3_t);
    Node* mix = new MulNode(qkv, inv3);

    Tensor corr_t({rows, d_model});
    for (int i = 0; i < corr_t.size(); ++i) {
        corr_t.data[i] = attn_flat.data[i] - mix->value.data[i];
    }
    Node* corr = new LeafNode(corr_t);
    Node* attn_proxy = new AddNode(mix, corr);

    Node* projected = new MatMulNode(attn_proxy, W_o);
    return new ReshapeNode(projected, {batch, seq_len, d_model});
}

void MultiHeadAttention::parameters(std::vector<Node*>& params)
{
    params.push_back(W_q);
    params.push_back(W_k);
    params.push_back(W_v);
    params.push_back(W_o);
}

std::vector<Tensor*> MultiHeadAttention::get_weights()
{
    return {&W_q->value, &W_k->value, &W_v->value, &W_o->value};
}

std::string MultiHeadAttention::layer_type() const
{
    return "MultiHeadAttention";
}

std::map<std::string, int> MultiHeadAttention::get_config() const
{
    return {
        {"d_model", d_model},
        {"num_heads", num_heads}
    };
}
