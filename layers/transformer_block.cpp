#include "transformer_block.h"

#include "dense.h"
#include "layer_norm.h"
#include "multihead_attention.h"
#include "positional_encoding.h"
#include "relu.h"

#include "../autodiff/node.h"

#include <cassert>
#include <utility>

TransformerBlock::TransformerBlock(int model_dim, int heads, int ff_hidden_dim, int max_length)
    : d_model(model_dim),
      num_heads(heads),
      ff_dim(ff_hidden_dim > 0 ? ff_hidden_dim : model_dim * 4),
      max_len(max_length)
{
    assert(d_model > 0);
    assert(num_heads > 0);
    assert((d_model % num_heads) == 0);

    mha = new MultiHeadAttention(d_model, num_heads);
    pos_enc = new PositionalEncoding(d_model, max_len);
    norm1 = new LayerNorm(d_model);
    ffn1 = new Dense(d_model, ff_dim);
    relu = new ReLU();
    ffn2 = new Dense(ff_dim, d_model);
    norm2 = new LayerNorm(d_model);
}

TransformerBlock::TransformerBlock(TransformerBlock&& other) noexcept
{
    d_model = other.d_model;
    num_heads = other.num_heads;
    ff_dim = other.ff_dim;
    max_len = other.max_len;

    mha = other.mha;
    pos_enc = other.pos_enc;
    norm1 = other.norm1;
    ffn1 = other.ffn1;
    relu = other.relu;
    ffn2 = other.ffn2;
    norm2 = other.norm2;

    other.mha = nullptr;
    other.pos_enc = nullptr;
    other.norm1 = nullptr;
    other.ffn1 = nullptr;
    other.relu = nullptr;
    other.ffn2 = nullptr;
    other.norm2 = nullptr;
}

TransformerBlock& TransformerBlock::operator=(TransformerBlock&& other) noexcept
{
    if (this != &other) {
        delete mha;
        delete pos_enc;
        delete norm1;
        delete ffn1;
        delete relu;
        delete ffn2;
        delete norm2;

        d_model = other.d_model;
        num_heads = other.num_heads;
        ff_dim = other.ff_dim;
        max_len = other.max_len;

        mha = other.mha;
        pos_enc = other.pos_enc;
        norm1 = other.norm1;
        ffn1 = other.ffn1;
        relu = other.relu;
        ffn2 = other.ffn2;
        norm2 = other.norm2;

        other.mha = nullptr;
        other.pos_enc = nullptr;
        other.norm1 = nullptr;
        other.ffn1 = nullptr;
        other.relu = nullptr;
        other.ffn2 = nullptr;
        other.norm2 = nullptr;
    }

    return *this;
}

TransformerBlock::~TransformerBlock()
{
    delete mha;
    delete pos_enc;
    delete norm1;
    delete ffn1;
    delete relu;
    delete ffn2;
    delete norm2;
}

Node* TransformerBlock::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 3 && "TransformerBlock expects [batch, seq, d_model].");
    assert(input->value.shape[2] == d_model);

    Node* x_pos = pos_enc->forward(input);
    Node* attn_out = mha->forward(x_pos);
    Node* resid1 = new AddNode(x_pos, attn_out);
    Node* normed1 = norm1->forward(resid1);

    const int batch = normed1->value.shape[0];
    const int seq_len = normed1->value.shape[1];

    Node* ff_in = new ReshapeNode(normed1, {batch * seq_len, d_model});
    Node* ff_hidden = ffn1->forward(ff_in);
    Node* ff_act = relu->forward(ff_hidden);
    Node* ff_out_2d = ffn2->forward(ff_act);
    Node* ff_out = new ReshapeNode(ff_out_2d, {batch, seq_len, d_model});

    Node* resid2 = new AddNode(normed1, ff_out);
    return norm2->forward(resid2);
}

void TransformerBlock::parameters(std::vector<Node*>& params)
{
    mha->parameters(params);
    norm1->parameters(params);
    ffn1->parameters(params);
    ffn2->parameters(params);
    norm2->parameters(params);
}

std::vector<Tensor*> TransformerBlock::get_weights()
{
    std::vector<Tensor*> out;

    auto append = [&out](std::vector<Tensor*> src) {
        out.insert(out.end(), src.begin(), src.end());
    };

    append(mha->get_weights());
    append(norm1->get_weights());
    append(ffn1->get_weights());
    append(ffn2->get_weights());
    append(norm2->get_weights());

    return out;
}

std::string TransformerBlock::layer_type() const
{
    return "TransformerBlock";
}

std::map<std::string, int> TransformerBlock::get_config() const
{
    return {
        {"d_model", d_model},
        {"num_heads", num_heads},
        {"ff_dim", ff_dim},
        {"max_len", max_len}
    };
}
