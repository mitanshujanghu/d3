#include "gru.h"

#include "../autodiff/node.h"
#include "../tensor/tensor.h"
#include "sigmoid.h"

#include <cassert>
#include <cstdlib>
#include <ctime>
#include <utility>

namespace {

float rand_small()
{
    return ((static_cast<float>(std::rand()) / RAND_MAX) - 0.5f) * 0.1f;
}

Tensor make_constant(int rows, int cols, float value)
{
    Tensor tensor({rows, cols});
    for (int i = 0; i < tensor.size(); ++i) {
        tensor.data[i] = value;
    }
    return tensor;
}

Tensor slice_timestep(const Tensor& sequence, int timestep, int input_size)
{
    const int batch_size = sequence.shape[0];
    const int seq_len = sequence.shape[1];
    Tensor xt({batch_size, input_size});

    for (int b = 0; b < batch_size; ++b) {
        for (int i = 0; i < input_size; ++i) {
            const int src_index = b * seq_len * input_size + timestep * input_size + i;
            xt.data[b * input_size + i] = sequence.data[src_index];
        }
    }

    return xt;
}

Node* one_minus(Node* gate)
{
    Tensor ones = make_constant(gate->value.shape[0], gate->value.shape[1], 1.0f);
    Tensor neg_ones = make_constant(gate->value.shape[0], gate->value.shape[1], -1.0f);

    Node* one_node = new LeafNode(ones);
    Node* neg_one_node = new LeafNode(neg_ones);
    Node* neg_gate = new MulNode(gate, neg_one_node);
    return new AddNode(one_node, neg_gate);
}

Node* affine(Node* x, Node* h, Node* wx, Node* wh, Node* b)
{
    Node* x_proj = new MatMulNode(x, wx);
    Node* h_proj = new MatMulNode(h, wh);
    Node* sum = new AddNode(x_proj, h_proj);
    return new AddNode(sum, b);
}

} // namespace

GRU::GRU(int in_size, int hid_size)
    : input_size(in_size),
      hidden_size(hid_size),
      hidden_state({1, hid_size})
{
    static bool seeded = false;
    if (!seeded) {
        std::srand(static_cast<unsigned>(std::time(nullptr)));
        seeded = true;
    }

    auto init_weight = [](int rows, int cols) {
        Tensor t({rows, cols});
        for (int i = 0; i < t.size(); ++i) {
            t.data[i] = rand_small();
        }
        return t;
    };

    auto init_bias = [hid_size]() {
        Tensor t({1, hid_size});
        for (int i = 0; i < t.size(); ++i) {
            t.data[i] = 0.0f;
        }
        return t;
    };

    Wxz = new LeafNode(init_weight(input_size, hidden_size));
    Whz = new LeafNode(init_weight(hidden_size, hidden_size));
    bz = new LeafNode(init_bias());

    Wxr = new LeafNode(init_weight(input_size, hidden_size));
    Whr = new LeafNode(init_weight(hidden_size, hidden_size));
    br = new LeafNode(init_bias());

    Wxh = new LeafNode(init_weight(input_size, hidden_size));
    Whh = new LeafNode(init_weight(hidden_size, hidden_size));
    bh = new LeafNode(init_bias());
}

GRU::GRU(GRU&& other) noexcept
{
    input_size = other.input_size;
    hidden_size = other.hidden_size;

    Wxz = other.Wxz;
    Whz = other.Whz;
    bz = other.bz;
    Wxr = other.Wxr;
    Whr = other.Whr;
    br = other.br;
    Wxh = other.Wxh;
    Whh = other.Whh;
    bh = other.bh;

    hidden_state = std::move(other.hidden_state);

    other.Wxz = nullptr;
    other.Whz = nullptr;
    other.bz = nullptr;
    other.Wxr = nullptr;
    other.Whr = nullptr;
    other.br = nullptr;
    other.Wxh = nullptr;
    other.Whh = nullptr;
    other.bh = nullptr;
}

GRU& GRU::operator=(GRU&& other) noexcept
{
    if (this != &other) {
        delete Wxz;
        delete Whz;
        delete bz;
        delete Wxr;
        delete Whr;
        delete br;
        delete Wxh;
        delete Whh;
        delete bh;

        input_size = other.input_size;
        hidden_size = other.hidden_size;

        Wxz = other.Wxz;
        Whz = other.Whz;
        bz = other.bz;
        Wxr = other.Wxr;
        Whr = other.Whr;
        br = other.br;
        Wxh = other.Wxh;
        Whh = other.Whh;
        bh = other.bh;

        hidden_state = std::move(other.hidden_state);

        other.Wxz = nullptr;
        other.Whz = nullptr;
        other.bz = nullptr;
        other.Wxr = nullptr;
        other.Whr = nullptr;
        other.br = nullptr;
        other.Wxh = nullptr;
        other.Whh = nullptr;
        other.bh = nullptr;
    }

    return *this;
}

Node* GRU::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 3);
    assert(input->value.shape[2] == input_size);

    const int batch_size = input->value.shape[0];
    const int seq_len = input->value.shape[1];

    if (hidden_state.shape[0] != batch_size) {
        hidden_state = Tensor({batch_size, hidden_size});
    }

    for (int i = 0; i < hidden_state.size(); ++i) {
        hidden_state.data[i] = 0.0f;
    }

    Node* h = new LeafNode(hidden_state);
    Sigmoid sigmoid;

    for (int t = 0; t < seq_len; ++t) {
        Node* xt = new LeafNode(slice_timestep(input->value, t, input_size));

        Node* z_t = sigmoid.forward(affine(xt, h, Wxz, Whz, bz));
        Node* r_t = sigmoid.forward(affine(xt, h, Wxr, Whr, br));

        Node* reset_h = new MulNode(r_t, h);
        Node* candidate = new TanhNode(affine(xt, reset_h, Wxh, Whh, bh));

        Node* kept = new MulNode(one_minus(z_t), h);
        Node* updated = new MulNode(z_t, candidate);
        h = new AddNode(kept, updated);
    }

    return h;
}

void GRU::parameters(std::vector<Node*>& params)
{
    params.push_back(Wxz);
    params.push_back(Whz);
    params.push_back(bz);
    params.push_back(Wxr);
    params.push_back(Whr);
    params.push_back(br);
    params.push_back(Wxh);
    params.push_back(Whh);
    params.push_back(bh);
}

std::vector<Tensor*> GRU::get_weights()
{
    return {
        &Wxz->value, &Whz->value, &bz->value,
        &Wxr->value, &Whr->value, &br->value,
        &Wxh->value, &Whh->value, &bh->value
    };
}

std::string GRU::layer_type() const
{
    return "GRU";
}

std::map<std::string, int> GRU::get_config() const
{
    return {
        {"input_size", input_size},
        {"hidden_size", hidden_size}
    };
}

void GRU::reset_state()
{
    hidden_state = Tensor({1, hidden_size});
}

GRU::~GRU()
{
    delete Wxz;
    delete Whz;
    delete bz;
    delete Wxr;
    delete Whr;
    delete br;
    delete Wxh;
    delete Whh;
    delete bh;
}
