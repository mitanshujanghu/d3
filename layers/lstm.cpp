#include "lstm.h"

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

Node* affine(Node* x, Node* h, Node* wx, Node* wh, Node* b)
{
    Node* x_proj = new MatMulNode(x, wx);
    Node* h_proj = new MatMulNode(h, wh);
    Node* sum = new AddNode(x_proj, h_proj);
    return new AddNode(sum, b);
}

} // namespace

LSTM::LSTM(int in_size, int hid_size)
    : input_size(in_size),
      hidden_size(hid_size),
      hidden_state({1, hid_size}),
      cell_state({1, hid_size})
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

    Wxi = new LeafNode(init_weight(input_size, hidden_size));
    Whi = new LeafNode(init_weight(hidden_size, hidden_size));
    bi = new LeafNode(init_bias());

    Wxf = new LeafNode(init_weight(input_size, hidden_size));
    Whf = new LeafNode(init_weight(hidden_size, hidden_size));
    bf = new LeafNode(init_bias());

    Wxg = new LeafNode(init_weight(input_size, hidden_size));
    Whg = new LeafNode(init_weight(hidden_size, hidden_size));
    bg = new LeafNode(init_bias());

    Wxo = new LeafNode(init_weight(input_size, hidden_size));
    Who = new LeafNode(init_weight(hidden_size, hidden_size));
    bo = new LeafNode(init_bias());
}

LSTM::LSTM(LSTM&& other) noexcept
{
    input_size = other.input_size;
    hidden_size = other.hidden_size;

    Wxi = other.Wxi;
    Whi = other.Whi;
    bi = other.bi;
    Wxf = other.Wxf;
    Whf = other.Whf;
    bf = other.bf;
    Wxg = other.Wxg;
    Whg = other.Whg;
    bg = other.bg;
    Wxo = other.Wxo;
    Who = other.Who;
    bo = other.bo;

    hidden_state = std::move(other.hidden_state);
    cell_state = std::move(other.cell_state);

    other.Wxi = nullptr;
    other.Whi = nullptr;
    other.bi = nullptr;
    other.Wxf = nullptr;
    other.Whf = nullptr;
    other.bf = nullptr;
    other.Wxg = nullptr;
    other.Whg = nullptr;
    other.bg = nullptr;
    other.Wxo = nullptr;
    other.Who = nullptr;
    other.bo = nullptr;
}

LSTM& LSTM::operator=(LSTM&& other) noexcept
{
    if (this != &other) {
        delete Wxi;
        delete Whi;
        delete bi;
        delete Wxf;
        delete Whf;
        delete bf;
        delete Wxg;
        delete Whg;
        delete bg;
        delete Wxo;
        delete Who;
        delete bo;

        input_size = other.input_size;
        hidden_size = other.hidden_size;

        Wxi = other.Wxi;
        Whi = other.Whi;
        bi = other.bi;
        Wxf = other.Wxf;
        Whf = other.Whf;
        bf = other.bf;
        Wxg = other.Wxg;
        Whg = other.Whg;
        bg = other.bg;
        Wxo = other.Wxo;
        Who = other.Who;
        bo = other.bo;

        hidden_state = std::move(other.hidden_state);
        cell_state = std::move(other.cell_state);

        other.Wxi = nullptr;
        other.Whi = nullptr;
        other.bi = nullptr;
        other.Wxf = nullptr;
        other.Whf = nullptr;
        other.bf = nullptr;
        other.Wxg = nullptr;
        other.Whg = nullptr;
        other.bg = nullptr;
        other.Wxo = nullptr;
        other.Who = nullptr;
        other.bo = nullptr;
    }

    return *this;
}

Node* LSTM::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 3);
    assert(input->value.shape[2] == input_size);

    const int batch_size = input->value.shape[0];
    const int seq_len = input->value.shape[1];

    if (hidden_state.shape[0] != batch_size) {
        hidden_state = Tensor({batch_size, hidden_size});
        cell_state = Tensor({batch_size, hidden_size});
    }

    for (int i = 0; i < hidden_state.size(); ++i) {
        hidden_state.data[i] = 0.0f;
        cell_state.data[i] = 0.0f;
    }

    Node* h = new LeafNode(hidden_state);
    Node* c = new LeafNode(cell_state);
    Sigmoid sigmoid;

    for (int t = 0; t < seq_len; ++t) {
        Node* xt = new LeafNode(slice_timestep(input->value, t, input_size));

        Node* i_t = sigmoid.forward(affine(xt, h, Wxi, Whi, bi));
        Node* f_t = sigmoid.forward(affine(xt, h, Wxf, Whf, bf));
        Node* g_t = new TanhNode(affine(xt, h, Wxg, Whg, bg));
        Node* o_t = sigmoid.forward(affine(xt, h, Wxo, Who, bo));

        Node* retained = new MulNode(f_t, c);
        Node* written = new MulNode(i_t, g_t);
        c = new AddNode(retained, written);
        h = new MulNode(o_t, new TanhNode(c));
    }

    return h;
}

void LSTM::parameters(std::vector<Node*>& params)
{
    params.push_back(Wxi);
    params.push_back(Whi);
    params.push_back(bi);
    params.push_back(Wxf);
    params.push_back(Whf);
    params.push_back(bf);
    params.push_back(Wxg);
    params.push_back(Whg);
    params.push_back(bg);
    params.push_back(Wxo);
    params.push_back(Who);
    params.push_back(bo);
}

std::vector<Tensor*> LSTM::get_weights()
{
    return {
        &Wxi->value, &Whi->value, &bi->value,
        &Wxf->value, &Whf->value, &bf->value,
        &Wxg->value, &Whg->value, &bg->value,
        &Wxo->value, &Who->value, &bo->value
    };
}

std::string LSTM::layer_type() const
{
    return "LSTM";
}

std::map<std::string, int> LSTM::get_config() const
{
    return {
        {"input_size", input_size},
        {"hidden_size", hidden_size}
    };
}

void LSTM::reset_state()
{
    hidden_state = Tensor({1, hidden_size});
    cell_state = Tensor({1, hidden_size});
}

LSTM::~LSTM()
{
    delete Wxi;
    delete Whi;
    delete bi;
    delete Wxf;
    delete Whf;
    delete bf;
    delete Wxg;
    delete Whg;
    delete bg;
    delete Wxo;
    delete Who;
    delete bo;
}
