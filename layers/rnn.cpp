#include "rnn.h"
#include "../autodiff/node.h"
#include "../tensor/tensor.h"

#include <cstdlib>
#include <ctime>
#include <cassert>

// ------------------------------------------------------------
// Random initializer
// ------------------------------------------------------------
static float rand_small() {
    return ((float)std::rand() / RAND_MAX - 0.5f) * 0.1f;
}

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------
SimpleRNN::SimpleRNN(int in_size, int hid_size)
    : input_size(in_size),
      hidden_size(hid_size),
      hidden_state({1, hid_size})
{
    static bool seeded = false;
    if (!seeded) {
        std::srand((unsigned)std::time(nullptr));
        seeded = true;
    }

    Tensor wx({input_size, hidden_size});
    Tensor wh({hidden_size, hidden_size});
    Tensor bias({1, hidden_size});

    for (int i = 0; i < wx.size(); ++i)
        wx.data[i] = rand_small();

    for (int i = 0; i < wh.size(); ++i)
        wh.data[i] = rand_small();

    for (int i = 0; i < bias.size(); ++i)
        bias.data[i] = 0.0f;

    Wx = new LeafNode(wx);
    Wh = new LeafNode(wh);
    b  = new LeafNode(bias);
}

// ------------------------------------------------------------
// Move Constructor
// ------------------------------------------------------------
SimpleRNN::SimpleRNN(SimpleRNN&& other) noexcept
{
    input_size  = other.input_size;
    hidden_size = other.hidden_size;

    Wx = other.Wx;
    Wh = other.Wh;
    b  = other.b;

    hidden_state = std::move(other.hidden_state);

    other.Wx = nullptr;
    other.Wh = nullptr;
    other.b  = nullptr;
}

// ------------------------------------------------------------
// Move Assignment
// ------------------------------------------------------------
SimpleRNN& SimpleRNN::operator=(SimpleRNN&& other) noexcept
{
    if (this != &other) {

        delete Wx;
        delete Wh;
        delete b;

        input_size  = other.input_size;
        hidden_size = other.hidden_size;

        Wx = other.Wx;
        Wh = other.Wh;
        b  = other.b;

        hidden_state = std::move(other.hidden_state);

        other.Wx = nullptr;
        other.Wh = nullptr;
        other.b  = nullptr;
    }

    return *this;
}

// ------------------------------------------------------------
// Forward (FULL SEQUENCE OUTPUT)
// ------------------------------------------------------------
Node* SimpleRNN::forward(Node* input)
{
    assert(input);
    assert(input->value.shape.size() == 3);
    assert(input->value.shape[2] == input_size);

    int batch_size = input->value.shape[0];
    int seq_len    = input->value.shape[1];

    // Reset hidden state tensor
    if (hidden_state.shape[0] != batch_size)
        hidden_state = Tensor({batch_size, hidden_size});

    for (int i = 0; i < hidden_state.size(); ++i)
        hidden_state.data[i] = 0.0f;

    // Initial hidden state as NODE (important!)
    Node* h = new LeafNode(hidden_state);

    for (int t = 0; t < seq_len; ++t)
    {
        // Extract xt
        Tensor xt_tensor({batch_size, input_size});

        for (int bi = 0; bi < batch_size; ++bi)
        {
            for (int i = 0; i < input_size; ++i)
            {
                int index =
                    bi * seq_len * input_size +
                    t * input_size +
                    i;

                xt_tensor.data[bi * input_size + i] =
                    input->value.data[index];
            }
        }

        Node* xt = new LeafNode(xt_tensor);

        Node* xWx = new MatMulNode(xt, Wx);
        Node* hWh = new MatMulNode(h, Wh);

        Node* sum     = new AddNode(xWx, hWh);
        Node* pre_act = new AddNode(sum, b);

        h = new TanhNode(pre_act);
    }

    // 🔥 Return final hidden state (CONNECTED graph!)
    return h;
}

// ------------------------------------------------------------
// Parameters
// ------------------------------------------------------------
void SimpleRNN::parameters(std::vector<Node*>& params)
{
    params.push_back(Wx);
    params.push_back(Wh);
    params.push_back(b);
}

std::vector<Tensor*> SimpleRNN::get_weights()
{
    return {&Wx->value, &Wh->value, &b->value};
}

std::string SimpleRNN::layer_type() const
{
    return "SimpleRNN";
}

std::map<std::string, int> SimpleRNN::get_config() const
{
    return {
        {"input_size", input_size},
        {"hidden_size", hidden_size}
    };
}

// ------------------------------------------------------------
// Reset hidden state
// ------------------------------------------------------------
void SimpleRNN::reset_state()
{
    hidden_state = Tensor({1, hidden_size});
}

// ------------------------------------------------------------
// Destructor
// ------------------------------------------------------------
SimpleRNN::~SimpleRNN()
{
    delete Wx;
    delete Wh;
    delete b;
}