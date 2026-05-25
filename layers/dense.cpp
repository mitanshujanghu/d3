#include "dense.h"
#include "../autodiff/node.h"
#include "../tensor/tensor.h"

#include <cstdlib>
#include <ctime>
#include <cassert>

// ------------------------------------------------------------
// Random small initializer
// ------------------------------------------------------------
static float rand_small() {
    return ((float)std::rand() / RAND_MAX - 0.5f) * 0.1f;
}

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------
Dense::Dense(int in_f, int out_f)
    : in_features(in_f),
      out_features(out_f)
{
    static bool seeded = false;
    if (!seeded) {
        std::srand((unsigned)std::time(nullptr));
        seeded = true;
    }

    Tensor w({in_features, out_features});
    Tensor bias({1, out_features});

    for (int i = 0; i < w.size(); ++i)
        w.data[i] = rand_small();

    for (int i = 0; i < bias.size(); ++i)
        bias.data[i] = 0.0f;

    W = new LeafNode(w);
    b = new LeafNode(bias);
}

// ------------------------------------------------------------
// Move Constructor
// ------------------------------------------------------------
Dense::Dense(Dense&& other) noexcept
{
    W = other.W;
    b = other.b;
    in_features = other.in_features;
    out_features = other.out_features;

    other.W = nullptr;
    other.b = nullptr;
}

// ------------------------------------------------------------
// Move Assignment
// ------------------------------------------------------------
Dense& Dense::operator=(Dense&& other) noexcept
{
    if (this != &other) {

        delete W;
        delete b;

        W = other.W;
        b = other.b;
        in_features = other.in_features;
        out_features = other.out_features;

        other.W = nullptr;
        other.b = nullptr;
    }

    return *this;
}

// ------------------------------------------------------------
// Destructor
// ------------------------------------------------------------
Dense::~Dense()
{
    delete W;
    delete b;
}

// ------------------------------------------------------------
// Forward
// ------------------------------------------------------------
Node* Dense::forward(Node* input)
{
    assert(input);
    assert(input->value.shape.size() == 2);
    assert(input->value.shape[1] == in_features);

    Node* z = new MatMulNode(input, W);
    Node* out = new AddNode(z, b);
    return out;
}

// ------------------------------------------------------------
// Parameters
// ------------------------------------------------------------
void Dense::parameters(std::vector<Node*>& params)
{
    params.push_back(W);
    params.push_back(b);
}

std::vector<Tensor*> Dense::get_weights()
{
    return {&W->value, &b->value};
}

std::string Dense::layer_type() const
{
    return "Dense";
}

std::map<std::string, int> Dense::get_config() const
{
    return {
        {"in", in_features},
        {"out", out_features}
    };
}
