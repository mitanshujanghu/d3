#include "conv2d.h"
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
Conv2D::Conv2D(int k,
                             int in_c,
                             int out_c,
                             int s,
                             int p)
        : in_channels(in_c),
            out_channels(out_c),
      kernel_size(k),
            stride(s),
            padding(p)
{
        assert(kernel_size > 0);
        assert(in_channels > 0);
        assert(out_channels > 0);
        assert(stride > 0);
        assert(padding >= 0);

    static bool seeded = false;
    if (!seeded) {
        std::srand((unsigned)std::time(nullptr));
        seeded = true;
    }

    Tensor kernel({out_channels, in_channels, kernel_size, kernel_size});
    Tensor bias({out_channels});

    for (int i = 0; i < kernel.size(); ++i)
        kernel.data[i] = rand_small();

    for (int i = 0; i < bias.size(); ++i) {
        bias.data[i] = 0.0f;
    }

    W = new LeafNode(kernel);
    b = new LeafNode(bias);
}

// ------------------------------------------------------------
// Move Constructor
// ------------------------------------------------------------
Conv2D::Conv2D(Conv2D&& other) noexcept
{
    in_channels = other.in_channels;
    out_channels = other.out_channels;
    kernel_size = other.kernel_size;
    stride = other.stride;
    padding = other.padding;
    W = other.W;
    b = other.b;

    other.W = nullptr;
    other.b = nullptr;
}

// ------------------------------------------------------------
// Move Assignment
// ------------------------------------------------------------
Conv2D& Conv2D::operator=(Conv2D&& other) noexcept
{
    if (this != &other) {

        delete W;
        delete b;

        in_channels = other.in_channels;
        out_channels = other.out_channels;
        kernel_size = other.kernel_size;
        stride = other.stride;
        padding = other.padding;
        W = other.W;
        b = other.b;

        other.W = nullptr;
        other.b = nullptr;
    }

    return *this;
}

// ------------------------------------------------------------
// Forward
// ------------------------------------------------------------
Node* Conv2D::forward(Node* input)
{
    assert(input);
    assert(input->value.shape.size() == 4 && "Conv2D expects [N,C,H,W] input.");
    assert(input->value.shape[1] == in_channels && "Conv2D input channels mismatch.");

    return new Conv2DNode(input, W, b, stride, padding);
}

// ------------------------------------------------------------
// Parameters
// ------------------------------------------------------------
void Conv2D::parameters(std::vector<Node*>& params)
{
    params.push_back(W);
    params.push_back(b);
}

std::vector<Tensor*> Conv2D::get_weights()
{
    return {&W->value, &b->value};
}

std::string Conv2D::layer_type() const
{
    return "Conv2D";
}

std::map<std::string, int> Conv2D::get_config() const
{
    return {
        {"kernel", kernel_size},
        {"in_channels", in_channels},
        {"out_channels", out_channels},
        {"stride", stride},
        {"padding", padding}
    };
}

// ------------------------------------------------------------
// Destructor
// ------------------------------------------------------------
Conv2D::~Conv2D()
{
    delete W;
    delete b;
}
