#include "dropout.h"

#include "../autodiff/node.h"

#include <cassert>
#include <cstdlib>
#include <ctime>

Dropout::Dropout(float drop_prob)
        : p(drop_prob),
      mask(),
      training(true)
{
        assert(drop_prob >= 0.0f && drop_prob < 1.0f);

    static bool seeded = false;
    if (!seeded) {
        std::srand(static_cast<unsigned>(std::time(nullptr)));
        seeded = true;
    }
}

Node* Dropout::forward(Node* input)
{
    assert(input);

    if (!training || p <= 0.0f) {
        return input;
    }

    const float keep_prob = 1.0f - p;
    const float scale = 1.0f / keep_prob;

    mask = Tensor(input->value.shape);
    Tensor scaled_mask(input->value.shape);

    for (int i = 0; i < mask.size(); ++i) {
        const float r = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
        mask.data[i] = (r > p) ? 1.0f : 0.0f;
        scaled_mask.data[i] = mask.data[i] * scale;
    }

    Node* mask_node = new LeafNode(scaled_mask);
    return new MulNode(input, mask_node);
}

void Dropout::parameters(std::vector<Node*>& params)
{
    (void)params;
}

std::string Dropout::layer_type() const
{
    return "Dropout";
}

std::map<std::string, int> Dropout::get_config() const
{
    return {
        {"p_x1000", static_cast<int>(p * 1000.0f + 0.5f)}
    };
}
