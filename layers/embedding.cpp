#include "embedding.h"

#include <cassert>
#include <cstdlib>
#include <ctime>

namespace {

float rand_small()
{
    return (static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX) - 0.5f) * 0.1f;
}

} // namespace

Embedding::Embedding(int vocab, int dim)
    : vocab_size(vocab),
      embed_dim(dim)
{
    assert(vocab_size > 0);
    assert(embed_dim > 0);

    static bool seeded = false;
    if (!seeded) {
        std::srand(static_cast<unsigned>(std::time(nullptr)));
        seeded = true;
    }

    Tensor w({vocab_size, embed_dim});
    for (int i = 0; i < w.size(); ++i) {
        w.data[i] = rand_small();
    }
    weights_node = new LeafNode(w);
}

Embedding::Embedding(Embedding&& other) noexcept
{
    vocab_size = other.vocab_size;
    embed_dim = other.embed_dim;
    weights_node = other.weights_node;
    other.weights_node = nullptr;
}

Embedding& Embedding::operator=(Embedding&& other) noexcept
{
    if (this != &other) {
        delete weights_node;
        vocab_size = other.vocab_size;
        embed_dim = other.embed_dim;
        weights_node = other.weights_node;
        other.weights_node = nullptr;
    }
    return *this;
}

Embedding::~Embedding()
{
    delete weights_node;
}

Node* Embedding::forward(Node* input)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 2 && "Embedding expects [batch, seq_len] index tensor.");
    return new EmbeddingNode(input, weights_node);
}

void Embedding::parameters(std::vector<Node*>& params)
{
    params.push_back(weights_node);
}

std::vector<Tensor*> Embedding::get_weights()
{
    return {&weights_node->value};
}

std::string Embedding::layer_type() const
{
    return "Embedding";
}

std::map<std::string, int> Embedding::get_config() const
{
    return {
        {"vocab_size", vocab_size},
        {"embed_dim", embed_dim}
    };
}
