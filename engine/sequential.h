#pragma once
#include "model.h"
#include "layer.h"
#include <string>
#include <vector>

class Sequential : public Model {
private:
    std::vector<Layer*> layers;

public:
    Sequential() = default;

    // Disable copy (prevents double delete)
    Sequential(const Sequential&) = delete;
    Sequential& operator=(const Sequential&) = delete;

    // Allow move
    Sequential(Sequential&& other) noexcept;
    Sequential& operator=(Sequential&& other) noexcept;

    void add(Layer* layer);

    Node* forward(Node* x) override;

    void parameters(std::vector<Node*>& params) override;

    void set_training(bool enabled) override;

    const std::vector<Layer*>& get_layers() const { return layers; }
    std::vector<Layer*>& get_layers() { return layers; }

    void clear();
    void save(const std::string& path);
    void load(const std::string& path);

    ~Sequential();

    // Legacy fit (kept for compatibility)
    void fit(const std::vector<float>& X,
             const std::vector<float>& Y,
             int epochs,
             float lr);
};
