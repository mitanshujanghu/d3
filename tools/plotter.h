#pragma once

#include <string>
#include <vector>

class Plotter {
public:
    static bool save_loss_curve(const std::vector<float>& losses, const std::string& filename);
};
