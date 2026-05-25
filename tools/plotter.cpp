#include "plotter.h"

#include <fstream>
#include <iomanip>

bool Plotter::save_loss_curve(const std::vector<float>& losses, const std::string& filename)
{
    std::ofstream out(filename, std::ios::trunc);
    if (!out) {
        return false;
    }

    out << "epoch,loss\n";
    out << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < losses.size(); ++i) {
        out << (i + 1) << "," << losses[i] << "\n";
    }

    return true;
}
