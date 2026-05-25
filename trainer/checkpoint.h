#pragma once

#include "../engine/sequential.h"

#include <fstream>
#include <stdexcept>
#include <string>

inline void save_checkpoint(Sequential& model,
                            const std::string& path,
                            int epoch,
                            float learning_rate)
{
    model.save(path + ".nn");

    std::ofstream meta(path + ".meta", std::ios::trunc);
    if (!meta) {
        throw std::runtime_error("Failed to open checkpoint meta file for writing.");
    }

    meta << epoch << "\n";
    meta << learning_rate << "\n";
}

inline bool load_checkpoint(Sequential& model,
                            const std::string& path,
                            int& epoch,
                            float& learning_rate)
{
    std::ifstream meta(path + ".meta");
    if (!meta) {
        return false;
    }

    if (!(meta >> epoch)) {
        return false;
    }

    if (!(meta >> learning_rate)) {
        return false;
    }

    model.load(path + ".nn");
    return true;
}
