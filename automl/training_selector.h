#pragma once

#include "data_analyzer.h"

#include <string>

struct TrainingConfig {
    std::string optimizer;
    float learning_rate = 0.001f;
};

class TrainingSelector {
public:
    static TrainingConfig select_training(const DataInfo& info);
};
