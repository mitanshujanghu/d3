#pragma once

#include "../tensor/tensor.h"

struct DataInfo {
    int num_samples = 0;
    int input_dims = 0;
    int sequence_length = 0;
    int feature_dim = 0;

    int num_classes = 0;
    bool is_classification = false;
    bool is_sequence = false;

    float class_imbalance_ratio = 0.0f;
};

class DataAnalyzer {
public:
    static DataInfo analyze(const Tensor& X, const Tensor& Y);
};
