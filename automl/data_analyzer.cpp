#include "data_analyzer.h"

#include <cmath>
#include <unordered_map>

namespace {

bool is_discrete_label(float value)
{
    const float rounded = std::round(value);
    return std::fabs(value - rounded) < 1e-5f;
}

} // namespace

DataInfo DataAnalyzer::analyze(const Tensor& X, const Tensor& Y)
{
    DataInfo info;

    if (!X.shape.empty()) {
        info.num_samples = X.shape[0];
        info.input_dims = static_cast<int>(X.shape.size()) - 1;
    }

    info.is_sequence = (X.shape.size() == 3);
    if (info.is_sequence) {
        info.sequence_length = X.shape[1];
        info.feature_dim = X.shape[2];
    } else if (X.shape.size() >= 2) {
        info.feature_dim = X.shape.back();
    }

    std::unordered_map<int, int> class_counts;
    bool all_discrete = true;

    for (int i = 0; i < Y.size(); ++i) {
        const float v = Y.data[i];
        if (!is_discrete_label(v)) {
            all_discrete = false;
            break;
        }

        const int cls = static_cast<int>(std::round(v));
        class_counts[cls] += 1;
    }

    info.is_classification = all_discrete && !class_counts.empty();
    if (info.is_classification) {
        info.num_classes = static_cast<int>(class_counts.size());

        int max_class = 0;
        int total = 0;
        for (const auto& kv : class_counts) {
            if (kv.second > max_class) {
                max_class = kv.second;
            }
            total += kv.second;
        }

        info.class_imbalance_ratio = (total > 0)
            ? static_cast<float>(max_class) / static_cast<float>(total)
            : 0.0f;
    } else {
        info.num_classes = 0;
        info.class_imbalance_ratio = 0.0f;
    }

    return info;
}
