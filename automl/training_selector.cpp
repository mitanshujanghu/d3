#include "training_selector.h"

TrainingConfig TrainingSelector::select_training(const DataInfo& info)
{
    TrainingConfig cfg;

    if (info.num_samples < 1000) {
        cfg.optimizer = "Adam";
        cfg.learning_rate = 0.001f;
    } else {
        cfg.optimizer = "SGD";
        cfg.learning_rate = 0.01f;
    }

    if (info.class_imbalance_ratio > 0.7f) {
        cfg.learning_rate *= 0.5f;
    }

    if (info.num_samples > 0 && info.num_samples < 200) {
        cfg.learning_rate *= 1.2f;
    }

    return cfg;
}
