#include <cmath>
#include <iostream>

#include "automl/data_analyzer.h"
#include "automl/model_selector.h"
#include "automl/training_selector.h"

namespace {

bool approx(float a, float b, float eps = 1e-6f)
{
    return std::fabs(a - b) <= eps;
}

Tensor make_tabular_x(int samples, int features)
{
    Tensor x({samples, features});
    for (int i = 0; i < x.size(); ++i) {
        x.data[i] = static_cast<float>((i % 17) - 8) * 0.1f;
    }
    return x;
}

Tensor make_class_labels(int samples, int classes)
{
    Tensor y({samples, 1});
    for (int i = 0; i < samples; ++i) {
        y.data[i] = static_cast<float>(i % classes);
    }
    return y;
}

bool test_small_dataset_selects_adam()
{
    Tensor x = make_tabular_x(100, 8);
    Tensor y = make_class_labels(100, 2);

    DataInfo info = DataAnalyzer::analyze(x, y);
    TrainingConfig cfg = TrainingSelector::select_training(info);

    return cfg.optimizer == "Adam";
}

bool test_large_dataset_selects_sgd()
{
    Tensor x = make_tabular_x(2000, 8);
    Tensor y = make_class_labels(2000, 3);

    DataInfo info = DataAnalyzer::analyze(x, y);
    TrainingConfig cfg = TrainingSelector::select_training(info);

    return cfg.optimizer == "SGD";
}

bool test_sequence_data_selects_rnn_or_transformer()
{
    Tensor x({32, 10, 16});
    Tensor y({32, 1});
    for (int i = 0; i < y.size(); ++i) {
        y.data[i] = static_cast<float>(i % 2);
    }

    DataInfo info = DataAnalyzer::analyze(x, y);
    std::string model = ModelSelector::select_model(info);

    return model == "rnn" || model == "transformer";
}

bool test_long_sequence_selects_transformer()
{
    Tensor x({32, 30, 16});
    Tensor y({32, 1});
    for (int i = 0; i < y.size(); ++i) {
        y.data[i] = static_cast<float>(i % 2);
    }

    DataInfo info = DataAnalyzer::analyze(x, y);
    std::string model = ModelSelector::select_model(info);

    return model == "transformer";
}

bool test_class_imbalance_adjusts_learning_rate()
{
    Tensor x = make_tabular_x(300, 8);
    Tensor y({300, 1});

    for (int i = 0; i < 300; ++i) {
        y.data[i] = (i < 270) ? 0.0f : 1.0f;
    }

    DataInfo info = DataAnalyzer::analyze(x, y);
    TrainingConfig cfg = TrainingSelector::select_training(info);

    return cfg.optimizer == "Adam" && cfg.learning_rate < 0.001f;
}

bool test_classification_detection()
{
    Tensor x = make_tabular_x(120, 6);
    Tensor y = make_class_labels(120, 4);

    DataInfo info = DataAnalyzer::analyze(x, y);

    return info.is_classification
        && info.num_classes == 4
        && info.class_imbalance_ratio > 0.2f;
}

bool test_regression_detection()
{
    Tensor x = make_tabular_x(64, 5);
    Tensor y({64, 1});

    for (int i = 0; i < 64; ++i) {
        y.data[i] = 0.13f * static_cast<float>(i) + 0.07f;
    }

    DataInfo info = DataAnalyzer::analyze(x, y);

    return !info.is_classification
        && info.num_classes == 0;
}

bool test_ann_selection()
{
    Tensor x = make_tabular_x(48, 9);
    Tensor y = make_class_labels(48, 3);

    DataInfo info = DataAnalyzer::analyze(x, y);
    const std::string model = ModelSelector::select_model(info);

    return model == "ann";
}

bool test_cnn_selection()
{
    Tensor x({16, 1, 28, 28});
    Tensor y = make_class_labels(16, 10);

    for (int i = 0; i < x.size(); ++i) {
        x.data[i] = static_cast<float>((i % 31) - 15) * 0.01f;
    }

    DataInfo info = DataAnalyzer::analyze(x, y);
    const std::string model = ModelSelector::select_model(info);

    return model == "cnn";
}

bool test_learning_rate_defaults()
{
    Tensor x_small = make_tabular_x(300, 8);
    Tensor y_small = make_class_labels(300, 2);

    Tensor x_large = make_tabular_x(1500, 8);
    Tensor y_large = make_class_labels(1500, 2);

    DataInfo small_info = DataAnalyzer::analyze(x_small, y_small);
    DataInfo large_info = DataAnalyzer::analyze(x_large, y_large);

    TrainingConfig small_cfg = TrainingSelector::select_training(small_info);
    TrainingConfig large_cfg = TrainingSelector::select_training(large_info);

    return small_cfg.optimizer == "Adam"
        && approx(small_cfg.learning_rate, 0.001f, 1e-7f)
        && large_cfg.optimizer == "SGD"
        && approx(large_cfg.learning_rate, 0.01f, 1e-7f);
}

bool test_data_analyzer_basic_fields()
{
    Tensor x({7, 12, 5});
    Tensor y({7, 1});

    for (int i = 0; i < y.size(); ++i) {
        y.data[i] = static_cast<float>(i % 2);
    }

    DataInfo info = DataAnalyzer::analyze(x, y);

    return info.num_samples == 7
        && info.feature_dim == 5
        && info.sequence_length == 12;
}

} // namespace

int main()
{
    int passed = 0;
    int total = 0;

    auto run = [&](const char* name, bool (*fn)()) {
        ++total;
        const bool ok = fn();
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
        if (ok) {
            ++passed;
        }
    };

    run("test_small_dataset_selects_adam", test_small_dataset_selects_adam);
    run("test_large_dataset_selects_sgd", test_large_dataset_selects_sgd);
    run("test_sequence_data_selects_rnn_or_transformer", test_sequence_data_selects_rnn_or_transformer);
    run("test_long_sequence_selects_transformer", test_long_sequence_selects_transformer);
    run("test_class_imbalance_adjusts_learning_rate", test_class_imbalance_adjusts_learning_rate);
    run("test_classification_detection", test_classification_detection);
    run("test_regression_detection", test_regression_detection);
    run("test_ann_selection", test_ann_selection);
    run("test_cnn_selection", test_cnn_selection);
    run("test_learning_rate_defaults", test_learning_rate_defaults);
    run("test_data_analyzer_basic_fields", test_data_analyzer_basic_fields);

    std::cout << "[AutoML] Passed " << passed << " / " << total << " tests.\n";
    return (passed == total) ? 0 : 1;
}
