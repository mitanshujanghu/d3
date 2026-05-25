#include <iostream>

#include "../engine/sequential.h"
#include "../layers/dense.h"
#include "../trainer/trainer.h"
#include "../utils/timer.h"

int main()
{
    constexpr int samples = 1000;
    constexpr int in_features = 10;
    constexpr int epochs = 50;

    Tensor X({samples, in_features});
    Tensor Y({samples, 1});

    for (int i = 0; i < samples; ++i) {
        float target = 0.0f;
        for (int j = 0; j < in_features; ++j) {
            const float v = static_cast<float>((i + j) % 37) * 0.01f;
            X.data[i * in_features + j] = v;
            target += static_cast<float>(j + 1) * 0.05f * v;
        }
        Y.data[i] = target;
    }

    Sequential model;
    model.add(new Dense(in_features, 1));

    Trainer trainer;
    trainer.set_static_graph_mode(true);
    trainer.set_gradient_clip_value(0.0f);
    trainer.set_precision_float64_accum(false);

    Timer timer;
    timer.tic();
    trainer.train(model, X, Y, epochs, 0.01f, 32);
    const double total_ms = timer.toc();
    const double per_epoch_ms = total_ms / static_cast<double>(epochs);

    std::cout << "===== BENCHMARK =====\n";
    std::cout << "Samples: " << samples << "\n";
    std::cout << "Epochs: " << epochs << "\n";
    std::cout << "Time: " << total_ms << " ms\n";
    std::cout << "Time/epoch: " << per_epoch_ms << " ms\n";
    std::cout << "=====================\n";
    return 0;
}
