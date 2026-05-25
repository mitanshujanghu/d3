#include <iostream>
#include <chrono>
#include <fstream>
#include <vector>
#include <algorithm>
#include <numeric>

#include "tensor/tensor.h"
#include "engine/auto_model.h"

static double now_ms()
{
    using namespace std::chrono;
    return duration<double, std::milli>(high_resolution_clock::now().time_since_epoch()).count();
}

struct Stats {
    double mean_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

static Stats summarize(const std::vector<double>& samples)
{
    Stats s;
    if (samples.empty()) {
        return s;
    }

    s.min_ms = *std::min_element(samples.begin(), samples.end());
    s.max_ms = *std::max_element(samples.begin(), samples.end());
    s.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) /
                static_cast<double>(samples.size());
    return s;
}

static Tensor make_demo_x()
{
    Tensor X({8, 2});
    for (int i = 0; i < 8; ++i) {
        float a = static_cast<float>(i) * 0.1f;
        float b = static_cast<float>(7 - i) * 0.1f;
        X.data[i * 2 + 0] = a;
        X.data[i * 2 + 1] = b;
    }
    return X;
}

static Tensor make_demo_y()
{
    Tensor Y({8, 1});
    for (int i = 0; i < 8; ++i) {
        float a = static_cast<float>(i) * 0.1f;
        float b = static_cast<float>(7 - i) * 0.1f;
        Y.data[i] = 2.0f * a + 3.0f * b;
    }
    return Y;
}

static Stats benchmark_matmul(int warmup_runs, int timed_runs)
{
    Tensor A({128, 128});
    Tensor B({128, 128});

    for (int i = 0; i < A.size(); ++i) {
        A.data[i] = static_cast<float>((i % 17) * 0.01f);
        B.data[i] = static_cast<float>((i % 13) * 0.02f);
    }

    for (int i = 0; i < warmup_runs; ++i) {
        Tensor C = A.matmul(B);
        (void)C;
    }

    std::vector<double> samples;
    samples.reserve(timed_runs);
    for (int i = 0; i < timed_runs; ++i) {
        const double t0 = now_ms();
        Tensor C = A.matmul(B);
        const double t1 = now_ms();
        samples.push_back(t1 - t0);
        if (i == 0) {
            std::cout << "MatMul checksum sample: " << C.data[0] << ", " << C.data[100] << "\n";
        }
    }

    return summarize(samples);
}

static Stats benchmark_fit(int warmup_runs, int timed_runs)
{
    std::vector<double> samples;
    samples.reserve(timed_runs);

    for (int i = 0; i < warmup_runs + timed_runs; ++i) {
        Tensor X = make_demo_x();
        Tensor Y = make_demo_y();
        AutoModel model;

        const double t0 = now_ms();
        model.fit(X, Y, 5, 0.01f, 2);
        const double t1 = now_ms();

        if (i >= warmup_runs) {
            samples.push_back(t1 - t0);
        }
    }

    return summarize(samples);
}

int main()
{
    std::cout << "=== Week 5 Benchmark ===\n";

    const int warmup_runs = 3;
    const int timed_runs = 10;

    const Stats matmul_stats = benchmark_matmul(warmup_runs, timed_runs);
    const Stats fit_stats = benchmark_fit(warmup_runs, timed_runs);

    std::cout << "MatMul 128x128 mean(ms): " << matmul_stats.mean_ms
              << " | min: " << matmul_stats.min_ms
              << " | max: " << matmul_stats.max_ms << "\n";
    std::cout << "AutoModel fit mean(ms): " << fit_stats.mean_ms
              << " | min: " << fit_stats.min_ms
              << " | max: " << fit_stats.max_ms << "\n";

    std::ofstream csv("week5_cpp_benchmark.csv", std::ios::trunc);
    if (csv) {
        csv << "metric,mean_ms,min_ms,max_ms,warmup_runs,timed_runs\n";
        csv << "matmul_128x128," << matmul_stats.mean_ms << ","
            << matmul_stats.min_ms << "," << matmul_stats.max_ms << ","
            << warmup_runs << "," << timed_runs << "\n";
        csv << "fit_small_5epochs," << fit_stats.mean_ms << ","
            << fit_stats.min_ms << "," << fit_stats.max_ms << ","
            << warmup_runs << "," << timed_runs << "\n";
    }

    std::cout << "=== Week 5 Benchmark Complete ===\n";
    return 0;
}
