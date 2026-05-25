#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "tensor/tensor.h"
#include "engine/auto_model.h"
#include "engine/device.h"
#include "autodiff/node.h"

#if defined(GOD_USE_OPENMP)
#include <omp.h>
#endif

namespace {

using Clock = std::chrono::high_resolution_clock;

bool all_finite(const Tensor& t)
{
    for (int i = 0; i < t.size(); ++i) {
        if (!std::isfinite(t.data[i])) {
            return false;
        }
    }
    return true;
}

bool approx(float a, float b, float eps = 1e-4f)
{
    return std::fabs(a - b) <= eps;
}

double run_matmul_epochs(int epochs, int threads)
{
#if defined(GOD_USE_OPENMP)
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    Tensor A({256, 256});
    Tensor B({256, 256});
    for (int i = 0; i < A.size(); ++i) {
        A.data[i] = static_cast<float>((i % 97) * 0.01f);
        B.data[i] = static_cast<float>((i % 89) * 0.02f);
    }

    auto t0 = Clock::now();
    Tensor out;
    for (int e = 0; e < epochs; ++e) {
        out = A.matmul(B);
        A = out;
    }
    auto t1 = Clock::now();

    if (!all_finite(out)) {
        return -1.0;
    }

    std::chrono::duration<double, std::milli> ms = t1 - t0;
    return ms.count() / static_cast<double>(epochs);
}

bool test_week7_speed_openmp_scaling()
{
#if defined(GOD_USE_OPENMP)
    const int max_threads = omp_get_max_threads();
    if (max_threads < 2) {
        std::cout << "[Week7] OpenMP max threads < 2, scaling check skipped.\n";
        return true;
    }

    const double single_ms = run_matmul_epochs(12, 1);
    const double multi_ms = run_matmul_epochs(12, max_threads);

    std::cout << "[Week7] Time per epoch (threads=1): " << single_ms << " ms\n";
    std::cout << "[Week7] Time per epoch (threads=" << max_threads << "): " << multi_ms << " ms\n";

    if (single_ms <= 0.0 || multi_ms <= 0.0) {
        return false;
    }

    // Keep threshold moderate for CI/environment variance.
    return multi_ms < single_ms * 0.90;
#else
    std::cout << "[Week7] OpenMP not enabled; speed scaling check skipped.\n";
    return true;
#endif
}

bool train_and_validate_loss_drop(int threads, float& before, float& after)
{
#if defined(GOD_USE_OPENMP)
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    Tensor X({16, 2});
    Tensor Y({16, 1});

    for (int i = 0; i < 16; ++i) {
        const float a = static_cast<float>(i % 4);
        const float b = static_cast<float>(i / 4);
        X.data[i * 2 + 0] = a;
        X.data[i * 2 + 1] = b;
        Y.data[i] = 0.7f * a + 1.3f * b + 0.5f;
    }

    AutoModel model;
    before = model.evaluate_loss(X, Y);
    model.fit(X, Y, 50, 0.01f, 4);
    after = model.evaluate_loss(X, Y);

    return std::isfinite(before) && std::isfinite(after) && (after < before);
}

bool test_week7_training_correctness_no_nan()
{
    float before_single = 0.0f;
    float after_single = 0.0f;
    bool single_ok = train_and_validate_loss_drop(1, before_single, after_single);

#if defined(GOD_USE_OPENMP)
    const int max_threads = omp_get_max_threads();
#else
    const int max_threads = 1;
#endif

    float before_multi = 0.0f;
    float after_multi = 0.0f;
    bool multi_ok = train_and_validate_loss_drop(max_threads, before_multi, after_multi);

    std::cout << "[Week7] Correctness single-thread loss: " << before_single
              << " -> " << after_single << "\n";
    std::cout << "[Week7] Correctness multi-thread loss: " << before_multi
              << " -> " << after_multi << "\n";

    return single_ok && multi_ok;
}

bool test_week7_tensor_parallel_add_mul_sum_mean_edges()
{
    Tensor A({512, 256});
    Tensor B({1, 256});

    for (int i = 0; i < A.shape[0]; ++i) {
        for (int j = 0; j < A.shape[1]; ++j) {
            const int idx = i * A.shape[1] + j;
            A.data[idx] = static_cast<float>((idx % 29) - 14) * 0.1f;
        }
    }
    for (int j = 0; j < B.shape[1]; ++j) {
        B.data[j] = static_cast<float>((j % 11) - 5) * 0.2f;
    }

    Tensor add_out = A.add(B);
    Tensor mul_out = A.mul(B);

    bool add_ok = true;
    bool mul_ok = true;
    for (int i = 0; i < A.shape[0]; ++i) {
        for (int j = 0; j < A.shape[1]; ++j) {
            const int idx = i * A.shape[1] + j;
            const float expected_add = A.data[idx] + B.data[j];
            const float expected_mul = A.data[idx] * B.data[j];
            if (!approx(add_out.data[idx], expected_add, 1e-6f)) {
                add_ok = false;
            }
            if (!approx(mul_out.data[idx], expected_mul, 1e-6f)) {
                mul_ok = false;
            }
            if (!add_ok || !mul_ok) {
                break;
            }
        }
        if (!add_ok || !mul_ok) {
            break;
        }
    }

    Tensor S = add_out.sum();
    Tensor M = add_out.mean();
    float expected_sum = 0.0f;
    for (int i = 0; i < add_out.size(); ++i) {
        expected_sum += add_out.data[i];
    }
    const float expected_mean = expected_sum / static_cast<float>(add_out.size());

    Tensor empty({0});
    Tensor empty_sum = empty.sum();
    Tensor empty_mean = empty.mean();

    const bool reductions_ok = approx(S.data[0], expected_sum, 1e-2f)
                            && approx(M.data[0], expected_mean, 1e-5f)
                            && approx(empty_sum.data[0], 0.0f, 1e-7f)
                            && approx(empty_mean.data[0], 0.0f, 1e-7f)
                            && std::isfinite(S.data[0])
                            && std::isfinite(M.data[0]);

    return add_ok && mul_ok && reductions_ok;
}

bool test_week7_matmul_edge_shapes_correctness()
{
    {
        Tensor A({1, 64});
        Tensor B({64, 1});
        for (int i = 0; i < 64; ++i) {
            A.data[i] = static_cast<float>(i + 1) * 0.01f;
            B.data[i] = static_cast<float>(64 - i) * 0.02f;
        }

        Tensor C = A.matmul(B);
        float expected = 0.0f;
        for (int i = 0; i < 64; ++i) {
            expected += A.data[i] * B.data[i];
        }

        if (!(C.shape.size() == 2 && C.shape[0] == 1 && C.shape[1] == 1
              && approx(C.data[0], expected, 1e-4f))) {
            return false;
        }
    }

    {
        Tensor A({3, 5});
        Tensor B({5, 2});
        for (int i = 0; i < A.size(); ++i) {
            A.data[i] = static_cast<float>((i % 7) - 3) * 0.3f;
        }
        for (int i = 0; i < B.size(); ++i) {
            B.data[i] = static_cast<float>((i % 5) + 1) * 0.2f;
        }

        Tensor C = A.matmul(B);
        if (!(C.shape.size() == 2 && C.shape[0] == 3 && C.shape[1] == 2)) {
            return false;
        }

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 2; ++j) {
                float expected = 0.0f;
                for (int k = 0; k < 5; ++k) {
                    expected += A.data[i * 5 + k] * B.data[k * 2 + j];
                }
                if (!approx(C.data[i * 2 + j], expected, 1e-4f)) {
                    return false;
                }
            }
        }
    }

    return true;
}

bool test_week7_execution_order_backward_equivalence()
{
    Tensor ta({2, 2});
    Tensor tb({2, 2});
    for (int i = 0; i < ta.size(); ++i) {
        ta.data[i] = static_cast<float>(i + 1) * 0.25f;
        tb.data[i] = static_cast<float>(i + 2) * 0.1f;
    }

    Node* a1 = new LeafNode(ta);
    Node* b1 = new LeafNode(tb);
    Node* add1 = new AddNode(a1, b1);
    Node* mul1 = new MulNode(add1, b1);
    Node* loss1 = new SumNode(mul1);
    safe_backward(loss1);

    Tensor ga1 = a1->grad.clone();
    Tensor gb1 = b1->grad.clone();
    cleanup_graph(loss1, {});

    Node* a2 = new LeafNode(ta);
    Node* b2 = new LeafNode(tb);
    Node* add2 = new AddNode(a2, b2);
    Node* mul2 = new MulNode(add2, b2);
    Node* loss2 = new SumNode(mul2);

    std::vector<Node*> topo;
    build_execution_order(loss2, topo);
    const bool topo_ok = !topo.empty() && topo.back() == loss2;
    safe_backward_with_order(loss2, topo);

    bool grad_eq = topo_ok;
    for (int i = 0; i < ga1.size() && grad_eq; ++i) {
        if (!approx(a2->grad.data[i], ga1.data[i], 1e-6f)) {
            grad_eq = false;
        }
    }
    for (int i = 0; i < gb1.size() && grad_eq; ++i) {
        if (!approx(b2->grad.data[i], gb1.data[i], 1e-6f)) {
            grad_eq = false;
        }
    }

    cleanup_graph(loss2, {});
    return grad_eq;
}

bool test_week7_device_api_and_gpu_stub_fallback()
{
    Tensor t_cpu({2, 2}, Device::CPU);
    Tensor t_gpu({2, 2}, Device::GPU);

    const bool api_ok = t_cpu.is_cpu() && !t_cpu.is_gpu()
                     && t_gpu.is_cpu() && !t_gpu.is_gpu();

    const std::string gpu_name(device_name(Device::GPU));
    const bool name_ok = gpu_name.find("GPU") != std::string::npos;

    Tensor X({8, 2}, Device::GPU);
    Tensor Y({8, 1}, Device::GPU);
    for (int i = 0; i < 8; ++i) {
        const float a = static_cast<float>(i % 4);
        const float b = static_cast<float>(i / 4);
        X.data[i * 2 + 0] = a;
        X.data[i * 2 + 1] = b;
        Y.data[i] = 2.0f * a - 0.5f * b + 0.2f;
    }

    AutoModel model;
    const float before = model.evaluate_loss(X, Y);
    model.fit(X, Y, 25, 0.01f, 4);
    const float after = model.evaluate_loss(X, Y);

    return api_ok && name_ok && std::isfinite(before) && std::isfinite(after) && (after < before);
}

bool test_week7_training_speed_scaling()
{
#if defined(GOD_USE_OPENMP)
    const int max_threads = omp_get_max_threads();
    if (max_threads < 2) {
        std::cout << "[Week7] OpenMP max threads < 2, full training scaling skipped.\n";
        return true;
    }
#else
    const int max_threads = 1;
#endif

    Tensor X({128, 16});
    Tensor Y({128, 1});

    for (int i = 0; i < 128; ++i) {
        float y = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float x = static_cast<float>(((i * 17 + j * 11) % 23) - 11) * 0.05f;
            X.data[i * 16 + j] = x;
            y += x * (0.02f * static_cast<float>(j + 1));
        }
        Y.data[i] = y + 0.3f;
    }

#if defined(GOD_USE_OPENMP)
    omp_set_num_threads(1);
#endif
    AutoModel model_single;
    auto t0 = Clock::now();
    model_single.fit(X, Y, 30, 0.01f, 16);
    auto t1 = Clock::now();

#if defined(GOD_USE_OPENMP)
    omp_set_num_threads(max_threads);
#endif
    AutoModel model_multi;
    auto t2 = Clock::now();
    model_multi.fit(X, Y, 30, 0.01f, 16);
    auto t3 = Clock::now();

    const double time_single =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double time_multi =
        std::chrono::duration<double, std::milli>(t3 - t2).count();

    std::cout << "[Week7] Training scaling: " << time_single
              << " vs " << time_multi << "\n";

    if (time_single <= 0.0 || time_multi <= 0.0) {
        return false;
    }

#if defined(GOD_USE_OPENMP)
    return time_multi < time_single * 0.9;
#else
    return true;
#endif
}

bool test_week7_large_tensor_stability()
{
    Tensor A({1024, 1024});
    Tensor B({1024, 1024});

    for (int i = 0; i < A.size(); ++i) {
        A.data[i] = static_cast<float>((i % 31) - 15) * 0.01f;
        B.data[i] = static_cast<float>((i % 37) - 18) * 0.01f;
    }

    auto t0 = Clock::now();
    Tensor C;
    for (int i = 0; i < 10; ++i) {
        C = A.matmul(B);
        A = C;
    }
    auto t1 = Clock::now();

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[Week7] Large tensor stress elapsed: " << elapsed_ms << " ms\n";

    return all_finite(C);
}

float run_train_for_determinism(const Tensor& X, const Tensor& Y, int threads)
{
#if defined(GOD_USE_OPENMP)
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif

    std::srand(12345);
    AutoModel model;
    model.fit(X, Y, 30, 0.01f, 8);
    return model.evaluate_loss(X, Y);
}

bool test_week7_training_determinism()
{
    Tensor X({32, 4});
    Tensor Y({32, 1});

    for (int i = 0; i < 32; ++i) {
        const float x0 = static_cast<float>(i % 8) * 0.1f;
        const float x1 = static_cast<float>(i / 8) * 0.2f;
        const float x2 = static_cast<float>((i % 5) - 2) * 0.3f;
        const float x3 = static_cast<float>((i % 3) - 1) * 0.4f;

        X.data[i * 4 + 0] = x0;
        X.data[i * 4 + 1] = x1;
        X.data[i * 4 + 2] = x2;
        X.data[i * 4 + 3] = x3;
        Y.data[i] = 0.6f * x0 - 0.2f * x1 + 0.15f * x2 + 0.1f * x3 + 0.05f;
    }

#if defined(GOD_USE_OPENMP)
    const int threads = std::max(1, omp_get_max_threads());
#else
    const int threads = 1;
#endif

    const float loss1 = run_train_for_determinism(X, Y, threads);
    const float loss2 = run_train_for_determinism(X, Y, threads);
    const float loss3 = run_train_for_determinism(X, Y, threads);

    std::cout << "[Week7] Determinism losses: "
              << loss1 << ", " << loss2 << ", " << loss3 << "\n";

    if (!std::isfinite(loss1) || !std::isfinite(loss2) || !std::isfinite(loss3)) {
        return false;
    }

    return approx(loss1, loss2, 1e-3f) && approx(loss2, loss3, 1e-3f);
}

} // namespace

int main()
{
    std::cout << "=== Week 7 Performance Scaling Tests ===\n";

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

    run("test_week7_speed_openmp_scaling", test_week7_speed_openmp_scaling);
    run("test_week7_training_correctness_no_nan", test_week7_training_correctness_no_nan);
    run("test_week7_tensor_parallel_add_mul_sum_mean_edges", test_week7_tensor_parallel_add_mul_sum_mean_edges);
    run("test_week7_matmul_edge_shapes_correctness", test_week7_matmul_edge_shapes_correctness);
    run("test_week7_execution_order_backward_equivalence", test_week7_execution_order_backward_equivalence);
    run("test_week7_device_api_and_gpu_stub_fallback", test_week7_device_api_and_gpu_stub_fallback);
    run("test_week7_training_speed_scaling", test_week7_training_speed_scaling);
    run("test_week7_large_tensor_stability", test_week7_large_tensor_stability);
    run("test_week7_training_determinism", test_week7_training_determinism);

    std::cout << "\nSummary: " << passed << "/" << total << " checks passed.\n";
    return (passed == total) ? 0 : 1;
}

