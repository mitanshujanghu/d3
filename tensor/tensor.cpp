#include "tensor.h"
#include "tensor_pool.h"
#include <cassert>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <vector>
#include <iostream>

#if defined(__AVX__) || defined(__AVX2__)
#include <immintrin.h>
#endif

//
// ============================================================
// CONSTRUCTORS
// ============================================================
//

Tensor::Tensor()
    : data(nullptr), shape(), device(Device::CPU), total_size(0) {}

Tensor::Tensor(const std::vector<int>& shape, Device device)
    : data(nullptr), shape(shape), device(device), total_size(1)
{
    if (this->device == Device::GPU) {
        // Week 7 GPU path is intentionally a CPU fallback stub.
        this->device = Device::CPU;
    }

    for (int d : shape)
        total_size *= d;

    data = TensorPool::allocate(static_cast<std::size_t>(total_size));

    if (data && total_size > 0)
        std::memset(data, 0, total_size * sizeof(float));
}

//
// ============================================================
// COPY CONSTRUCTOR
// ============================================================
//

Tensor::Tensor(const Tensor& other)
    : data(nullptr),
      shape(other.shape),
    device(other.device),
      total_size(other.total_size)
{
    if (total_size > 0 && other.data != nullptr) {
        data = TensorPool::allocate(static_cast<std::size_t>(total_size));
        std::memcpy(data, other.data, total_size * sizeof(float));
    }
}

//
// ============================================================
// COPY ASSIGNMENT
// ============================================================
//

Tensor& Tensor::operator=(const Tensor& other)
{
    if (this == &other)
        return *this;

    TensorPool::deallocate(data, static_cast<std::size_t>(total_size));

    shape = other.shape;
    device = other.device;
    total_size = other.total_size;

    if (total_size > 0 && other.data != nullptr) {
        data = TensorPool::allocate(static_cast<std::size_t>(total_size));
        std::memcpy(data, other.data, total_size * sizeof(float));
    } else {
        data = nullptr;
    }

    return *this;
}

//
// ============================================================
// MOVE CONSTRUCTOR
// ============================================================
//

Tensor::Tensor(Tensor&& other) noexcept
    : data(other.data),
      shape(std::move(other.shape)),
            device(other.device),
      total_size(other.total_size)
{
    other.data = nullptr;
    other.total_size = 0;
        other.device = Device::CPU;
    other.shape.clear();
}

//
// ============================================================
// MOVE ASSIGNMENT
// ============================================================
//

Tensor& Tensor::operator=(Tensor&& other) noexcept
{
    if (this == &other)
        return *this;

    TensorPool::deallocate(data, static_cast<std::size_t>(total_size));

    data = other.data;
    shape = std::move(other.shape);
    device = other.device;
    total_size = other.total_size;

    other.data = nullptr;
    other.total_size = 0;
    other.device = Device::CPU;
    other.shape.clear();

    return *this;
}

//
// ============================================================
// DESTRUCTOR
// ============================================================
//

Tensor::~Tensor()
{
    TensorPool::deallocate(data, static_cast<std::size_t>(total_size));
}

//
// ============================================================
// UTILITIES
// ============================================================
//

int Tensor::size() const {
    return total_size;
}

Tensor Tensor::clone() const {
    return Tensor(*this);
}

namespace {

int read_tile_from_env(const char* name, int fallback)
{
    const char* raw = nullptr;
#ifdef _MSC_VER
    char* allocated = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&allocated, &len, name) != 0 || allocated == nullptr) {
        return fallback;
    }
    raw = allocated;
#else
    raw = std::getenv(name);
    if (!raw) {
        return fallback;
    }
#endif

    const long parsed = std::strtol(raw, nullptr, 10);
#ifdef _MSC_VER
    free(allocated);
#endif
    if (parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
        return fallback;
    }
    return static_cast<int>(parsed);
}

void add_contiguous(const float* a, const float* b, float* out, int n)
{
#if defined(GOD_USE_OPENMP)
    if (n >= 32768) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            out[i] = a[i] + b[i];
        }
        return;
    }
#endif

    int i = 0;
#if defined(__AVX__) || defined(__AVX2__)
    constexpr int kWidth = 8;
    for (; i + kWidth <= n; i += kWidth) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void mul_contiguous(const float* a, const float* b, float* out, int n)
{
#if defined(GOD_USE_OPENMP)
    if (n >= 32768) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            out[i] = a[i] * b[i];
        }
        return;
    }
#endif

    int i = 0;
#if defined(__AVX__) || defined(__AVX2__)
    constexpr int kWidth = 8;
    for (; i + kWidth <= n; i += kWidth) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(va, vb));
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

void mul_scalar_contiguous(const float* a, float scalar, float* out, int n)
{
#if defined(GOD_USE_OPENMP)
    if (n >= 32768) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            out[i] = a[i] * scalar;
        }
        return;
    }
#endif

    int i = 0;
#if defined(__AVX__) || defined(__AVX2__)
    constexpr int kWidth = 8;
    const __m256 vs = _mm256_set1_ps(scalar);
    for (; i + kWidth <= n; i += kWidth) {
        const __m256 va = _mm256_loadu_ps(a + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(va, vs));
    }
#endif
    for (; i < n; ++i) {
        out[i] = a[i] * scalar;
    }
}

} // namespace

//
// ============================================================
// ADD (Full Broadcasting)
// ============================================================
//
Tensor Tensor::add(const Tensor& other) const
{
    if (shape == other.shape) {
        Tensor out(shape, device);
        add_contiguous(data, other.data, out.data, total_size);
        return out;
    }

    // Determine output shape (assume same rank)
    std::vector<int> out_shape = shape;

    Tensor out(out_shape, device);

    int out_size = out.size();

    auto compute_index = [](const std::vector<int>& shape,
                            const std::vector<int>& out_shape,
                            int flat_index)
    {
        std::vector<int> coords(out_shape.size());
        int temp = flat_index;

        for (int i = (int)out_shape.size() - 1; i >= 0; --i) {
            coords[i] = temp % out_shape[i];
            temp /= out_shape[i];
        }

        int index = 0;
        int stride = 1;

        for (int i = (int)shape.size() - 1,
                 j = (int)out_shape.size() - 1;
             i >= 0; --i, --j)
        {
            int dim = (shape[i] == 1) ? 0 : coords[j];
            index += dim * stride;
            stride *= shape[i];
        }

        return index;
    };

    const bool parallel = out_size >= 32768;
#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if(parallel)
#endif
    for (int i = 0; i < out_size; ++i)
    {
        int idx_a = compute_index(shape, out_shape, i);
        int idx_b = compute_index(other.shape, out_shape, i);

        out.data[i] = data[idx_a] + other.data[idx_b];
    }

    return out;
}
//
// ============================================================
// MUL (Full Broadcasting)
// ============================================================
//

Tensor Tensor::mul(const Tensor& other) const
{
    // Same shape
    if (shape == other.shape) {
        Tensor out(shape, device);
        mul_contiguous(data, other.data, out.data, total_size);
        return out;
    }

    // Scalar
    if (other.total_size == 1) {
        Tensor out(shape, device);
        float scalar = other.data[0];
        mul_scalar_contiguous(data, scalar, out.data, total_size);
        return out;
    }

    if (total_size == 1) {
        Tensor out(other.shape, other.device);
        float scalar = data[0];
        mul_scalar_contiguous(other.data, scalar, out.data, other.total_size);
        return out;
    }

    // (batch, features) * (features)
    if (shape.size() == 2 &&
        other.shape.size() == 1 &&
        shape[1] == other.shape[0]) {

        int batch = shape[0];
        int features = shape[1];

        Tensor out(shape, device);

    #if defined(GOD_USE_OPENMP)
    #pragma omp parallel for schedule(static) if((static_cast<long long>(batch) * features) >= 32768)
    #endif
        for (int i = 0; i < batch; ++i)
            for (int j = 0; j < features; ++j)
                out.data[i * features + j] =
                    data[i * features + j] * other.data[j];

        return out;
    }

    // (batch, features) * (1, features)
    if (shape.size() == 2 &&
        other.shape.size() == 2 &&
        other.shape[0] == 1 &&
        shape[1] == other.shape[1]) {

        int batch = shape[0];
        int features = shape[1];

        Tensor out(shape, device);

    #if defined(GOD_USE_OPENMP)
    #pragma omp parallel for schedule(static) if((static_cast<long long>(batch) * features) >= 32768)
    #endif
        for (int i = 0; i < batch; ++i)
            for (int j = 0; j < features; ++j)
                out.data[i * features + j] =
                    data[i * features + j] * other.data[j];

        return out;
    }

    // Generic broadcasting fallback (NumPy-style, right-aligned dims).
    const int rank_a = static_cast<int>(shape.size());
    const int rank_b = static_cast<int>(other.shape.size());
    const int out_rank = std::max(rank_a, rank_b);

    std::vector<int> out_shape(out_rank, 1);
    for (int i = 0; i < out_rank; ++i) {
        const int a_dim_idx = rank_a - out_rank + i;
        const int b_dim_idx = rank_b - out_rank + i;

        const int a_dim = (a_dim_idx >= 0) ? shape[a_dim_idx] : 1;
        const int b_dim = (b_dim_idx >= 0) ? other.shape[b_dim_idx] : 1;

        assert((a_dim == b_dim || a_dim == 1 || b_dim == 1) && "Unsupported broadcasting shape in mul()");
        out_shape[i] = std::max(a_dim, b_dim);
    }

    auto compute_index = [](const std::vector<int>& in_shape,
                            const std::vector<int>& target_shape,
                            int flat_index)
    {
        const int in_rank = static_cast<int>(in_shape.size());
        const int out_rank_local = static_cast<int>(target_shape.size());

        std::vector<int> coords(out_rank_local, 0);
        int tmp = flat_index;
        for (int i = out_rank_local - 1; i >= 0; --i) {
            coords[i] = tmp % target_shape[i];
            tmp /= target_shape[i];
        }

        int index = 0;
        int stride = 1;
        for (int i = in_rank - 1; i >= 0; --i) {
            const int out_i = out_rank_local - in_rank + i;
            const int dim = (in_shape[i] == 1) ? 0 : coords[out_i];
            index += dim * stride;
            stride *= in_shape[i];
        }

        return index;
    };

    Tensor out(out_shape, device);
    const int out_size = out.size();

#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if(out_size >= 32768)
#endif
    for (int i = 0; i < out_size; ++i) {
        const int ia = compute_index(shape, out_shape, i);
        const int ib = compute_index(other.shape, out_shape, i);
        out.data[i] = data[ia] * other.data[ib];
    }

    return out;
}

//
// ============================================================
// MATMUL
// ============================================================
//

Tensor Tensor::matmul(const Tensor& other) const
{
    assert(shape.size() == 2 && other.shape.size() == 2);
    assert(shape[1] == other.shape[0]);

    int m = shape[0];
    int n = shape[1];
    int p = other.shape[1];

    Tensor out({m, p}, device);

    float* A = data;
    float* B = other.data;
    float* C = out.data;

    const int tile_i = read_tile_from_env("GOD_MATMUL_TILE_I", 64);
    const int tile_k = read_tile_from_env("GOD_MATMUL_TILE_K", 32);
    const int tile_j = read_tile_from_env("GOD_MATMUL_TILE_J", 64);

    const int num_ii = (m + tile_i - 1) / tile_i;
    const int num_jj = (p + tile_j - 1) / tile_j;

#if defined(GOD_USE_OPENMP)
#if defined(_MSC_VER)
#pragma omp parallel for schedule(static) if((static_cast<long long>(m) * n * p) >= 262144)
#else
#pragma omp parallel for collapse(2) schedule(static) if((static_cast<long long>(m) * n * p) >= 262144)
#endif
#endif
    for (int bii = 0; bii < num_ii; ++bii) {
        for (int bjj = 0; bjj < num_jj; ++bjj) {
            const int ii = bii * tile_i;
            const int jj = bjj * tile_j;
            const int i_end = std::min(ii + tile_i, m);
            const int j_end = std::min(jj + tile_j, p);

            for (int kk = 0; kk < n; kk += tile_k) {
                int k_end = std::min(kk + tile_k, n);

                for (int i = ii; i < i_end; ++i) {
                    int j = jj;
#if defined(__AVX__) || defined(__AVX2__)
                    for (; j + 8 <= j_end; j += 8) {
                        float* cptr = C + i * p + j;
                        __m256 acc = _mm256_loadu_ps(cptr);

                        for (int k = kk; k < k_end; ++k) {
                            const __m256 a = _mm256_set1_ps(A[i * n + k]);
                            const __m256 b = _mm256_loadu_ps(B + k * p + j);
#if defined(__FMA__)
                            acc = _mm256_fmadd_ps(a, b, acc);
#else
                            acc = _mm256_add_ps(acc, _mm256_mul_ps(a, b));
#endif
                        }

                        _mm256_storeu_ps(cptr, acc);
                    }
#endif
                    for (; j < j_end; ++j) {
                        float sum = C[i * p + j];
                        for (int k = kk; k < k_end; ++k) {
                            sum += A[i * n + k] * B[k * p + j];
                        }
                        C[i * p + j] = sum;
                    }
                }
            }
        }
    }

    return out;
}

Tensor Tensor::sum() const
{
    Tensor out({1}, device);
    float accum = 0.0f;

#if defined(GOD_USE_OPENMP)
#pragma omp parallel for reduction(+:accum) schedule(static) if(total_size >= 32768)
#endif
    for (int i = 0; i < total_size; ++i) {
        accum += data[i];
    }

    out.data[0] = accum;
    return out;
}

Tensor Tensor::mean() const
{
    Tensor out({1}, device);
    if (total_size <= 0) {
        out.data[0] = 0.0f;
        return out;
    }

    float accum = 0.0f;
#if defined(GOD_USE_OPENMP)
#pragma omp parallel for reduction(+:accum) schedule(static) if(total_size >= 32768)
#endif
    for (int i = 0; i < total_size; ++i) {
        accum += data[i];
    }

    out.data[0] = accum / static_cast<float>(total_size);
    return out;
}

bool Tensor::is_cpu() const
{
    return device == Device::CPU;
}

bool Tensor::is_gpu() const
{
    return device == Device::GPU;
}

//
// ============================================================
// PRINT
// ============================================================
//

void Tensor::print() const
{
    for (int i = 0; i < total_size; ++i)
        std::cout << data[i] << " ";
    std::cout << std::endl;
}