#include "tensor_pool.h"
#include <cstdlib>

std::unordered_map<size_t, std::vector<float*>> TensorPool::pool;
std::mutex TensorPool::pool_mutex;

namespace {
constexpr size_t kMaxCachedBlocksPerBucket = 64;
constexpr size_t kMaxCachedFloats = 4 * 1024 * 1024; // ~16MB
size_t g_cached_floats = 0;
}

size_t TensorPool::round_bucket_size(size_t size) {
    constexpr size_t kBucketGranularity = 64;
    if (size == 0) {
        return 0;
    }

    const size_t rem = size % kBucketGranularity;
    if (rem == 0) {
        return size;
    }
    return size + (kBucketGranularity - rem);
}

float* TensorPool::allocate(size_t size) {
    if (size == 0) {
        return nullptr;
    }

    const size_t bucket_size = round_bucket_size(size);
    std::lock_guard<std::mutex> lock(pool_mutex);

    auto& bucket = pool[bucket_size];

    if (!bucket.empty()) {
        float* ptr = bucket.back();
        bucket.pop_back();
        if (g_cached_floats >= bucket_size) {
            g_cached_floats -= bucket_size;
        } else {
            g_cached_floats = 0;
        }
        return ptr;
    }

    return new float[bucket_size];
}

void TensorPool::deallocate(float* ptr, size_t size) {
    if (!ptr || size == 0) {
        return;
    }

    const size_t bucket_size = round_bucket_size(size);
    std::lock_guard<std::mutex> lock(pool_mutex);

    auto& bucket = pool[bucket_size];
    const bool bucket_full = bucket.size() >= kMaxCachedBlocksPerBucket;
    const bool cache_full = (g_cached_floats + bucket_size) > kMaxCachedFloats;

    if (bucket_full || cache_full) {
        delete[] ptr;
        return;
    }

    bucket.push_back(ptr);
    g_cached_floats += bucket_size;
}

void TensorPool::clear() {
    std::lock_guard<std::mutex> lock(pool_mutex);

    for (auto& pair : pool) {
        for (float* ptr : pair.second) {
            delete[] ptr;
        }
    }
    pool.clear();
    g_cached_floats = 0;
}
