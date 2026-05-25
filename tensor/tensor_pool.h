#pragma once
#include <unordered_map>
#include <vector>
#include <cstddef>
#include <mutex>

class TensorPool {
public:
    static float* allocate(size_t size);
    static void deallocate(float* ptr, size_t size);
    static void clear();

private:
    static std::unordered_map<size_t, std::vector<float*>> pool;
    static std::mutex pool_mutex;

    static size_t round_bucket_size(size_t size);
};
