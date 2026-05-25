#pragma once

#include <chrono>

class Timer {
private:
    std::chrono::high_resolution_clock::time_point start;

public:
    void tic() {
        start = std::chrono::high_resolution_clock::now();
    }

    double toc() {
        const auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
};

class ScopedTimer {
private:
    std::chrono::high_resolution_clock::time_point start_time;

public:
    ScopedTimer()
        : start_time(std::chrono::high_resolution_clock::now()) {}

    double elapsed_ms() const {
        const auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_time).count();
    }
};
