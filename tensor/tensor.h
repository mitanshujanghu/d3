#pragma once
#include <vector>
#include <iostream>
#include "../engine/device.h"

class Tensor {
public:
    float* data;
    std::vector<int> shape;
    Device device;

private:
    int total_size;   // Week 4 optimization: cached size

public:
    // Constructors
    Tensor();
    Tensor(const std::vector<int>& shape, Device device = Device::CPU);

    // Rule of 5
    Tensor(const Tensor& other);            
    Tensor& operator=(const Tensor& other); 
    Tensor(Tensor&& other) noexcept;        
    Tensor& operator=(Tensor&& other) noexcept; 
    ~Tensor();

    int size() const;   // now O(1)

    Tensor clone() const;

    Tensor add(const Tensor& other) const;
    Tensor mul(const Tensor& other) const;
    Tensor matmul(const Tensor& other) const;

    Tensor sum() const;
    Tensor mean() const;

    bool is_cpu() const;
    bool is_gpu() const;

    void print() const;
};
