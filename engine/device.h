#pragma once

enum class Device {
    CPU,
    GPU
};

const char* device_name(Device device);
