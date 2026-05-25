#include "device.h"

const char* device_name(Device device)
{
    switch (device) {
        case Device::CPU:
            return "CPU";
        case Device::GPU:
            // Week 7 keeps GPU as a CPU fallback stub.
            return "GPU(stub->CPU)";
        default:
            return "Unknown";
    }
}
