#pragma once

#include "data_analyzer.h"

#include <string>

class ModelSelector {
public:
    static std::string select_model(const DataInfo& info);
};
