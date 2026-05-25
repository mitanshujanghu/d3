#pragma once

#include "cli.h"

#include <string>

struct Config {
    std::string model;
    std::string dataset;
    int epochs;
    float learning_rate;
};

Config load_config(const std::string& filename);
void merge_cli_overrides(const CLIOptions& cli, Config& cfg);
