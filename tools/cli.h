#pragma once

#include <string>

struct CLIOptions {
    std::string model;
    std::string dataset;
    int epochs;
    float lr;
    std::string config_path;
    bool help;

    bool model_set;
    bool dataset_set;
    bool epochs_set;
    bool lr_set;
    bool config_set;
};

CLIOptions parse_cli(int argc, char** argv);
void print_cli_help();
