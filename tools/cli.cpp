#include "cli.h"
#include <string>

#include <iostream>

CLIOptions parse_cli(int argc, char** argv)
{
    CLIOptions out;
    out.model = "";
    out.dataset = "";
    out.epochs = 0;
    out.lr = 0.0f;
    out.config_path = "config/default.yaml";
    out.help = false;
    out.model_set = false;
    out.dataset_set = false;
    out.epochs_set = false;
    out.lr_set = false;
    out.config_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            out.help = true;
            continue;
        }

        if (arg == "--model" && i + 1 < argc) {
            out.model = argv[++i];
            out.model_set = true;
            continue;
        }

        if (arg == "--dataset" && i + 1 < argc) {
            out.dataset = argv[++i];
            out.dataset_set = true;
            continue;
        }

        if (arg == "--epochs" && i + 1 < argc) {
            out.epochs = std::stoi(argv[++i]);
            out.epochs_set = true;
            continue;
        }

        if (arg == "--lr" && i + 1 < argc) {
            out.lr = std::stof(argv[++i]);
            out.lr_set = true;
            continue;
        }

        if ((arg == "--config" || arg == "-c") && i + 1 < argc) {
            out.config_path = argv[++i];
            out.config_set = true;
            continue;
        }
    }

    return out;
}

void print_cli_help()
{
    std::cout << "Usage: train [options]\n";
    std::cout << "  --model <name>       Model type (transformer, ann)\n";
    std::cout << "  --dataset <value>    Dataset path (CSV) or dummy\n";
    std::cout << "  --epochs <n>         Number of epochs\n";
    std::cout << "  --lr <value>         Learning rate\n";
    std::cout << "  --config <path>      YAML config path\n";
    std::cout << "  --help               Show this message\n";
}
