#include "config_loader.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

std::string trim(const std::string& s)
{
    size_t begin = 0;
    while (begin < s.size() && std::isspace(static_cast<unsigned char>(s[begin]))) {
        ++begin;
    }

    size_t end = s.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }

    return s.substr(begin, end - begin);
}

} // namespace

Config load_config(const std::string& filename)
{
    Config cfg;
    cfg.model = "transformer";
    cfg.dataset = "dummy";
    cfg.epochs = 20;
    cfg.learning_rate = 0.01f;

    std::ifstream in(filename);
    if (!in) {
        return cfg;
    }

    std::string line;
    while (std::getline(in, line)) {
        std::string cleaned = trim(line);
        if (cleaned.empty() || cleaned[0] == '#') {
            continue;
        }

        const size_t colon = cleaned.find(':');
        if (colon == std::string::npos) {
            continue;
        }

        std::string key = trim(cleaned.substr(0, colon));
        std::string value = trim(cleaned.substr(colon + 1));

        if (key == "model") {
            cfg.model = value;
        } else if (key == "dataset") {
            cfg.dataset = value;
        } else if (key == "epochs") {
            cfg.epochs = std::stoi(value);
        } else if (key == "learning_rate") {
            cfg.learning_rate = std::stof(value);
        }
    }

    return cfg;
}

void merge_cli_overrides(const CLIOptions& cli, Config& cfg)
{
    if (cli.model_set) {
        cfg.model = cli.model;
    }
    if (cli.dataset_set) {
        cfg.dataset = cli.dataset;
    }
    if (cli.epochs_set) {
        cfg.epochs = cli.epochs;
    }
    if (cli.lr_set) {
        cfg.learning_rate = cli.lr;
    }
}
