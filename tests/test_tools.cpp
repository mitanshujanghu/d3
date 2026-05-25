#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "autodiff/node.h"
#include "tools/cli.h"
#include "tools/config_loader.h"
#include "tools/graph_exporter.h"
#include "tools/plotter.h"

namespace {

std::filesystem::path get_temp_path()
{
    std::error_code ec;
    std::filesystem::path p = std::filesystem::temp_directory_path(ec);
    if (ec || p.empty()) {
        return std::filesystem::current_path();
    }
    return p;
}

void safe_remove_file(const std::filesystem::path& p)
{
    std::error_code ec;
    std::filesystem::remove(p, ec);
    (void)ec;
}

bool test_graph_export()
{
    namespace fs = std::filesystem;
    const fs::path out_path = get_temp_path() / "god_engine_graph_test.dot";

    Node* a = new LeafNode(Tensor({1}));
    Node* b = new LeafNode(Tensor({1}));
    a->value.data[0] = 1.0f;
    b->value.data[0] = 2.0f;

    Node* c = new AddNode(a, b);
    Node* loss = new SumNode(c);

    const bool exported = GraphExporter::export_to_dot(loss, out_path.string());

    std::ifstream in(out_path.string());
    std::string content;
    if (in) {
        content.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

    std::error_code ec;
    const bool exists = fs::exists(out_path, ec) && !ec;
    const bool looks_dot = content.find("digraph G") != std::string::npos;
    const bool has_edges = content.find("->") != std::string::npos;
    const bool non_empty_graph = content.size() > 32;

    cleanup_graph(loss, {});
    safe_remove_file(out_path);

    return exported && exists && looks_dot && has_edges && non_empty_graph;
}

bool test_plot_csv_export()
{
    namespace fs = std::filesystem;
    const fs::path out_path = get_temp_path() / "god_engine_loss_curve.csv";

    const std::vector<float> losses = {1.0f, 0.7f, 0.5f, 0.25f};
    const bool saved = Plotter::save_loss_curve(losses, out_path.string());

    std::ifstream in(out_path.string());
    std::string header;
    std::string first_data_row;
    std::getline(in, header);
    std::getline(in, first_data_row);

    int line_count = 0;
    std::string line;
    in.clear();
    in.seekg(0);
    while (std::getline(in, line)) {
        ++line_count;
    }

    std::error_code ec;
    const bool exists = fs::exists(out_path, ec) && !ec;
    const bool valid_header = (header == "epoch,loss");
    const size_t comma_pos = first_data_row.find(',');
    bool valid_first_row = false;
    if (comma_pos != std::string::npos) {
        const std::string epoch_str = first_data_row.substr(0, comma_pos);
        const std::string loss_str = first_data_row.substr(comma_pos + 1);
        const bool epoch_ok = (epoch_str == "0") || (epoch_str == "1");
        bool loss_ok = false;
        std::stringstream ss(loss_str);
        float parsed_loss = 0.0f;
        ss >> parsed_loss;
        if (!ss.fail() && ss.eof()) {
            loss_ok = parsed_loss > 0.999f && parsed_loss < 1.001f;
        }
        valid_first_row = epoch_ok && loss_ok;
    }
    const bool valid_line_count = line_count == static_cast<int>(losses.size()) + 1;

    safe_remove_file(out_path);
    return saved && exists && valid_header && valid_first_row && valid_line_count;
}

bool test_cli_parser()
{
    char arg0[] = "train";
    char arg1[] = "--model";
    char arg2[] = "transformer";
    char arg3[] = "--dataset";
    char arg4[] = "dummy";
    char arg5[] = "--epochs";
    char arg6[] = "10";
    char arg7[] = "--lr";
    char arg8[] = "0.001";

    char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8};
    const int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));

    const CLIOptions cli = parse_cli(argc, argv);

    return cli.model == "transformer"
        && cli.dataset == "dummy"
        && cli.epochs == 10
        && cli.lr > 0.0009f
        && cli.lr < 0.0011f;
}

bool test_config_loader()
{
    const Config cfg = load_config("config/default.yaml");
    return cfg.model == "transformer"
        && cfg.dataset == "dummy"
        && cfg.epochs == 20
        && cfg.learning_rate > 0.009f
        && cfg.learning_rate < 0.011f;
}

bool test_cli_defaults()
{
    char arg0[] = "train";
    char* argv[] = {arg0};
    const int argc = 1;

    const CLIOptions cli = parse_cli(argc, argv);

    Config effective = load_config(cli.config_path);
    merge_cli_overrides(cli, effective);

    return cli.config_path == "config/default.yaml"
        && !cli.model_set
        && !cli.dataset_set
        && !cli.epochs_set
        && !cli.lr_set
        && !effective.model.empty()
        && !effective.dataset.empty()
        && effective.epochs > 0
        && effective.learning_rate > 0.0f;
}

bool test_config_missing_file()
{
    const Config cfg = load_config("non_existing.yaml");
    return !cfg.model.empty()
        && !cfg.dataset.empty()
        && cfg.epochs > 0
        && cfg.learning_rate > 0.0f;
}

bool test_cli_overrides_config()
{
    const Config base = load_config("config/default.yaml");
    Config merged = base;

    char arg0[] = "train";
    char arg1[] = "--epochs";
    char arg2[] = "5";
    char arg3[] = "--lr";
    char arg4[] = "0.02";

    char* argv[] = {arg0, arg1, arg2, arg3, arg4};
    const int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
    const CLIOptions cli = parse_cli(argc, argv);

    merge_cli_overrides(cli, merged);

    return merged.epochs == 5
        && merged.learning_rate > 0.019f
        && merged.learning_rate < 0.021f
        && merged.model == base.model
        && merged.dataset == base.dataset;
}

} // namespace

int main()
{
    int passed = 0;
    int total = 0;

    auto run = [&](const char* name, bool (*fn)()) {
        ++total;
        bool ok = false;
        try {
            ok = fn();
        } catch (const std::exception& ex) {
            std::cout << "[FAIL] " << name << " (exception: " << ex.what() << ")\n";
            return;
        } catch (...) {
            std::cout << "[FAIL] " << name << " (unknown exception)\n";
            return;
        }
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
        if (ok) {
            ++passed;
        }
    };

    run("test_graph_export", test_graph_export);
    run("test_plot_csv_export", test_plot_csv_export);
    run("test_cli_parser", test_cli_parser);
    run("test_config_loader", test_config_loader);
    run("test_cli_defaults", test_cli_defaults);
    run("test_config_missing_file", test_config_missing_file);
    run("test_cli_overrides_config", test_cli_overrides_config);

    std::cout << "[Tools] Passed " << passed << " / " << total << " tests.\n";
    return (passed == total) ? 0 : 1;
}
