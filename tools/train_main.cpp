#include "cli.h"
#include "config_loader.h"
#include "graph_exporter.h"
#include "plotter.h"

#include "../autodiff/node.h"
#include "../engine/sequential.h"
#include "../layers/dense.h"
#include "../layers/dense_relu.h"
#include "../layers/transformer_block.h"
#include "../trainer/loss.h"
#include "../trainer/trainer.h"
#include "../utils/dataset_loader.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

Dataset make_dummy_dataset(const std::string& model_name)
{
    Dataset ds;

    if (model_name == "transformer") {
        const int batch = 32;
        const int seq = 4;
        const int d_model = 16;

        ds.X = Tensor({batch, seq, d_model});
        ds.Y = Tensor({batch, seq, d_model});

        for (int i = 0; i < ds.X.size(); ++i) {
            ds.X.data[i] = static_cast<float>(((i * 11 + 7) % 37) - 18) * 0.04f;
            ds.Y.data[i] = ds.X.data[i];
        }

        return ds;
    }

    const int samples = 128;
    const int features = 8;
    ds.X = Tensor({samples, features});
    ds.Y = Tensor({samples, 1});

    for (int i = 0; i < samples; ++i) {
        float target = 0.0f;
        for (int j = 0; j < features; ++j) {
            const float v = static_cast<float>((i * 3 + j * 5) % 29) * 0.03f;
            ds.X.data[i * features + j] = v;
            target += (0.1f + 0.02f * static_cast<float>(j)) * v;
        }
        ds.Y.data[i] = target;
    }

    return ds;
}

Dataset load_dataset_from_option(const std::string& dataset_opt,
                                 const std::string& model_name)
{
    if (dataset_opt == "dummy") {
        return make_dummy_dataset(model_name);
    }

    Dataset ds;
    CSVLoader loader(dataset_opt, true);
    if (!loader.load(ds)) {
        throw std::runtime_error("Failed to load dataset: " + dataset_opt);
    }
    return ds;
}

Sequential build_model_from_name(const std::string& model_name, const Tensor& X)
{
    Sequential model;

    if (model_name == "transformer") {
        const int d_model = (X.shape.size() >= 3) ? X.shape[2] : 16;
        model.add(new TransformerBlock(d_model, 4));
        return model;
    }

    if (model_name == "ann") {
        const int in_features = (X.shape.size() >= 2) ? X.shape[1] : 8;
        model.add(new DenseReLU(in_features, 16));
        model.add(new Dense(16, 1));
        return model;
    }

    throw std::runtime_error("Unsupported model type: " + model_name);
}

float evaluate_mse(Model& model, const Tensor& X, const Tensor& Y)
{
    Node* x = new LeafNode(X);
    Node* y = new LeafNode(Y);
    Node* pred = model.forward(x);

    MSELoss mse;
    Node* loss = mse.forward(pred, y);
    const float value = loss->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(loss, params);

    return value;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        CLIOptions cli = parse_cli(argc, argv);
        if (cli.help) {
            print_cli_help();
            return 0;
        }

        Config cfg = load_config(cli.config_path);
        merge_cli_overrides(cli, cfg);

        Dataset ds = load_dataset_from_option(cfg.dataset, cfg.model);
        Sequential model = build_model_from_name(cfg.model, ds.X);

        Trainer trainer;
        trainer.set_static_graph_mode(true);
        trainer.train(model, ds.X, ds.Y, cfg.epochs, cfg.learning_rate, 8);

        const bool curve_ok = Plotter::save_loss_curve(trainer.get_loss_history(), "loss_curve.csv");

        Node* x = new LeafNode(ds.X);
        Node* pred = model.forward(x);
        const bool graph_ok = GraphExporter::export_to_dot(pred, "graph.dot");

        std::vector<Node*> params;
        model.parameters(params);
        cleanup_graph(pred, params);

        const float final_loss = evaluate_mse(model, ds.X, ds.Y);

        std::cout << "Model: " << cfg.model << "\n";
        std::cout << "Dataset: " << cfg.dataset << "\n";
        std::cout << "Epochs: " << cfg.epochs << "\n";
        std::cout << "Learning rate: " << cfg.learning_rate << "\n";
        std::cout << "Final MSE: " << final_loss << "\n";
        std::cout << "Loss CSV: " << (curve_ok ? "loss_curve.csv" : "FAILED") << "\n";
        std::cout << "Graph DOT: " << (graph_ok ? "graph.dot" : "FAILED") << "\n";

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "train failed: " << ex.what() << "\n";
        return 1;
    }
}
