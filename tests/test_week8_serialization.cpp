#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "autodiff/node.h"
#include "engine/sequential.h"
#include "layers/dense.h"
#include "layers/dense_relu.h"
#include "layers/relu.h"
#include "serialization/serializer.h"
#include "trainer/trainer.h"

namespace {

bool approx(float a, float b, float eps = 1e-4f)
{
    return std::fabs(a - b) <= eps;
}

bool all_finite(const Tensor& t)
{
    for (int i = 0; i < t.size(); ++i) {
        if (!std::isfinite(t.data[i])) {
            return false;
        }
    }
    return true;
}

void remove_if_exists(const std::string& path)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::remove(path, ec);
}

Tensor build_inputs(int samples, int features)
{
    Tensor X({samples, features});
    for (int i = 0; i < samples; ++i) {
        for (int j = 0; j < features; ++j) {
            X.data[i * features + j] = static_cast<float>(((i * 7 + j * 13) % 19) - 9) * 0.1f;
        }
    }
    return X;
}

Tensor build_targets(const Tensor& X, int out_features)
{
    const int samples = X.shape[0];
    const int features = X.shape[1];

    Tensor Y({samples, out_features});
    for (int i = 0; i < samples; ++i) {
        float sum = 0.0f;
        for (int j = 0; j < features; ++j) {
            sum += X.data[i * features + j] * (0.03f * static_cast<float>(j + 1));
        }
        for (int o = 0; o < out_features; ++o) {
            Y.data[i * out_features + o] = sum + 0.1f * static_cast<float>(o + 1);
        }
    }
    return Y;
}

Tensor forward_tensor(Sequential& model, const Tensor& X)
{
    Node* x = new LeafNode(X);
    Node* out = model.forward(x);
    Tensor pred = out->value.clone();

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(out, params);

    return pred;
}

void build_regression_model(Sequential& model, int in_features, int out_features)
{
    model.add(new DenseReLU(in_features, 16));
    model.add(new Dense(16, out_features));
}

bool test_week8_save_load_correctness()
{
    const Tensor X = build_inputs(64, 4);
    const Tensor Y = build_targets(X, 1);

    Sequential model;
    build_regression_model(model, 4, 1);

    Trainer trainer;
    trainer.set_static_graph_mode(true);
    trainer.train(model, X, Y, 30, 0.01f, 8);

    const Tensor pred_before = forward_tensor(model, X);

    namespace fs = std::filesystem;
    const std::string base_path = (fs::temp_directory_path() / "god_engine_week8_model.nn").string();
    model.save(base_path);

    Sequential loaded;
    loaded.load(base_path);
    const Tensor pred_after = forward_tensor(loaded, X);

    fs::remove(base_path);
    fs::remove(base_path + ".json");

    if (pred_before.shape != pred_after.shape) {
        return false;
    }

    for (int i = 0; i < pred_before.size(); ++i) {
        if (!approx(pred_before.data[i], pred_after.data[i], 1e-5f)) {
            return false;
        }
    }

    return true;
}

bool test_week8_json_export()
{
    Sequential model;
    model.add(new Dense(10, 16));
    model.add(new ReLU());
    model.add(new Dense(16, 1));

    const std::string json = serializer::export_json(model);

    const bool has_layers = json.find("\"layers\"") != std::string::npos;
    const bool has_dense = json.find("\"type\": \"Dense\"") != std::string::npos;
    const bool has_relu = json.find("\"type\": \"ReLU\"") != std::string::npos;
    const bool has_in = json.find("\"in\": 10") != std::string::npos;
    const bool has_out = json.find("\"out\": 16") != std::string::npos;

    return has_layers && has_dense && has_relu && has_in && has_out;
}

bool test_week8_checkpoint_resume()
{
    const Tensor X = build_inputs(48, 3);
    const Tensor Y = build_targets(X, 1);

    namespace fs = std::filesystem;
    const std::string init_path = (fs::temp_directory_path() / "god_engine_week8_init.nn").string();
    const std::string ckpt_base = (fs::temp_directory_path() / "god_engine_week8_checkpoint").string();

    Sequential init_model;
    build_regression_model(init_model, 3, 1);
    init_model.save(init_path);

    Sequential direct_model;
    direct_model.load(init_path);

    Trainer direct_trainer;
    direct_trainer.set_static_graph_mode(true);
    direct_trainer.train(direct_model, X, Y, 20, 0.01f, 8);

    Sequential staged_model;
    staged_model.load(init_path);

    Trainer stage_trainer;
    stage_trainer.set_static_graph_mode(true);
    stage_trainer.set_checkpointing(ckpt_base, 10);
    stage_trainer.train(staged_model, X, Y, 10, 0.01f, 8);

    Sequential resumed_model;
    Trainer resume_trainer;
    resume_trainer.set_static_graph_mode(true);
    resume_trainer.load_checkpoint(ckpt_base);
    resume_trainer.train(resumed_model, X, Y, 20, 0.01f, 8);

    const Tensor pred_direct = forward_tensor(direct_model, X);
    const Tensor pred_resumed = forward_tensor(resumed_model, X);

    remove_if_exists(init_path);
    remove_if_exists(init_path + ".json");
    remove_if_exists(ckpt_base + ".nn");
    remove_if_exists(ckpt_base + ".nn.json");
    remove_if_exists(ckpt_base + ".meta");

    if (pred_direct.shape != pred_resumed.shape) {
        return false;
    }

    for (int i = 0; i < pred_direct.size(); ++i) {
        if (!approx(pred_direct.data[i], pred_resumed.data[i], 1e-3f)) {
            return false;
        }
    }

    return true;
}

bool test_week8_optimizer_state_restore()
{
    const Tensor X = build_inputs(48, 3);
    const Tensor Y = build_targets(X, 1);

    namespace fs = std::filesystem;
    const std::string init_path = (fs::temp_directory_path() / "god_engine_week8_opt_init.nn").string();
    const std::string ckpt_base = (fs::temp_directory_path() / "god_engine_week8_opt_checkpoint").string();

    Sequential init_model;
    build_regression_model(init_model, 3, 1);
    init_model.save(init_path);

    Sequential direct_model;
    direct_model.load(init_path);
    Trainer direct_trainer;
    direct_trainer.set_static_graph_mode(true);
    direct_trainer.train(direct_model, X, Y, 20, 0.01f, 8);
    const float direct_loss = forward_tensor(direct_model, X).mean().data[0];

    Sequential staged_model;
    staged_model.load(init_path);
    Trainer stage_trainer;
    stage_trainer.set_static_graph_mode(true);
    stage_trainer.set_checkpointing(ckpt_base, 10);
    stage_trainer.train(staged_model, X, Y, 10, 0.01f, 8);

    Sequential resumed_model;
    Trainer resume_trainer;
    resume_trainer.set_static_graph_mode(true);
    resume_trainer.load_checkpoint(ckpt_base);
    resume_trainer.train(resumed_model, X, Y, 20, 0.01f, 8);
    const float resumed_loss = forward_tensor(resumed_model, X).mean().data[0];

    remove_if_exists(init_path);
    remove_if_exists(init_path + ".json");
    remove_if_exists(ckpt_base + ".nn");
    remove_if_exists(ckpt_base + ".nn.json");
    remove_if_exists(ckpt_base + ".meta");

    return std::isfinite(direct_loss)
        && std::isfinite(resumed_loss)
        && approx(direct_loss, resumed_loss, 1e-3f);
}

bool test_week8_resume_loss_continuity()
{
    const Tensor X = build_inputs(48, 3);
    const Tensor Y = build_targets(X, 1);

    namespace fs = std::filesystem;
    const std::string init_path = (fs::temp_directory_path() / "god_engine_week8_cont_init.nn").string();
    const std::string ckpt_base = (fs::temp_directory_path() / "god_engine_week8_cont_checkpoint").string();

    Sequential init_model;
    build_regression_model(init_model, 3, 1);
    init_model.save(init_path);

    Sequential stage_model;
    stage_model.load(init_path);
    Trainer stage_trainer;
    stage_trainer.set_static_graph_mode(true);
    stage_trainer.set_checkpointing(ckpt_base, 10);
    stage_trainer.train(stage_model, X, Y, 10, 0.01f, 8);

    const auto& h1 = stage_trainer.get_loss_history();
    if (h1.empty()) {
        return false;
    }
    const float l1 = h1.back();

    Sequential resumed_model;
    Trainer resumed_trainer;
    resumed_trainer.set_static_graph_mode(true);
    resumed_trainer.load_checkpoint(ckpt_base);
    resumed_trainer.train(resumed_model, X, Y, 11, 0.01f, 8);

    const auto& h2 = resumed_trainer.get_loss_history();
    if (h2.empty()) {
        return false;
    }
    const float l2 = h2.back();

    remove_if_exists(init_path);
    remove_if_exists(init_path + ".json");
    remove_if_exists(ckpt_base + ".nn");
    remove_if_exists(ckpt_base + ".nn.json");
    remove_if_exists(ckpt_base + ".meta");

    return std::isfinite(l1) && std::isfinite(l2) && (l2 < l1);
}

bool test_week8_invalid_file_handling()
{
    namespace fs = std::filesystem;
    const std::string base = (fs::temp_directory_path() / "god_engine_week8_invalid").string();
    const std::string bad_nn = base + ".nn";
    const std::string bad_json = bad_nn + ".json";

    bool nonexist_ok = false;
    try {
        Sequential model;
        model.load(base + "_does_not_exist.nn");
    } catch (const std::exception&) {
        nonexist_ok = true;
    }

    {
        std::ofstream out_nn(bad_nn, std::ios::binary | std::ios::trunc);
        out_nn << "BAD";
    }
    {
        std::ofstream out_json(bad_json, std::ios::trunc);
        out_json << "{ bad json ]";
    }

    bool corrupt_ok = false;
    try {
        Sequential model;
        model.load(bad_nn);
    } catch (const std::exception&) {
        corrupt_ok = true;
    }

    remove_if_exists(bad_nn);
    remove_if_exists(bad_json);
    return nonexist_ok && corrupt_ok;
}

bool test_week8_model_mismatch()
{
    namespace fs = std::filesystem;
    const std::string path_a = (fs::temp_directory_path() / "god_engine_week8_mismatch_a.nn").string();

    Sequential model_a;
    model_a.add(new Dense(4, 8));
    model_a.add(new ReLU());
    model_a.add(new Dense(8, 1));
    model_a.save(path_a);

    Sequential model_b;
    model_b.add(new Dense(4, 4));
    model_b.add(new ReLU());
    model_b.add(new Dense(4, 1));

    bool mismatch_detected = false;
    try {
        serializer::load_weights(model_b, path_a);
    } catch (const std::exception&) {
        mismatch_detected = true;
    }

    remove_if_exists(path_a);
    remove_if_exists(path_a + ".json");
    return mismatch_detected;
}

bool test_week8_multiple_save_load_cycles()
{
    const Tensor X = build_inputs(64, 4);
    const Tensor Y = build_targets(X, 1);

    namespace fs = std::filesystem;
    const std::string p1 = (fs::temp_directory_path() / "god_engine_week8_cycle_1.nn").string();
    const std::string p2 = (fs::temp_directory_path() / "god_engine_week8_cycle_2.nn").string();
    const std::string p3 = (fs::temp_directory_path() / "god_engine_week8_cycle_3.nn").string();

    Sequential model;
    build_regression_model(model, 4, 1);
    Trainer trainer;
    trainer.set_static_graph_mode(true);
    trainer.train(model, X, Y, 20, 0.01f, 8);

    Tensor reference = forward_tensor(model, X);
    if (!all_finite(reference)) {
        return false;
    }

    std::vector<std::string> paths = {p1, p2, p3};
    Sequential current = std::move(model);
    bool ok = true;

    for (const std::string& p : paths) {
        current.save(p);

        Sequential loaded;
        loaded.load(p);
        Tensor pred = forward_tensor(loaded, X);

        if (pred.shape != reference.shape || !all_finite(pred)) {
            ok = false;
            break;
        }

        for (int i = 0; i < pred.size(); ++i) {
            if (!approx(pred.data[i], reference.data[i], 1e-5f)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }

        current = std::move(loaded);
        reference = pred;
    }

    for (const std::string& p : paths) {
        remove_if_exists(p);
        remove_if_exists(p + ".json");
    }

    return ok;
}

} // namespace

int main()
{
    std::cout << "=== Week 8 Serialization + Checkpoint Tests ===\n";

    int passed = 0;
    int total = 0;

    auto run = [&](const char* name, bool (*fn)()) {
        ++total;
        const bool ok = fn();
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
        if (ok) {
            ++passed;
        }
    };

    run("test_week8_save_load_correctness", test_week8_save_load_correctness);
    run("test_week8_json_export", test_week8_json_export);
    run("test_week8_checkpoint_resume", test_week8_checkpoint_resume);
    run("test_week8_optimizer_state_restore", test_week8_optimizer_state_restore);
    run("test_week8_resume_loss_continuity", test_week8_resume_loss_continuity);
    run("test_week8_invalid_file_handling", test_week8_invalid_file_handling);
    run("test_week8_model_mismatch", test_week8_model_mismatch);
    run("test_week8_multiple_save_load_cycles", test_week8_multiple_save_load_cycles);

    std::cout << "\nSummary: " << passed << "/" << total << " checks passed.\n";
    return (passed == total) ? 0 : 1;
}
