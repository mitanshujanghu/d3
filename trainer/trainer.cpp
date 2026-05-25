#include "trainer.h"
#include "checkpoint.h"
#include "../layers/sigmoid.h"
#include "../engine/sequential.h"
#include "../utils/timer.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cctype>

namespace {

enum class LossType {
    MSE,
    BCE,
    SOFTMAX_CE
};

int product_excluding_first_dim(const std::vector<int>& shape)
{
    if (shape.empty()) {
        return 0;
    }

    int prod = 1;
    for (size_t i = 1; i < shape.size(); ++i) {
        prod *= shape[i];
    }
    return prod;
}

bool is_binary_target(const Tensor& Y)
{
    for (int i = 0; i < Y.size(); ++i) {
        float v = Y.data[i];
        if (std::fabs(v) < 1e-6f || std::fabs(v - 1.0f) < 1e-6f) {
            continue;
        }
        return false;
    }
    return true;
}

bool is_one_hot_target(const Tensor& Y)
{
    if (Y.shape.size() < 2) {
        return false;
    }

    const int rows = Y.shape[0];
    const int cols = Y.shape.back();

    if (cols <= 1) {
        return false;
    }

    for (int r = 0; r < rows; ++r) {
        float row_sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float v = Y.data[r * cols + c];
            if (!(std::fabs(v) < 1e-6f || std::fabs(v - 1.0f) < 1e-6f)) {
                return false;
            }
            row_sum += v;
        }

        if (std::fabs(row_sum - 1.0f) > 1e-4f) {
            return false;
        }
    }

    return true;
}

LossType select_loss_type(const Tensor& Y)
{
    const int out_dim = Y.shape.empty() ? 0 : Y.shape.back();

    if (out_dim == 1 && is_binary_target(Y)) {
        return LossType::BCE;
    }

    if (out_dim > 1 && is_one_hot_target(Y)) {
        return LossType::SOFTMAX_CE;
    }

    return LossType::MSE;
}

const char* loss_type_name(LossType loss_type)
{
    switch (loss_type) {
        case LossType::MSE:
            return "MSE";
        case LossType::BCE:
            return "BCE";
        case LossType::SOFTMAX_CE:
            return "SoftmaxCE";
    }

    return "MSE";
}

const char* clip_mode_name(const Trainer& trainer)
{
    if (trainer.is_clip_by_norm()) {
        return "Norm";
    }
    if (trainer.is_clip_by_value()) {
        return "Value";
    }
    return "None";
}

bool read_bool_env(const char* name, bool fallback)
{
#ifdef _MSC_VER
    char* raw = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) {
        return fallback;
    }

    const bool enabled =
        raw[0] == '1' || raw[0] == 'y' || raw[0] == 'Y' ||
        raw[0] == 't' || raw[0] == 'T';
    std::free(raw);
    return enabled;
#else
    const char* raw = std::getenv(name);
    if (raw == nullptr) {
        return fallback;
    }

    return raw[0] == '1' || raw[0] == 'y' || raw[0] == 'Y' ||
           raw[0] == 't' || raw[0] == 'T';
#endif
}

} // namespace

void Trainer::set_optimizer(const std::string& name)
{
    std::string lower;
    lower.reserve(name.size());
    for (char c : name) {
        lower.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(c))));
    }

    if (lower == "sgd") {
        optimizer_preference = OptimizerPreference::SGD;
        return;
    }

    if (lower == "adam") {
        optimizer_preference = OptimizerPreference::Adam;
        return;
    }

    optimizer_preference = OptimizerPreference::Auto;
}

std::string Trainer::get_optimizer_preference() const
{
    if (optimizer_preference == OptimizerPreference::SGD) {
        return "SGD";
    }
    if (optimizer_preference == OptimizerPreference::Adam) {
        return "Adam";
    }
    return "Auto";
}

void Trainer::train(
    Model& model,
    const Tensor& X,
    const Tensor& Y,
    int epochs,
    float lr,
    int batch_size)
{
    std::cout << "Trainer started. Epochs = "
              << epochs << "\n";

    Timer training_timer;
    training_timer.tic();

    model.set_training(true);

    loss_history.clear();

    int N = X.shape[0];

    LossType loss_type = select_loss_type(Y);

    MSELoss mse_loss;
    BCELoss bce_loss;
    CrossEntropyWithLogitsLoss ce_logits_loss;

    SGD sgd_optimizer(lr);
    Adam adam_optimizer(lr);

    bool use_adam = (loss_type != LossType::MSE);
    if (optimizer_preference == OptimizerPreference::Adam) {
        use_adam = true;
    } else if (optimizer_preference == OptimizerPreference::SGD) {
        use_adam = false;
    }

    float base_lr = lr;
    int start_epoch = 0;
    float best_loss = 1e9f;

    const int patience = 5;
    int patience_counter = 0;

    const float decay = 0.1f;
    const bool print_each_epoch = (epochs <= 20);

    std::cout << "[Trainer] Auto loss selected: "
              << loss_type_name(loss_type)
              << " | Optimizer: "
              << (use_adam ? "Adam" : "SGD")
              << "\n";

    std::cout << "[Trainer] Static graph mode: "
              << (static_graph_mode ? "ON" : "OFF")
              << " | Gradient clip mode: "
              << clip_mode_name(*this)
              << " | Clip value: "
              << gradient_clip_value
              << " | Clip norm: "
              << gradient_clip_norm
              << " | Precision: "
              << (is_float64_accum() ? "Float64Accum" : "Float32")
              << " | Label smoothing: "
              << label_smoothing
              << "\n";

    const int x_sample_size = product_excluding_first_dim(X.shape);
    const int y_sample_size = product_excluding_first_dim(Y.shape);

    // Graph optimization can improve graph quality but is expensive when called every batch.
    // Keep it opt-in for benchmark-focused training throughput.
    const bool enable_graph_opt = read_bool_env("GOD_ENABLE_GRAPH_OPT", false);

    Sequential* seq_model = dynamic_cast<Sequential*>(&model);
    if (resume_from_checkpoint) {
        if (seq_model == nullptr) {
            std::cout << "[Trainer] Resume requested, but model is not Sequential. Skipping resume.\n";
        } else {
            int resumed_epoch = 0;
            float resumed_lr = lr;
            if (::load_checkpoint(*seq_model, resume_checkpoint_path, resumed_epoch, resumed_lr)) {
                start_epoch = resumed_epoch;
                if (resumed_epoch > 0) {
                    // Checkpoint stores last epoch LR. Recover base LR so scheduler
                    // continues identically to uninterrupted training.
                    base_lr = resumed_lr * (1.0f + decay * static_cast<float>(resumed_epoch - 1));
                } else {
                    base_lr = resumed_lr;
                }
                std::cout << "[Trainer] Resumed from checkpoint at epoch "
                          << resumed_epoch
                          << " with lr="
                          << resumed_lr
                          << "\n";
            } else {
                std::cout << "[Trainer] Checkpoint not found or invalid: "
                          << resume_checkpoint_path
                          << "\n";
            }
        }

        resume_from_checkpoint = false;
    }

    std::vector<Node*> static_param_nodes;
    if (static_graph_mode) {
        model.parameters(static_param_nodes);
    }

    for (int epoch = start_epoch; epoch < epochs; ++epoch) {
        Timer epoch_timer;
        epoch_timer.tic();
        double epoch_forward_ms = 0.0;
        double epoch_backward_ms = 0.0;

        // -----------------------------------
        // Learning Rate Scheduling
        // -----------------------------------
        float current_lr =
            base_lr * (1.0f / (1.0f + decay * epoch));

        sgd_optimizer.set_lr(current_lr);

        double epoch_loss = 0.0;

        for (int i = 0; i < N; i += batch_size) {

            int end = std::min(i + batch_size, N);
            int current_batch_size = end - i;

            std::vector<Node*> dynamic_param_nodes;
            const std::vector<Node*>* param_nodes = nullptr;
            if (static_graph_mode) {
                param_nodes = &static_param_nodes;
            } else {
                model.parameters(dynamic_param_nodes);
                param_nodes = &dynamic_param_nodes;
            }

            std::vector<int> x_batch_shape = X.shape;
            std::vector<int> y_batch_shape = Y.shape;
            x_batch_shape[0] = current_batch_size;
            y_batch_shape[0] = current_batch_size;

            Tensor x_batch(x_batch_shape);
            Tensor y_batch(y_batch_shape);

            const int x_begin = i * x_sample_size;
            const int y_begin = i * y_sample_size;
            const int x_count = current_batch_size * x_sample_size;
            const int y_count = current_batch_size * y_sample_size;

            for (int k = 0; k < x_count; ++k) {
                x_batch.data[k] = X.data[x_begin + k];
            }
            for (int k = 0; k < y_count; ++k) {
                y_batch.data[k] = Y.data[y_begin + k];
            }

            Node* x_node = new LeafNode(x_batch);
            Node* y_node = new LeafNode(y_batch);

            std::vector<Node*> cleanup_keep_alive = *param_nodes;

            Timer forward_timer;
            forward_timer.tic();

            Node* pred = model.forward(x_node);
            Node* loss = nullptr;

            if (loss_type == LossType::MSE) {
                loss = mse_loss.forward(pred, y_node);
            } else if (loss_type == LossType::BCE) {
                Sigmoid sigmoid;
                Node* prob = sigmoid.forward(pred);
                loss = bce_loss.forward(prob, y_node);
            } else {
                loss = ce_logits_loss.forward(pred, y_node, label_smoothing);
            }

            if (enable_graph_opt) {
                // The optimizer may rewrite the graph; keep this in forward phase timing.
                Node* optimized_loss = optimize_graph(loss);
                if (optimized_loss != loss) {
                    std::vector<Node*> preserve_nodes = cleanup_keep_alive;

                    std::vector<Node*> optimized_subgraph;
                    collect_graph_nodes(optimized_loss, optimized_subgraph);
                    preserve_nodes.insert(
                        preserve_nodes.end(),
                        optimized_subgraph.begin(),
                        optimized_subgraph.end());

                    cleanup_graph(loss, preserve_nodes);
                    loss = optimized_loss;
                }
            }

            epoch_forward_ms += forward_timer.toc();

            // Backpropagation
            Timer backward_timer;
            backward_timer.tic();
            safe_backward(loss);
            epoch_backward_ms += backward_timer.toc();

            if (is_float64_accum()) {
                epoch_loss += static_cast<double>(loss->value.data[0]) *
                              static_cast<double>(current_batch_size);
            } else {
                epoch_loss += static_cast<double>(loss->value.data[0]) *
                              static_cast<double>(current_batch_size);
            }

            // Cleanup computation graph
            cleanup_graph(loss, cleanup_keep_alive);

            // -----------------------------------
            // Optimizer Step
            // -----------------------------------
            std::vector<Tensor*> params;
            std::vector<Tensor*> grads;

            if (is_clip_by_norm() && gradient_clip_norm > 0.0f) {
                double sum_sq = 0.0;
                for (Node* p : *param_nodes) {
                    for (int j = 0; j < p->grad.size(); ++j) {
                        const double v = static_cast<double>(p->grad.data[j]);
                        sum_sq += v * v;
                    }
                }

                const double norm = std::sqrt(sum_sq);
                if (norm > static_cast<double>(gradient_clip_norm)) {
                    const float scale = static_cast<float>(
                        gradient_clip_norm / (norm + 1e-12));
                    for (Node* p : *param_nodes) {
                        for (int j = 0; j < p->grad.size(); ++j) {
                            p->grad.data[j] *= scale;
                        }
                    }
                }
            }

            for (size_t p_idx = 0; p_idx < param_nodes->size(); ++p_idx) {
                Node* p = (*param_nodes)[p_idx];
                Tensor& g = p->grad;

                for (int j = 0; j < g.size(); ++j) {
                    g.data[j] /= static_cast<float>(current_batch_size);
                }

                if (is_clip_by_value() && gradient_clip_value > 0.0f) {
                    for (int j = 0; j < g.size(); ++j) {
                        float gv = g.data[j];
                        if (gv > gradient_clip_value) {
                            g.data[j] = gradient_clip_value;
                        } else if (gv < -gradient_clip_value) {
                            g.data[j] = -gradient_clip_value;
                        }
                    }
                }

                params.push_back(&p->value);
                grads.push_back(&g);
            }

            if (use_adam) {
                adam_optimizer.step(params, grads);
            } else {
                sgd_optimizer.step(params, grads);
            }
        }

        float avg_loss = static_cast<float>(epoch_loss / N);

        loss_history.push_back(avg_loss);

        double epoch_ms = epoch_timer.toc();

        const bool is_checkpoint =
            print_each_epoch || epoch == 0 || epoch + 1 == epochs ||
            ((epoch + 1) % 10 == 0);

        if (is_checkpoint) {
            std::cout << "[Epoch "
                      << epoch + 1
                      << "/" << epochs
                      << "] LR: "
                      << current_lr
                      << " | Avg Loss: "
                      << avg_loss
                      << " | Forward time(ms): "
                      << epoch_forward_ms
                      << " | Backward time(ms): "
                      << epoch_backward_ms
                      << " | Epoch time(ms): "
                      << epoch_ms
                      << "\n";
        }

        if (checkpoint_interval > 0 &&
            seq_model != nullptr &&
            !checkpoint_path.empty() &&
            ((epoch + 1) % checkpoint_interval == 0)) {
            ::save_checkpoint(*seq_model, checkpoint_path, epoch + 1, current_lr);
        }

        // -----------------------------------
        // Early Stopping
        // -----------------------------------
        if (avg_loss < best_loss - 1e-6f) {
            best_loss = avg_loss;
            patience_counter = 0;
        } else {
            patience_counter++;
        }

        if (patience_counter >= patience) {
            std::cout << "Early stopping triggered at epoch "
                      << epoch + 1
                      << ".\n";
            break;
        }
    }

    model.set_training(false);

    const double training_time_ms = training_timer.toc();
    std::cout << "[Benchmark] Training time: "
              << training_time_ms
              << " ms\n";

    std::cout << "Training completed.\n";
}

