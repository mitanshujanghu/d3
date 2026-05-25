#include "auto_model.h"
#include "../automl/model_selector.h"
#include "../automl/training_selector.h"

#include <iostream>
#include <cassert>
#include <cmath>
#include <stdexcept>

// ------------------------------------------------------------
// Move Constructor
// ------------------------------------------------------------
AutoModel::AutoModel(AutoModel&& other) noexcept
{
    model = other.model;
    other.model = nullptr;
}

// ------------------------------------------------------------
// Move Assignment
// ------------------------------------------------------------
AutoModel& AutoModel::operator=(AutoModel&& other) noexcept
{
    if (this != &other) {

        if (model)
            delete model;

        model = other.model;
        other.model = nullptr;
    }

    return *this;
}

// ------------------------------------------------------------
// Destructor
// ------------------------------------------------------------
AutoModel::~AutoModel()
{
    if (model) {
        delete model;
        model = nullptr;
    }
}

// ------------------------------------------------------------
// Build ANN
// ------------------------------------------------------------
void AutoModel::build_ann(int input_size, int output_size)
{
    model = new Sequential();

    model->add(new DenseReLU(input_size, 16));
    model->add(new Dense(16, output_size));
}

// ------------------------------------------------------------
// Build CNN
// ------------------------------------------------------------
void AutoModel::build_cnn(int height, int width, int output_size)
{
    const int conv_k = 3;
    const int conv_pad = 1;
    const int conv_stride = 1;
    const int out_h_conv = (height + 2 * conv_pad - conv_k) / conv_stride + 1;
    const int out_w_conv = (width + 2 * conv_pad - conv_k) / conv_stride + 1;

    const int pool_k = 2;
    const int pool_stride = 2;
    const int out_h_pool = (out_h_conv - pool_k) / pool_stride + 1;
    const int out_w_pool = (out_w_conv - pool_k) / pool_stride + 1;
    const int flattened = 4 * out_h_pool * out_w_pool;

    assert(flattened > 0 && "Input image too small for CNN pipeline.");

    model = new Sequential();

    model->add(new Conv2D(3, 1, 4, 1, 1));
    model->add(new ReLU());
    model->add(new MaxPool2D(2, 2));
    model->add(new Flatten());
    model->add(new DenseReLU(flattened, 16));
    model->add(new Dense(16, output_size));
}

// ------------------------------------------------------------
// Build RNN
// ------------------------------------------------------------
void AutoModel::build_rnn(int input_size, int hidden_size)
{
    model = new Sequential();

    model->add(new SimpleRNN(input_size, hidden_size));
}

void AutoModel::build_lstm(int input_size, int hidden_size)
{
    model = new Sequential();
    model->add(new LSTM(input_size, hidden_size));
}

void AutoModel::build_gru(int input_size, int hidden_size)
{
    model = new Sequential();
    model->add(new GRU(input_size, hidden_size));
}

void AutoModel::build_transformer(int d_model, int num_heads)
{
    model = new Sequential();
    model->add(new TransformerBlock(d_model, num_heads));
}

Node* AutoModel::forward(Node* x)
{
    assert(x && "Input node cannot be null.");
    assert(x->value.shape.size() >= 2 && "Invalid input tensor shape.");

    if (!model) {
        if (x->value.shape.size() == 2) {
            int input_size = x->value.shape[1];
            build_ann(input_size, 1);
        } else if (x->value.shape.size() == 4) {
            int H = x->value.shape[2];
            int W = x->value.shape[3];
            build_cnn(H, W, 1);
        } else if (x->value.shape.size() == 3) {
            int input_size = x->value.shape[2];
            build_lstm(input_size, 16);
        }
    }

    return model->forward(x);
}

void AutoModel::parameters(std::vector<Node*>& params)
{
    params.clear();
    if (!model) {
        return;
    }
    model->parameters(params);
}

float AutoModel::evaluate_loss(const Tensor& X, const Tensor& Y)
{
    if (X.is_gpu() || Y.is_gpu()) {
        std::cout << "[AutoModel] GPU tensors requested; using CPU fallback in Week 7.\n";
    }

    Node* x = new LeafNode(X);
    Node* y = new LeafNode(Y);

    Node* out = forward(x);   // ✅ YOU ALREADY HAVE THIS
    MSELoss loss_fn;
    Node* loss = loss_fn.forward(out, y);

    float val = loss->value.data[0];

    std::vector<Node*> params;
    parameters(params);

    cleanup_graph(loss, params);

    return val;
}

void AutoModel::save(const std::string& path)
{
    if (!model) {
        throw std::runtime_error("AutoModel::save called before model initialization.");
    }
    model->save(path);
}

void AutoModel::load(const std::string& path)
{
    if (model) {
        delete model;
        model = nullptr;
    }

    model = new Sequential();
    model->load(path);
}

// ------------------------------------------------------------
// AUTO FIT (Model Type Detection)
// ------------------------------------------------------------
void AutoModel::fit(const Tensor& X,
                    const Tensor& Y,
                    int epochs,
                    float lr,
                    int batch_size)
{
    if (X.is_gpu() || Y.is_gpu()) {
        std::cout << "[AutoModel] GPU tensors requested; using CPU fallback in Week 7.\n";
    }

    assert(X.shape.size() >= 2 && "Invalid input tensor shape.");
    assert(Y.shape.size() >= 2 && "Invalid target tensor shape.");

    const DataInfo info = DataAnalyzer::analyze(X, Y);
    const std::string model_type = ModelSelector::select_model(info);
    const TrainingConfig auto_cfg = TrainingSelector::select_training(info);

    if (!model) {
        if (model_type == "ann") {
            int input_size = (X.shape.size() >= 2) ? X.shape.back() : 1;
            int output_size = (Y.shape.size() >= 2) ? Y.shape.back() : 1;
            std::cout << "[AutoModel] AutoML selected model: ANN\n";
            build_ann(input_size, output_size);
        } else if (model_type == "cnn" && X.shape.size() >= 4) {
            const int H = X.shape[2];
            const int W = X.shape[3];
            const int output_size = (Y.shape.size() >= 2) ? Y.shape.back() : 1;
            std::cout << "[AutoModel] AutoML selected model: CNN\n";
            build_cnn(H, W, output_size);
        } else if (model_type == "transformer" && X.shape.size() == 3) {
            const int d_model = X.shape[2];
            std::cout << "[AutoModel] AutoML selected model: Transformer\n";
            build_transformer(d_model, 4);
        } else if (X.shape.size() == 3) {
            const int input_size = X.shape[2];
            std::cout << "[AutoModel] AutoML selected model: LSTM\n";
            build_lstm(input_size, 16);
        } else if (X.shape.size() == 4) {
            const int H = X.shape[2];
            const int W = X.shape[3];
            const int output_size = (Y.shape.size() >= 2) ? Y.shape.back() : 1;
            std::cout << "[AutoModel] Fallback model: CNN\n";
            build_cnn(H, W, output_size);
        } else {
            const int input_size = (X.shape.size() >= 2) ? X.shape.back() : 1;
            const int output_size = (Y.shape.size() >= 2) ? Y.shape.back() : 1;
            std::cout << "[AutoModel] Fallback model: ANN\n";
            build_ann(input_size, output_size);
        }
    }

    float chosen_lr = auto_cfg.learning_rate;
    if (std::fabs(lr - 0.01f) > 1e-9f) {
        chosen_lr = lr;
    }

    trainer.set_optimizer(auto_cfg.optimizer);
    trainer.set_static_graph_mode(true);
    trainer.set_gradient_clip_value(1.0f);
    trainer.set_precision_float64_accum(true);
    trainer.train(*model, X, Y, epochs, chosen_lr, batch_size);
}
