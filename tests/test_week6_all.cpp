#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

#include "autodiff/node.h"
#include "engine/auto_model.h"
#include "engine/sequential.h"
#include "layers/conv2d.h"
#include "layers/dropout.h"
#include "layers/dense.h"
#include "layers/embedding.h"
#include "layers/flatten.h"
#include "layers/maxpool2d.h"
#include "layers/batchnorm.h"
#include "layers/relu.h"
#include "trainer/loss.h"
#include "trainer/optimizer.h"
#include "utils/dataset_loader.h"

namespace {

bool approx(float a, float b, float eps = 1e-4f)
{
    return std::fabs(a - b) <= eps;
}

bool test_week6_conv_pool_backward()
{
    Tensor X({1, 1, 6, 6});
    for (int i = 0; i < X.size(); ++i) {
        X.data[i] = static_cast<float>((i % 7) + 1) * 0.1f;
    }

    Conv2D conv(3, 1, 2, 1, 1);
    ReLU relu;
    MaxPool2D pool(2, 2);
    Flatten flatten;
    Dense head(18, 2);

    Tensor Y({1, 2});
    Y.data[0] = 1.0f;
    Y.data[1] = 0.0f;

    Node* x = new LeafNode(X);
    Node* y = new LeafNode(Y);

    Node* out = conv.forward(x);
    out = relu.forward(out);
    out = pool.forward(out);
    out = flatten.forward(out);
    out = head.forward(out);

    CrossEntropyWithLogitsLoss ce;
    Node* loss = ce.forward(out, y, 0.1f);
    safe_backward(loss);

    std::vector<Node*> params;
    conv.parameters(params);
    head.parameters(params);

    bool ok = true;
    for (Node* p : params) {
        float accum = 0.0f;
        for (int i = 0; i < p->grad.size(); ++i) {
            accum += std::fabs(p->grad.data[i]);
        }
        if (accum <= 0.0f) {
            ok = false;
            break;
        }
    }

    cleanup_graph(loss, params);
    return ok;
}

bool test_week6_embedding_backward()
{
    Embedding emb(16, 4);

    Tensor idx({2, 3});
    idx.data[0] = 1.0f;
    idx.data[1] = 4.0f;
    idx.data[2] = 1.0f;
    idx.data[3] = 2.0f;
    idx.data[4] = 3.0f;
    idx.data[5] = 2.0f;

    Node* in = new LeafNode(idx);
    Node* out = emb.forward(in);
    Node* loss = new SumNode(out);
    safe_backward(loss);

    std::vector<Node*> params;
    emb.parameters(params);

    bool ok = false;
    for (int i = 0; i < params[0]->grad.size(); ++i) {
        if (std::fabs(params[0]->grad.data[i]) > 0.0f) {
            ok = true;
            break;
        }
    }

    cleanup_graph(loss, params);
    return ok;
}

bool test_week6_ce_logits_label_smoothing()
{
    Tensor logits({2, 3});
    logits.data[0] = 2.2f;
    logits.data[1] = 1.0f;
    logits.data[2] = 0.1f;
    logits.data[3] = 0.2f;
    logits.data[4] = 1.8f;
    logits.data[5] = 0.0f;

    Tensor target({2, 3});
    target.data[0] = 1.0f;
    target.data[1] = 0.0f;
    target.data[2] = 0.0f;
    target.data[3] = 0.0f;
    target.data[4] = 1.0f;
    target.data[5] = 0.0f;

    Node* l = new LeafNode(logits);
    Node* t = new LeafNode(target);

    CrossEntropyWithLogitsLoss ce;
    Node* loss = ce.forward(l, t, 0.1f);
    safe_backward(loss);

    float grad_norm = 0.0f;
    for (int i = 0; i < l->grad.size(); ++i) {
        grad_norm += std::fabs(l->grad.data[i]);
    }

    bool ok = loss->value.data[0] > 0.0f && grad_norm > 0.0f;
    cleanup_graph(loss, {});
    return ok;
}

bool test_week6_csv_loader()
{
    namespace fs = std::filesystem;
    const fs::path p = fs::temp_directory_path() / "god_engine_week6_loader.csv";

    {
        std::ofstream out(p.string(), std::ios::trunc);
        out << "f1,f2,label\n";
        out << "0.0,0.0,0\n";
        out << "1.0,0.0,1\n";
        out << "0.0,1.0,1\n";
    }

    Dataset ds;
    CSVLoader loader(p.string(), true);
    const bool loaded = loader.load(ds);

    fs::remove(p);
    return loaded && ds.X.shape.size() == 2 && ds.Y.shape.size() == 2;
}

bool test_week6_image_loader_and_cnn_pipeline()
{
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "god_engine_week6_images";
    const fs::path c0 = root / "class0";
    const fs::path c1 = root / "class1";
    fs::create_directories(c0);
    fs::create_directories(c1);

    auto write_p2 = [](const fs::path& path, int value_base) {
        std::ofstream out(path.string(), std::ios::trunc);
        out << "P2\n4 4\n255\n";
        for (int i = 0; i < 16; ++i) {
            out << (value_base + (i % 4) * 10) << " ";
        }
        out << "\n";
    };

    write_p2(c0 / "a.pgm", 20);
    write_p2(c0 / "b.pgm", 30);
    write_p2(c1 / "c.pgm", 180);
    write_p2(c1 / "d.pgm", 200);

    Dataset ds;
    ImageFolderLoader loader(root.string(), 4, 4);
    const bool loaded = loader.load(ds);
    if (!loaded) {
        fs::remove_all(root);
        return false;
    }

    AutoModel model;
    model.fit(ds.X, ds.Y, 5, 0.01f, 2);

    Node* x = new LeafNode(ds.X);
    Node* y = new LeafNode(ds.Y);
    Node* logits = model.forward(x);
    CrossEntropyWithLogitsLoss ce;
    Node* loss = ce.forward(logits, y, 0.1f);

    std::vector<Node*> params;
    model.parameters(params);
    const bool ok = loss->value.data[0] > 0.0f;
    cleanup_graph(loss, params);

    fs::remove_all(root);
    return ok;
}

bool test_week6_overfit_small_cnn_2_samples_100_epochs()
{
    // Two clearly separable images (all zeros vs all ones) for a strict overfit check.
    Tensor X({2, 1, 4, 4});
    Tensor Y({2, 2});

    for (int i = 0; i < 16; ++i) {
        X.data[i] = 0.0f;
        X.data[16 + i] = 1.0f;
    }

    Y.data[0] = 1.0f;
    Y.data[1] = 0.0f;
    Y.data[2] = 0.0f;
    Y.data[3] = 1.0f;

    Sequential model;
    auto* conv = new Conv2D(1, 1, 1, 1, 0);
    auto* flatten = new Flatten();
    auto* head = new Dense(16, 2);
    model.add(conv);
    model.add(flatten);
    model.add(head);

    CrossEntropyWithLogitsLoss ce;

    Node* x_before = new LeafNode(X);
    Node* y_before = new LeafNode(Y);
    Node* logits_before = model.forward(x_before);
    Node* loss_before = ce.forward(logits_before, y_before, 0.0f);
    const float before = loss_before->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(loss_before, params);

    const float lr = 0.1f;
    SGD sgd(lr);
    for (int epoch = 0; epoch < 100; ++epoch) {
        Node* x_train = new LeafNode(X);
        Node* y_train = new LeafNode(Y);
        Node* logits_train = model.forward(x_train);
        Node* loss_train = ce.forward(logits_train, y_train, 0.0f);
        safe_backward(loss_train);

        std::vector<Node*> pnodes;
        model.parameters(pnodes);
        std::vector<Tensor*> pvals;
        std::vector<Tensor*> grads;
        pvals.reserve(pnodes.size());
        grads.reserve(pnodes.size());

        for (Node* p : pnodes) {
            pvals.push_back(&p->value);
            grads.push_back(&p->grad);
        }

        sgd.step(pvals, grads);
        cleanup_graph(loss_train, pnodes);
    }

    Node* x_after = new LeafNode(X);
    Node* y_after = new LeafNode(Y);
    Node* logits_after = model.forward(x_after);
    Node* loss_after = ce.forward(logits_after, y_after, 0.0f);
    const float after = loss_after->value.data[0];

    model.parameters(params);
    cleanup_graph(loss_after, params);

    std::cout << "[Week6 Check] CNN overfit loss before: " << before
              << " | after: " << after << "\n";

    // Near-zero loss target for overfitting two samples.
    return after < 0.05f;
}

bool test_week6_conv_sanity_all_ones()
{
    Tensor X({1, 1, 4, 4});
    for (int i = 0; i < X.size(); ++i) {
        X.data[i] = 1.0f;
    }

    Conv2D conv(3, 1, 1, 1, 0);
    std::vector<Node*> params;
    conv.parameters(params);

    Node* kernel = params[0];
    Node* bias = params[1];

    for (int i = 0; i < kernel->value.size(); ++i) {
        kernel->value.data[i] = 1.0f;
    }
    for (int i = 0; i < bias->value.size(); ++i) {
        bias->value.data[i] = 0.0f;
    }

    Node* x = new LeafNode(X);
    Node* out = conv.forward(x);

    bool ok = true;
    if (out->value.shape.size() != 4 ||
        out->value.shape[0] != 1 ||
        out->value.shape[1] != 1 ||
        out->value.shape[2] != 2 ||
        out->value.shape[3] != 2)
    {
        ok = false;
    }

    for (int i = 0; i < out->value.size() && ok; ++i) {
        if (!approx(out->value.data[i], 9.0f, 1e-4f)) {
            ok = false;
        }
    }

    cleanup_graph(out, params);
    return ok;
}

bool test_week6_batchnorm_train_eval_edge_correctness()
{
    BatchNorm bn(3, 1e-5f, 0.9f);

    Tensor warmup({4, 3});
    for (int i = 0; i < warmup.size(); ++i) {
        warmup.data[i] = 5.0f + static_cast<float>(i % 3);
    }

    bn.set_training(true);
    Node* warm = new LeafNode(warmup);
    Node* warm_out = bn.forward(warm);
    std::vector<Node*> bn_params;
    bn.parameters(bn_params);
    cleanup_graph(warm_out, bn_params);

    Tensor X({4, 3});
    X.data[0] = 1.0f; X.data[1] = 2.0f; X.data[2] = 3.0f;
    X.data[3] = 2.0f; X.data[4] = 3.0f; X.data[5] = 4.0f;
    X.data[6] = 3.0f; X.data[7] = 4.0f; X.data[8] = 5.0f;
    X.data[9] = 4.0f; X.data[10] = 5.0f; X.data[11] = 6.0f;

    bn.set_training(true);
    Node* x_train = new LeafNode(X);
    Node* out_train = bn.forward(x_train);

    bn.set_training(false);
    Node* x_eval = new LeafNode(X);
    Node* out_eval = bn.forward(x_eval);

    bool finite_ok = true;
    bool differs = false;
    for (int i = 0; i < out_train->value.size(); ++i) {
        const float a = out_train->value.data[i];
        const float b = out_eval->value.data[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            finite_ok = false;
            break;
        }
        if (std::fabs(a - b) > 1e-3f) {
            differs = true;
        }
    }

    cleanup_graph(out_train, bn_params);
    cleanup_graph(out_eval, bn_params);
    return finite_ok && differs;
}

bool test_week6_dropout_mode_correctness()
{
    Dropout dropout(0.5f);

    Tensor X({1, 256});
    for (int i = 0; i < X.size(); ++i) {
        X.data[i] = 1.0f;
    }

    dropout.set_training(true);
    Node* x1 = new LeafNode(X);
    Node* out1 = dropout.forward(x1);
    Node* x2 = new LeafNode(X);
    Node* out2 = dropout.forward(x2);

    bool random_ok = false;
    float mean1 = 0.0f;
    for (int i = 0; i < out1->value.size(); ++i) {
        mean1 += out1->value.data[i];
        if (std::fabs(out1->value.data[i] - out2->value.data[i]) > 1e-6f) {
            random_ok = true;
        }
    }
    mean1 /= static_cast<float>(out1->value.size());
    const bool scale_ok = (mean1 > 0.7f && mean1 < 1.3f);

    cleanup_graph(out1, {});
    cleanup_graph(out2, {});

    dropout.set_training(false);
    Node* x_eval1 = new LeafNode(X);
    Node* eval1 = dropout.forward(x_eval1);
    Node* x_eval2 = new LeafNode(X);
    Node* eval2 = dropout.forward(x_eval2);

    bool eval_det_ok = true;
    for (int i = 0; i < eval1->value.size(); ++i) {
        if (!approx(eval1->value.data[i], 1.0f, 1e-6f) ||
            !approx(eval2->value.data[i], 1.0f, 1e-6f) ||
            !approx(eval1->value.data[i], eval2->value.data[i], 1e-6f))
        {
            eval_det_ok = false;
            break;
        }
    }

    cleanup_graph(eval1, {});
    cleanup_graph(eval2, {});
    return random_ok && scale_ok && eval_det_ok;
}

bool test_week6_graph_optimization_preserves_loss_and_gradients()
{
    Tensor X({1, 2});
    X.data[0] = 0.6f;
    X.data[1] = -1.1f;

    Tensor Y({1, 2});
    Y.data[0] = 0.3f;
    Y.data[1] = 0.9f;

    Dense dense_base(2, 2);
    Dense dense_opt(2, 2);
    ReLU relu;
    MSELoss mse;

    for (int i = 0; i < dense_base.weights()->value.size(); ++i) {
        const float v = static_cast<float>(i + 1) * 0.1f;
        dense_base.weights()->value.data[i] = v;
        dense_opt.weights()->value.data[i] = v;
    }
    for (int i = 0; i < dense_base.bias()->value.size(); ++i) {
        dense_base.bias()->value.data[i] = 0.05f;
        dense_opt.bias()->value.data[i] = 0.05f;
    }

    Node* xb = new LeafNode(X);
    Node* yb = new LeafNode(Y);
    Node* outb = dense_base.forward(xb);
    outb = relu.forward(outb);
    Node* lossb = mse.forward(outb, yb);
    safe_backward(lossb);

    std::vector<Node*> p_base;
    dense_base.parameters(p_base);
    Tensor gW_base = p_base[0]->grad.clone();
    Tensor gB_base = p_base[1]->grad.clone();
    const float loss_base = lossb->value.data[0];
    cleanup_graph(lossb, p_base);

    Node* xo = new LeafNode(X);
    Node* yo = new LeafNode(Y);
    Node* outo = dense_opt.forward(xo);
    outo = relu.forward(outo);
    Node* losso = mse.forward(outo, yo);
    Node* optimized = optimize_graph(losso);
    safe_backward(optimized);

    std::vector<Node*> p_opt;
    dense_opt.parameters(p_opt);
    const float loss_opt = optimized->value.data[0];

    bool grad_ok = true;
    for (int i = 0; i < p_opt[0]->grad.size(); ++i) {
        if (!approx(p_opt[0]->grad.data[i], gW_base.data[i], 1e-3f)) {
            grad_ok = false;
            break;
        }
    }
    for (int i = 0; i < p_opt[1]->grad.size() && grad_ok; ++i) {
        if (!approx(p_opt[1]->grad.data[i], gB_base.data[i], 1e-3f)) {
            grad_ok = false;
            break;
        }
    }

    cleanup_graph(optimized, p_opt);
    return approx(loss_base, loss_opt, 1e-5f) && grad_ok;
}

bool test_week6_rnn_overfit_tiny_sequence()
{
    Tensor X({2, 3, 1});
    X.data[0] = 0.0f; X.data[1] = 0.0f; X.data[2] = 0.0f;
    X.data[3] = 1.0f; X.data[4] = 1.0f; X.data[5] = 1.0f;

    Tensor Y({2, 1});
    Y.data[0] = 0.0f;
    Y.data[1] = 1.0f;

    SimpleRNN rnn(1, 4);
    Dense head(4, 1);
    MSELoss mse;
    SGD sgd(0.05f);

    Node* x_before = new LeafNode(X);
    Node* y_before = new LeafNode(Y);
    Node* out_before = rnn.forward(x_before);
    out_before = head.forward(out_before);
    Node* loss_before_n = mse.forward(out_before, y_before);
    const float before = loss_before_n->value.data[0];

    std::vector<Node*> keep_before;
    rnn.parameters(keep_before);
    head.parameters(keep_before);
    cleanup_graph(loss_before_n, keep_before);

    for (int epoch = 0; epoch < 300; ++epoch) {
        Node* x = new LeafNode(X);
        Node* y = new LeafNode(Y);
        Node* out = rnn.forward(x);
        out = head.forward(out);
        Node* loss = mse.forward(out, y);

        safe_backward(loss);

        std::vector<Node*> params;
        rnn.parameters(params);
        head.parameters(params);

        std::vector<Tensor*> pvals;
        std::vector<Tensor*> grads;
        pvals.reserve(params.size());
        grads.reserve(params.size());
        for (Node* p : params) {
            pvals.push_back(&p->value);
            grads.push_back(&p->grad);
        }

        sgd.step(pvals, grads);
        cleanup_graph(loss, params);
    }

    Node* x_after = new LeafNode(X);
    Node* y_after = new LeafNode(Y);
    Node* out_after = rnn.forward(x_after);
    out_after = head.forward(out_after);
    Node* loss_after_n = mse.forward(out_after, y_after);
    const float after = loss_after_n->value.data[0];

    std::vector<Node*> keep_after;
    rnn.parameters(keep_after);
    head.parameters(keep_after);
    cleanup_graph(loss_after_n, keep_after);

    return after < before * 0.3f;
}

bool test_week6_automodel_edge_detection_borderline_inputs()
{
    bool ok = true;

    {
        Tensor X({2, 1});
        X.data[0] = 0.0f;
        X.data[1] = 1.0f;
        Tensor Y({2, 1});
        Y.data[0] = 0.0f;
        Y.data[1] = 1.0f;

        AutoModel m;
        m.fit(X, Y, 2, 0.01f, 1);

        Node* x = new LeafNode(X);
        Node* out = m.forward(x);
        ok = ok && out->value.shape.size() == 2
                && out->value.shape[0] == 2
                && out->value.shape[1] == 1;

        std::vector<Node*> params;
        m.parameters(params);
        cleanup_graph(out, params);
    }

    {
        Tensor X({1, 1, 1});
        X.data[0] = 0.5f;
        Tensor Y({1, 16});
        for (int i = 0; i < Y.size(); ++i) {
            Y.data[i] = 0.0f;
        }

        AutoModel m;
        m.fit(X, Y, 2, 0.01f, 1);

        Node* x = new LeafNode(X);
        Node* out = m.forward(x);
        ok = ok && out->value.shape.size() == 2
                && out->value.shape[0] == 1
                && out->value.shape[1] == 16;

        std::vector<Node*> params;
        m.parameters(params);
        cleanup_graph(out, params);
    }

    {
        Tensor X({1, 1, 2, 2});
        X.data[0] = 0.0f;
        X.data[1] = 1.0f;
        X.data[2] = 1.0f;
        X.data[3] = 0.0f;
        Tensor Y({1, 1});
        Y.data[0] = 1.0f;

        AutoModel m;
        m.fit(X, Y, 2, 0.01f, 1);

        Node* x = new LeafNode(X);
        Node* out = m.forward(x);
        ok = ok && out->value.shape.size() == 2
                && out->value.shape[0] == 1
                && out->value.shape[1] == 1;

        std::vector<Node*> params;
        m.parameters(params);
        cleanup_graph(out, params);
    }

    return ok;
}

} // namespace

int main()
{
    std::cout << "=== Week 6 Test Suite ===\n";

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

    run("test_week6_conv_pool_backward", test_week6_conv_pool_backward);
    run("test_week6_embedding_backward", test_week6_embedding_backward);
    run("test_week6_ce_logits_label_smoothing", test_week6_ce_logits_label_smoothing);
    run("test_week6_csv_loader", test_week6_csv_loader);
    run("test_week6_image_loader_and_cnn_pipeline", test_week6_image_loader_and_cnn_pipeline);
    run("test_week6_overfit_small_cnn_2_samples_100_epochs", test_week6_overfit_small_cnn_2_samples_100_epochs);
    run("test_week6_conv_sanity_all_ones", test_week6_conv_sanity_all_ones);
    run("test_week6_batchnorm_train_eval_edge_correctness", test_week6_batchnorm_train_eval_edge_correctness);
    run("test_week6_dropout_mode_correctness", test_week6_dropout_mode_correctness);
    run("test_week6_graph_optimization_preserves_loss_and_gradients", test_week6_graph_optimization_preserves_loss_and_gradients);
    run("test_week6_rnn_overfit_tiny_sequence", test_week6_rnn_overfit_tiny_sequence);
    run("test_week6_automodel_edge_detection_borderline_inputs", test_week6_automodel_edge_detection_borderline_inputs);

    std::cout << "\nSummary: " << passed << "/" << total << " checks passed.\n";
    return (passed == total) ? 0 : 1;
}
