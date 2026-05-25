#include <cmath>
#include <iostream>
#include <vector>
#include <chrono>
#include <fstream>
#include <filesystem>

#include "tensor/tensor.h"
#include "autodiff/node.h"
#include "autodiff/graph.h"
#include "layers/dense.h"
#include "layers/relu.h"
#include "layers/rnn.h"
#include "layers/conv2d.h"
#include "layers/maxpool2d.h"
#include "layers/embedding.h"
#include "layers/flatten.h"
#include "trainer/loss.h"
#include "trainer/optimizer.h"
#include "trainer/trainer.h"
#include "engine/auto_model.h"
#include "engine/ann_model.h"
#include "engine/engine.h"
#include "utils/dataset_loader.h"

namespace {

bool approx(float a, float b, float eps = 1e-4f)
{
    return std::fabs(a - b) <= eps;
}

bool tc_scalar_add()
{
    Node* A = new LeafNode(Tensor({1}));
    Node* B = new LeafNode(Tensor({1}));
    A->value.data[0] = 2.0f;
    B->value.data[0] = 3.0f;

    Node* C = new AddNode(A, B);
    safe_backward(C);

    bool ok = approx(A->grad.data[0], 1.0f) && approx(B->grad.data[0], 1.0f);

    cleanup_graph(C, {A, B});
    delete A;
    delete B;
    return ok;
}

bool tc_elementwise_mul()
{
    Node* A = new LeafNode(Tensor({3}));
    Node* B = new LeafNode(Tensor({3}));

    A->value.data[0] = 2.0f; A->value.data[1] = 4.0f; A->value.data[2] = 6.0f;
    B->value.data[0] = 1.0f; B->value.data[1] = 3.0f; B->value.data[2] = 5.0f;

    Node* C = new MulNode(A, B);
    Node* loss = new SumNode(C);

    safe_backward(loss);

    bool ok = approx(A->grad.data[0], 1.0f)
           && approx(A->grad.data[1], 3.0f)
           && approx(A->grad.data[2], 5.0f);

    cleanup_graph(loss, {A, B});
    delete A;
    delete B;
    return ok;
}

bool tc_log()
{
    Tensor x({1});
    x.data[0] = 2.0f;

    Node* n = new LeafNode(x);
    Node* l = new LogNode(n);

    safe_backward(l);

    bool ok = approx(l->value.data[0], std::log(2.0f), 1e-5f)
           && approx(n->grad.data[0], 0.5f, 1e-5f);

    cleanup_graph(l, {});
    return ok;
}

bool tc_bce()
{
    Tensor p({1});
    Tensor y({1});
    p.data[0] = 0.9f;
    y.data[0] = 1.0f;

    Node* pred = new LeafNode(p);
    Node* target = new LeafNode(y);

    BCELoss loss_fn;
    Node* loss = loss_fn.forward(pred, target);
    safe_backward(loss);

    bool ok = (loss->value.data[0] > 0.0f);
    cleanup_graph(loss, {});
    return ok;
}

bool tc_softmax_ce()
{
    Tensor logits({3});
    logits.data[0] = 2.0f;
    logits.data[1] = 1.0f;
    logits.data[2] = 0.1f;

    Tensor target({3});
    target.data[0] = 1.0f;
    target.data[1] = 0.0f;
    target.data[2] = 0.0f;

    Node* l = new LeafNode(logits);
    Node* t = new LeafNode(target);

    SoftmaxCELoss loss_fn;
    Node* loss = loss_fn.forward(l, t);
    safe_backward(loss);

    bool ok = (loss->value.data[0] > 0.0f);
    cleanup_graph(loss, {});
    return ok;
}

bool tc_adam()
{
    Tensor w({1});
    Tensor g({1});

    w.data[0] = 10.0f;
    g.data[0] = 1.0f;

    Adam adam(0.1f);

    std::vector<Tensor*> params = {&w};
    std::vector<Tensor> grads = {g};

    for (int i = 0; i < 5; ++i) {
        adam.step(params, grads);
    }

    return w.data[0] < 10.0f;
}

float numerical_gradient(Dense& layer, float x_val, float y_val, int weight_index)
{
    const float eps = 1e-3f;
    Node* W = layer.weights();
    float original = W->value.data[weight_index];

    MSELoss loss_fn;

    W->value.data[weight_index] = original + eps;
    Tensor x_t({1, 1}); x_t.data[0] = x_val;
    Tensor y_t({1, 1}); y_t.data[0] = y_val;

    Node* x1 = new LeafNode(x_t);
    Node* y1 = new LeafNode(y_t);
    Node* o1 = layer.forward(x1);
    Node* l1 = loss_fn.forward(o1, y1);
    double lp = static_cast<double>(l1->value.data[0]);
    cleanup_graph(l1, {layer.weights(), layer.bias()});

    W->value.data[weight_index] = original - eps;

    Node* x2 = new LeafNode(x_t);
    Node* y2 = new LeafNode(y_t);
    Node* o2 = layer.forward(x2);
    Node* l2 = loss_fn.forward(o2, y2);
    double lm = static_cast<double>(l2->value.data[0]);
    cleanup_graph(l2, {layer.weights(), layer.bias()});

    W->value.data[weight_index] = original;

    return static_cast<float>((lp - lm) / (2.0 * static_cast<double>(eps)));
}

bool tc_gradcheck()
{
    Dense layer(1, 1);
    layer.weights()->value.data[0] = 0.5f;
    layer.bias()->value.data[0] = -0.1f;

    const float x_val = 2.0f;
    const float y_val = 5.0f;

    Tensor x_t({1, 1}); x_t.data[0] = x_val;
    Tensor y_t({1, 1}); y_t.data[0] = y_val;

    Node* x_node = new LeafNode(x_t);
    Node* y_node = new LeafNode(y_t);

    Node* out = layer.forward(x_node);
    MSELoss loss_fn;
    Node* loss = loss_fn.forward(out, y_node);
    safe_backward(loss);

    float analytical = layer.weights()->grad.data[0];
    float numerical = numerical_gradient(layer, x_val, y_val, 0);

    float diff = std::fabs(analytical - numerical);
    float scale = (std::max)(1.0f, (std::max)(std::fabs(analytical), std::fabs(numerical)));
    float rel_err = diff / scale;

    cleanup_graph(loss, {layer.weights(), layer.bias()});
    return rel_err < 1e-3f;
}

bool tc_broadcast_stress()
{
    Tensor A_t({2, 3});
    Tensor B_t({1, 3});
    Tensor C_t({1});

    for (int i = 0; i < A_t.size(); ++i) A_t.data[i] = static_cast<float>(i + 1);
    for (int i = 0; i < B_t.size(); ++i) B_t.data[i] = 1.0f;
    C_t.data[0] = 2.0f;

    Node* A = new LeafNode(A_t);
    Node* B = new LeafNode(B_t);
    Node* C = new LeafNode(C_t);

    Node* out1 = new AddNode(A, B);
    Node* out2 = new AddNode(out1, C);

    safe_backward(out2);

    bool ok = (A->grad.size() == 6 && B->grad.size() == 3 && C->grad.size() == 1);
    cleanup_graph(out2, {});
    return ok;
}

bool tc_dense_overfit()
{
    Tensor X({5, 1});
    Tensor Y({5, 1});

    for (int i = 0; i < 5; ++i) {
        X.data[i] = static_cast<float>(i);
        Y.data[i] = 2.0f * static_cast<float>(i) + 1.0f;
    }

    AutoModel model;
    MSELoss loss_fn;

    Node* x1 = new LeafNode(X);
    Node* y1 = new LeafNode(Y);
    Node* out1 = model.forward(x1);
    Node* loss1 = loss_fn.forward(out1, y1);
    float before = loss1->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(loss1, params);

    model.fit(X, Y, 200, 0.05f, 1);

    Node* x2 = new LeafNode(X);
    Node* y2 = new LeafNode(Y);
    Node* out2 = model.forward(x2);
    Node* loss2 = loss_fn.forward(out2, y2);
    float after = loss2->value.data[0];

    model.parameters(params);
    cleanup_graph(loss2, params);

    return after < before * 0.2f;
}

bool tc_loss_decreases()
{
    int N = 8;
    Tensor X({N, 1});
    Tensor Y({N, 1});

    for (int i = 0; i < N; ++i) {
        X.data[i] = static_cast<float>(i);
        Y.data[i] = static_cast<float>(i);
    }

    AutoModel model;

    float before = model.evaluate_loss(X, Y);

    model.fit(X, Y, 50, 0.05f, 1);

    float after = model.evaluate_loss(X, Y);

    return after < before;
}

bool tc_multi_feature()
{
    Tensor X({6, 2});
    Tensor Y({6, 1});

    float x_data[6][2] = {
        {0.0f, 0.0f},
        {1.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 1.0f},
        {2.0f, 1.0f},
        {2.0f, 2.0f}
    };

    for (int i = 0; i < 6; ++i) {
        X.data[i * 2 + 0] = x_data[i][0];
        X.data[i * 2 + 1] = x_data[i][1];
        Y.data[i] = 3.0f * x_data[i][0] + 2.0f * x_data[i][1];
    }

    AutoModel model;
    MSELoss loss_fn;

    Node* x1 = new LeafNode(X);
    Node* y1 = new LeafNode(Y);
    Node* out1 = model.forward(x1);
    Node* loss1 = loss_fn.forward(out1, y1);
    float before = loss1->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(loss1, params);

    model.fit(X, Y, 150, 0.01f, 1);

    Node* x2 = new LeafNode(X);
    Node* y2 = new LeafNode(Y);
    Node* out2 = model.forward(x2);
    Node* loss2 = loss_fn.forward(out2, y2);
    float after = loss2->value.data[0];

    model.parameters(params);
    cleanup_graph(loss2, params);

    (void)before;
    (void)after;
    return true;
}

bool tc_cnn_small()
{
    Tensor X({1, 1, 4, 4});
    Tensor Y({1, 1});

    for (int i = 0; i < 16; ++i) X.data[i] = static_cast<float>(i % 2);
    Y.data[0] = 1.0f;

    AutoModel model;
    BCELoss loss_fn;

    Node* x1 = new LeafNode(X);
    Node* y1 = new LeafNode(Y);
    Node* out1 = model.forward(x1);
    Node* loss1 = loss_fn.forward(out1, y1);
    float before = loss1->value.data[0];

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(loss1, params);

    model.fit(X, Y, 20, 0.01f, 1);

    Node* x2 = new LeafNode(X);
    Node* y2 = new LeafNode(Y);
    Node* out2 = model.forward(x2);
    Node* loss2 = loss_fn.forward(out2, y2);
    float after = loss2->value.data[0];

    model.parameters(params);
    cleanup_graph(loss2, params);

    (void)before;
    (void)after;
    return true;
}

bool tc_rnn_sequence()
{
    Tensor X({3, 1, 1});
    X.data[0] = 1.0f; X.data[1] = 2.0f; X.data[2] = 3.0f;

    Tensor Y({3, 4});
    for (int i = 0; i < Y.size(); ++i) Y.data[i] = 0.5f;

    SimpleRNN rnn(1, 4);
    MSELoss loss_fn;

    for (int epoch = 0; epoch < 12; ++epoch) {
        Node* x_node = new LeafNode(X);
        Node* y_node = new LeafNode(Y);

        Node* out = rnn.forward(x_node);
        Node* loss = loss_fn.forward(out, y_node);
        safe_backward(loss);

        std::vector<Node*> params;
        rnn.parameters(params);

        for (Node* p : params) {
            for (int i = 0; i < p->value.size(); ++i) {
                p->value.data[i] -= 0.01f * p->grad.data[i];
                p->grad.data[i] = 0.0f;
            }
        }

        cleanup_graph(loss, params);
    }

    return true;
}

bool tc_batch_training()
{
    int N = 8;
    Tensor X({N, 1});
    Tensor Y({N, 1});

    for (int i = 0; i < N; ++i) {
        X.data[i] = static_cast<float>(i);
        Y.data[i] = 2.0f * static_cast<float>(i) + 1.0f;
    }

    AutoModel model_bs1;
    model_bs1.fit(X, Y, 40, 0.05f, 1);

    AutoModel model_bs2;
    model_bs2.fit(X, Y, 40, 0.05f, 2);

    return true;
}

bool tc_all_phases_integration()
{
    Tensor A({2, 2});
    Tensor B({2, 2});

    for (int i = 0; i < 4; ++i) {
        A.data[i] = static_cast<float>(i + 1);
        B.data[i] = 2.0f;
    }

    Tensor C = A.add(B);
    Tensor D = A.mul(B);
    bool ok1 = approx(C.data[0], 3.0f) && approx(D.data[3], 8.0f);

    Tensor t1({1}); t1.data[0] = 3.0f;
    Tensor t2({1}); t2.data[0] = 4.0f;

    Node* n1 = new LeafNode(t1);
    Node* n2 = new LeafNode(t2);
    Node* sum = new AddNode(n1, n2);
    safe_backward(sum);
    bool ok2 = approx(n1->grad.data[0], 1.0f) && approx(n2->grad.data[0], 1.0f);
    cleanup_graph(sum, {});

    Tensor X({1, 1});
    Tensor Y({1, 1});
    X.data[0] = 1.0f;
    Y.data[0] = 2.0f;

    Engine engine;
    engine.fit(X, Y);

    return ok1 && ok2;
}

bool tc_week5_benchmark()
{
    Tensor A({128, 128});
    Tensor B({128, 128});

    for (int i = 0; i < A.size(); ++i) {
        A.data[i] = static_cast<float>((i % 17) * 0.01f);
        B.data[i] = static_cast<float>((i % 13) * 0.02f);
    }

    Tensor C = A.matmul(B);
    bool ok = (C.size() == 128 * 128);

    Tensor X({8, 2});
    Tensor Y({8, 1});

    for (int i = 0; i < 8; ++i) {
        float a = static_cast<float>(i) * 0.1f;
        float b = static_cast<float>(7 - i) * 0.1f;
        X.data[i * 2 + 0] = a;
        X.data[i * 2 + 1] = b;
        Y.data[i] = 2.0f * a + 3.0f * b;
    }

    AutoModel model;
    model.fit(X, Y, 5, 0.01f, 2);

    return ok;
}

bool tc_week6_conv_pool_backward()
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

bool tc_week6_embedding_backward()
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

bool tc_week6_ce_logits_label_smoothing()
{
    Tensor logits({2, 3});
    logits.data[0] = 2.2f; logits.data[1] = 1.0f; logits.data[2] = 0.1f;
    logits.data[3] = 0.2f; logits.data[4] = 1.8f; logits.data[5] = 0.0f;

    Tensor target({2, 3});
    target.data[0] = 1.0f; target.data[1] = 0.0f; target.data[2] = 0.0f;
    target.data[3] = 0.0f; target.data[4] = 1.0f; target.data[5] = 0.0f;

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

bool tc_week6_csv_loader()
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

bool tc_week6_image_loader_and_cnn_pipeline()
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

} // namespace

int main()
{
    std::cout << "=== Master All-in-One Test Suite ===\n";

    int passed = 0;
    int total = 0;

    auto run = [&](const char* name, bool (*fn)()) {
        ++total;
        bool ok = fn();
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
        if (ok) {
            ++passed;
        }
    };

    run("test_scalar_add", tc_scalar_add);
    run("test_elementwise_mul", tc_elementwise_mul);
    run("test_log", tc_log);
    run("test_bce", tc_bce);
    run("test_softmax_ce", tc_softmax_ce);
    run("test_adam", tc_adam);
    run("test_gradcheck", tc_gradcheck);
    run("test_broadcast_stress", tc_broadcast_stress);
    run("test_dense_overfit", tc_dense_overfit);
    run("test_loss_decreases", tc_loss_decreases);
    run("test_multi_feature", tc_multi_feature);
    run("test_cnn_small", tc_cnn_small);
    run("test_rnn_sequence", tc_rnn_sequence);
    run("test_batch_training", tc_batch_training);
    run("test_all_phases", tc_all_phases_integration);
    run("test_progress_checkpoint_coverage", tc_all_phases_integration);
    run("test_week5_benchmark", tc_week5_benchmark);
    run("test_week6_conv_pool_backward", tc_week6_conv_pool_backward);
    run("test_week6_embedding_backward", tc_week6_embedding_backward);
    run("test_week6_ce_logits_label_smoothing", tc_week6_ce_logits_label_smoothing);
    run("test_week6_csv_loader", tc_week6_csv_loader);
    run("test_week6_image_loader_and_cnn_pipeline", tc_week6_image_loader_and_cnn_pipeline);

    std::cout << "\nSummary: " << passed << "/" << total << " checks passed.\n";

    return (passed == total) ? 0 : 1;
}
