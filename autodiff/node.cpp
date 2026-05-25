#include "node.h"
#include <cassert>
#include <cmath>
#include <unordered_set>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <mutex>
#include <new>
#include <limits>

namespace {

constexpr std::size_t kNodePoolMaxPerSize = 8192;

std::unordered_map<std::size_t, std::vector<void*>>& node_free_lists()
{
    static std::unordered_map<std::size_t, std::vector<void*>> lists;
    return lists;
}

std::mutex& node_pool_mutex()
{
    static std::mutex m;
    return m;
}

} // namespace

void* Node::operator new(std::size_t sz)
{
    std::lock_guard<std::mutex> lock(node_pool_mutex());
    auto& bucket = node_free_lists()[sz];
    if (!bucket.empty()) {
        void* ptr = bucket.back();
        bucket.pop_back();
        return ptr;
    }

    char* raw = static_cast<char*>(::operator new(sz + sizeof(std::size_t)));
    *reinterpret_cast<std::size_t*>(raw) = sz;
    return raw + sizeof(std::size_t);
}

void Node::operator delete(void* ptr) noexcept
{
    if (ptr == nullptr) {
        return;
    }

    char* raw = static_cast<char*>(ptr) - sizeof(std::size_t);
    const std::size_t sz = *reinterpret_cast<std::size_t*>(raw);

    std::lock_guard<std::mutex> lock(node_pool_mutex());
    auto& bucket = node_free_lists()[sz];
    if (bucket.size() < kNodePoolMaxPerSize) {
        bucket.push_back(ptr);
    } else {
        ::operator delete(raw);
    }
}

void Node::operator delete(void* ptr, std::size_t sz) noexcept
{
    if (ptr == nullptr) {
        return;
    }

    (void)sz;
    Node::operator delete(ptr);
}

//
// ============================================================
// BASE
// ============================================================
//

Node::Node(const Tensor& val)
    : value(val), grad(val.shape, val.device)
{
    for (size_t i = 0; i < grad.size(); ++i)
        grad.data[i] = 0.0f;
}

//
// ============================================================
// LEAF
// ============================================================
//

LeafNode::LeafNode(const Tensor& val)
    : Node(val) {}

void LeafNode::backward() {}

//
// ============================================================
// ADD
// ============================================================
//

AddNode::AddNode(Node* a, Node* b)
    : Node(a->value.add(b->value))
{
    parents = {a, b};
}

void AddNode::backward()
{
    Node* left  = parents[0];
    Node* right = parents[1];

    const std::vector<int>& out_shape   = grad.shape;
    const std::vector<int>& left_shape  = left->value.shape;
    const std::vector<int>& right_shape = right->value.shape;

    int out_size = grad.size();

    auto compute_index = [](const std::vector<int>& shape,
                            const std::vector<int>& out_shape,
                            int flat_index)
    {
        std::vector<int> coords(out_shape.size());
        int temp = flat_index;

        // flat -> coordinates
        for (int i = (int)out_shape.size() - 1; i >= 0; --i) {
            coords[i] = temp % out_shape[i];
            temp /= out_shape[i];
        }

        // broadcast mapping
        int index = 0;
        int stride = 1;

        for (int i = (int)shape.size() - 1,
                 j = (int)out_shape.size() - 1;
             i >= 0; --i, --j)
        {
            int dim = (shape[i] == 1) ? 0 : coords[j];
            index += dim * stride;
            stride *= shape[i];
        }

        return index;
    };

    for (int i = 0; i < out_size; ++i)
    {
        float g = grad.data[i];

        int left_index  = compute_index(left_shape,  out_shape, i);
        int right_index = compute_index(right_shape, out_shape, i);

        left->grad.data[left_index]  += g;
        right->grad.data[right_index] += g;
    }
}
//
// ============================================================
// MUL
// ============================================================
//

MulNode::MulNode(Node* a, Node* b)
    : Node(a->value.mul(b->value))
{
    parents = {a, b};
}

void MulNode::backward()
{
    Node* left  = parents[0];
    Node* right = parents[1];

    const std::vector<int>& out_shape = grad.shape;
    const std::vector<int>& left_shape = left->value.shape;
    const std::vector<int>& right_shape = right->value.shape;

    auto compute_index = [](const std::vector<int>& shape,
                            const std::vector<int>& out_shape,
                            int flat_index)
    {
        std::vector<int> coords(out_shape.size());
        int temp = flat_index;

        for (int i = static_cast<int>(out_shape.size()) - 1; i >= 0; --i) {
            coords[i] = temp % out_shape[i];
            temp /= out_shape[i];
        }

        int index = 0;
        int stride = 1;

        for (int i = static_cast<int>(shape.size()) - 1,
                 j = static_cast<int>(out_shape.size()) - 1;
             i >= 0; --i, --j)
        {
            int dim = (shape[i] == 1) ? 0 : coords[j];
            index += dim * stride;
            stride *= shape[i];
        }

        return index;
    };

    for (int i = 0; i < grad.size(); ++i) {
        int left_index = compute_index(left_shape, out_shape, i);
        int right_index = compute_index(right_shape, out_shape, i);

        left->grad.data[left_index] +=
            right->value.data[right_index] * grad.data[i];

        right->grad.data[right_index] +=
            left->value.data[left_index] * grad.data[i];
    }
}

//
// ============================================================
// MATMUL
// ============================================================
//

MatMulNode::MatMulNode(Node* a, Node* b)
    : Node(a->value.matmul(b->value))
{
    parents = {a, b};
}

void MatMulNode::backward()
{
    Node* A = parents[0];
    Node* B = parents[1];

    const int m = A->value.shape[0];
    const int n = A->value.shape[1];
    const int p = B->value.shape[1];

    // dA = dOut * B^T
#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if((static_cast<long long>(m) * n * p) >= 262144)
#endif
    for (int i = 0; i < m; ++i) {
        for (int k = 0; k < n; ++k) {
            float sum = 0.0f;
            for (int j = 0; j < p; ++j)
                sum += grad.data[i * p + j] *
                       B->value.data[k * p + j];

            A->grad.data[i * n + k] += sum;
        }
    }

    // dB = A^T * dOut
#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if((static_cast<long long>(m) * n * p) >= 262144)
#endif
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < p; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < m; ++i)
                sum += A->value.data[i * n + k] *
                       grad.data[i * p + j];

            B->grad.data[k * p + j] += sum;
        }
    }
}

//
// ============================================================
// RELU
// ============================================================
//

ReLUNode::ReLUNode(Node* x)
    : Node(x->value)
{
    parents = {x};

    for (size_t i = 0; i < value.size(); ++i)
        value.data[i] = value.data[i] > 0 ? value.data[i] : 0.0f;
}

void ReLUNode::backward()
{
    for (size_t i = 0; i < grad.size(); ++i)
        parents[0]->grad.data[i] +=
            (parents[0]->value.data[i] > 0)
                ? grad.data[i]
                : 0.0f;
}

//
// ============================================================
// FUSED DENSE + RELU
// ============================================================
//

FusedDenseReLUNode::FusedDenseReLUNode(Node* input, Node* weights, Node* bias)
    : Node(Tensor({input->value.shape[0], weights->value.shape[1]}))
{
    assert(input != nullptr && weights != nullptr && bias != nullptr);
    assert(input->value.shape.size() == 2);
    assert(weights->value.shape.size() == 2);
    assert(bias->value.shape.size() == 2);
    assert(bias->value.shape[0] == 1);
    assert(input->value.shape[1] == weights->value.shape[0]);
    assert(bias->value.shape[1] == weights->value.shape[1]);

    parents = {input, weights, bias};

    const int m = input->value.shape[0];
    const int n = input->value.shape[1];
    const int p = weights->value.shape[1];

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            float sum = bias->value.data[j];
            for (int k = 0; k < n; ++k) {
                sum += input->value.data[i * n + k] *
                       weights->value.data[k * p + j];
            }
            value.data[i * p + j] = (sum > 0.0f) ? sum : 0.0f;
        }
    }
}

void FusedDenseReLUNode::backward()
{
    Node* input = parents[0];
    Node* weights = parents[1];
    Node* bias = parents[2];

    const int m = input->value.shape[0];
    const int n = input->value.shape[1];
    const int p = weights->value.shape[1];

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            const int out_idx = i * p + j;
            if (value.data[out_idx] <= 0.0f) {
                continue;
            }

            const float g = grad.data[out_idx];
            bias->grad.data[j] += g;

            for (int k = 0; k < n; ++k) {
                const int in_idx = i * n + k;
                const int w_idx = k * p + j;
                input->grad.data[in_idx] += g * weights->value.data[w_idx];
                weights->grad.data[w_idx] += g * input->value.data[in_idx];
            }
        }
    }
}

Conv2DNode::Conv2DNode(Node* input,
                       Node* weights,
                       Node* bias,
                       int s,
                       int p)
    : Node(Tensor(std::vector<int>{})),
      stride(s),
      padding(p)
{
    assert(input != nullptr && weights != nullptr && bias != nullptr);
    assert(input->value.shape.size() == 4);   // N,C,H,W
    assert(weights->value.shape.size() == 4); // OC,IC,KH,KW
    assert(bias->value.shape.size() == 1 || bias->value.shape.size() == 2);
    assert(stride > 0 && padding >= 0);

    const int n = input->value.shape[0];
    const int in_c = input->value.shape[1];
    const int in_h = input->value.shape[2];
    const int in_w = input->value.shape[3];

    const int out_c = weights->value.shape[0];
    const int w_in_c = weights->value.shape[1];
    const int k_h = weights->value.shape[2];
    const int k_w = weights->value.shape[3];

    assert(in_c == w_in_c);

    const int out_h = (in_h + 2 * padding - k_h) / stride + 1;
    const int out_w = (in_w + 2 * padding - k_w) / stride + 1;
    assert(out_h > 0 && out_w > 0);

    value = Tensor({n, out_c, out_h, out_w});
    grad = Tensor({n, out_c, out_h, out_w});
    parents = {input, weights, bias};

#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if((static_cast<long long>(n) * out_c * out_h * out_w) >= 8192)
#endif
    for (int ni = 0; ni < n; ++ni) {
        for (int oc = 0; oc < out_c; ++oc) {
            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    float sum = (bias->value.shape.size() == 1)
                        ? bias->value.data[oc]
                        : bias->value.data[oc];

                    for (int ic = 0; ic < in_c; ++ic) {
                        for (int kh = 0; kh < k_h; ++kh) {
                            for (int kw = 0; kw < k_w; ++kw) {
                                const int ih = oh * stride + kh - padding;
                                const int iw = ow * stride + kw - padding;
                                if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                    continue;
                                }

                                const int in_idx = ((ni * in_c + ic) * in_h + ih) * in_w + iw;
                                const int w_idx = ((oc * in_c + ic) * k_h + kh) * k_w + kw;
                                sum += input->value.data[in_idx] * weights->value.data[w_idx];
                            }
                        }
                    }

                    const int out_idx = ((ni * out_c + oc) * out_h + oh) * out_w + ow;
                    value.data[out_idx] = sum;
                }
            }
        }
    }
}

void Conv2DNode::backward()
{
    Node* input = parents[0];
    Node* weights = parents[1];
    Node* bias = parents[2];

    const int n = input->value.shape[0];
    const int in_c = input->value.shape[1];
    const int in_h = input->value.shape[2];
    const int in_w = input->value.shape[3];

    const int out_c = weights->value.shape[0];
    const int k_h = weights->value.shape[2];
    const int k_w = weights->value.shape[3];

    const int out_h = value.shape[2];
    const int out_w = value.shape[3];

#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if((static_cast<long long>(n) * out_c * out_h * out_w) >= 8192)
#endif
    for (int ni = 0; ni < n; ++ni) {
        for (int oc = 0; oc < out_c; ++oc) {
            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    const int out_idx = ((ni * out_c + oc) * out_h + oh) * out_w + ow;
                    const float go = grad.data[out_idx];

#if defined(GOD_USE_OPENMP)
#pragma omp atomic
#endif
                    bias->grad.data[oc] += go;

                    for (int ic = 0; ic < in_c; ++ic) {
                        for (int kh = 0; kh < k_h; ++kh) {
                            for (int kw = 0; kw < k_w; ++kw) {
                                const int ih = oh * stride + kh - padding;
                                const int iw = ow * stride + kw - padding;
                                if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) {
                                    continue;
                                }

                                const int in_idx = ((ni * in_c + ic) * in_h + ih) * in_w + iw;
                                const int w_idx = ((oc * in_c + ic) * k_h + kh) * k_w + kw;

#if defined(GOD_USE_OPENMP)
#pragma omp atomic
#endif
                                input->grad.data[in_idx] += go * weights->value.data[w_idx];

#if defined(GOD_USE_OPENMP)
#pragma omp atomic
#endif
                                weights->grad.data[w_idx] += go * input->value.data[in_idx];
                            }
                        }
                    }
                }
            }
        }
    }
}

MaxPool2DNode::MaxPool2DNode(Node* input, int k, int s)
    : Node(Tensor(std::vector<int>{})),
      kernel(k),
      stride(s)
{
    assert(input != nullptr);
    assert(input->value.shape.size() == 4); // N,C,H,W
    assert(kernel > 0 && stride > 0);

    const int n = input->value.shape[0];
    const int c = input->value.shape[1];
    const int h = input->value.shape[2];
    const int w = input->value.shape[3];

    const int out_h = (h - kernel) / stride + 1;
    const int out_w = (w - kernel) / stride + 1;
    assert(out_h > 0 && out_w > 0);

    value = Tensor({n, c, out_h, out_w});
    grad = Tensor({n, c, out_h, out_w});
    parents = {input};
    argmax_indices.assign(value.size(), -1);

#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if((static_cast<long long>(n) * c * out_h * out_w) >= 8192)
#endif
    for (int ni = 0; ni < n; ++ni) {
        for (int ci = 0; ci < c; ++ci) {
            for (int oh = 0; oh < out_h; ++oh) {
                for (int ow = 0; ow < out_w; ++ow) {
                    float best = std::numeric_limits<float>::lowest();
                    int best_idx = -1;

                    for (int kh = 0; kh < kernel; ++kh) {
                        for (int kw = 0; kw < kernel; ++kw) {
                            const int ih = oh * stride + kh;
                            const int iw = ow * stride + kw;
                            const int in_idx = ((ni * c + ci) * h + ih) * w + iw;
                            const float v = input->value.data[in_idx];
                            if (v > best) {
                                best = v;
                                best_idx = in_idx;
                            }
                        }
                    }

                    const int out_idx = ((ni * c + ci) * out_h + oh) * out_w + ow;
                    value.data[out_idx] = best;
                    argmax_indices[out_idx] = best_idx;
                }
            }
        }
    }
}

void MaxPool2DNode::backward()
{
    Node* input = parents[0];

    for (int out_idx = 0; out_idx < grad.size(); ++out_idx) {
        const int in_idx = argmax_indices[out_idx];
        if (in_idx >= 0) {
            input->grad.data[in_idx] += grad.data[out_idx];
        }
    }
}

EmbeddingNode::EmbeddingNode(Node* indices, Node* weights)
    : Node(Tensor(std::vector<int>{}))
{
    assert(indices != nullptr && weights != nullptr);
    assert(weights->value.shape.size() == 2); // vocab, dim

    const int vocab = weights->value.shape[0];
    const int dim = weights->value.shape[1];

    assert(indices->value.shape.size() == 2); // batch, seq
    const int batch = indices->value.shape[0];
    const int seq = indices->value.shape[1];

    value = Tensor({batch, seq, dim});
    grad = Tensor({batch, seq, dim});
    parents = {indices, weights};

    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            const int idx = static_cast<int>(indices->value.data[b * seq + s]);
            assert(idx >= 0 && idx < vocab);
            for (int d = 0; d < dim; ++d) {
                value.data[(b * seq + s) * dim + d] =
                    weights->value.data[idx * dim + d];
            }
        }
    }
}

void EmbeddingNode::backward()
{
    Node* indices = parents[0];
    Node* weights = parents[1];

    const int dim = weights->value.shape[1];
    const int batch = indices->value.shape[0];
    const int seq = indices->value.shape[1];

    for (int b = 0; b < batch; ++b) {
        for (int s = 0; s < seq; ++s) {
            const int idx = static_cast<int>(indices->value.data[b * seq + s]);
            for (int d = 0; d < dim; ++d) {
                weights->grad.data[idx * dim + d] +=
                    grad.data[(b * seq + s) * dim + d];
            }
        }
    }
}

FlattenNode::FlattenNode(Node* x)
    : Node(Tensor(std::vector<int>{})),
      original_shape(x->value.shape)
{
    assert(x != nullptr);
    assert(x->value.shape.size() >= 2);

    const int batch = x->value.shape[0];
    int feat = 1;
    for (size_t i = 1; i < x->value.shape.size(); ++i) {
        feat *= x->value.shape[i];
    }

    value = Tensor({batch, feat});
    grad = Tensor({batch, feat});
    parents = {x};

    for (int i = 0; i < value.size(); ++i) {
        value.data[i] = x->value.data[i];
    }
}

void FlattenNode::backward()
{
    Node* x = parents[0];
    for (int i = 0; i < grad.size(); ++i) {
        x->grad.data[i] += grad.data[i];
    }
}

ReshapeNode::ReshapeNode(Node* x, const std::vector<int>& new_shape)
    : Node(Tensor(std::vector<int>{})),
      original_shape(x->value.shape)
{
    assert(x != nullptr);

    int old_size = 1;
    for (int dim : x->value.shape) {
        old_size *= dim;
    }

    int new_size = 1;
    for (int dim : new_shape) {
        new_size *= dim;
    }

    assert(old_size == new_size && "ReshapeNode requires equal element count.");

    value = Tensor(new_shape);
    grad = Tensor(new_shape);
    parents = {x};

    for (int i = 0; i < old_size; ++i) {
        value.data[i] = x->value.data[i];
    }
}

void ReshapeNode::backward()
{
    Node* x = parents[0];
    for (int i = 0; i < grad.size(); ++i) {
        x->grad.data[i] += grad.data[i];
    }
}

CrossEntropyWithLogitsNode::CrossEntropyWithLogitsNode(Node* logits,
                                                       Node* target,
                                                       float smoothing)
    : Node(Tensor({1})),
      batch_size(1),
      class_count(0),
      label_smoothing(smoothing)
{
    assert(logits != nullptr && target != nullptr);
    assert(logits->value.shape == target->value.shape);

    parents = {logits, target};

    if (logits->value.shape.size() == 1) {
        batch_size = 1;
        class_count = logits->value.shape[0];
    } else if (logits->value.shape.size() == 2) {
        batch_size = logits->value.shape[0];
        class_count = logits->value.shape[1];
    } else {
        assert(false && "CrossEntropyWithLogits expects [C] or [N,C].");
        return;
    }

    softmax.resize(logits->value.size());

    float loss_sum = 0.0f;
    const float smooth = std::max(0.0f, std::min(label_smoothing, 0.99f));
    const float uniform = smooth / static_cast<float>(class_count);

    for (int b = 0; b < batch_size; ++b) {
        const int row_off = b * class_count;

        float row_max = logits->value.data[row_off];
        for (int c = 1; c < class_count; ++c) {
            row_max = std::max(row_max, logits->value.data[row_off + c]);
        }

        float row_sum = 0.0f;
        for (int c = 0; c < class_count; ++c) {
            const float ex = std::exp(logits->value.data[row_off + c] - row_max);
            softmax[row_off + c] = ex;
            row_sum += ex;
        }

        for (int c = 0; c < class_count; ++c) {
            softmax[row_off + c] /= row_sum;
        }

        for (int c = 0; c < class_count; ++c) {
            const float target_v = target->value.data[row_off + c];
            const float smoothed = (1.0f - smooth) * target_v + uniform;
            loss_sum -= smoothed * std::log(std::max(softmax[row_off + c], 1e-12f));
        }
    }

    value.data[0] = loss_sum / static_cast<float>(batch_size);
}

void CrossEntropyWithLogitsNode::backward()
{
    Node* logits = parents[0];
    Node* target = parents[1];

    const float smooth = std::max(0.0f, std::min(label_smoothing, 0.99f));
    const float uniform = smooth / static_cast<float>(class_count);
    const float scale = grad.data[0] / static_cast<float>(batch_size);

    for (int b = 0; b < batch_size; ++b) {
        const int row_off = b * class_count;
        for (int c = 0; c < class_count; ++c) {
            const float target_v = target->value.data[row_off + c];
            const float smoothed = (1.0f - smooth) * target_v + uniform;
            logits->grad.data[row_off + c] += (softmax[row_off + c] - smoothed) * scale;
        }
    }
}

//
// ============================================================
// LOG
// ============================================================
//

LogNode::LogNode(Node* x)
    : Node(Tensor(x->value.shape))
{
    parents.push_back(x);

    for (size_t i = 0; i < x->value.size(); ++i)
        value.data[i] = std::log(x->value.data[i]);
}

void LogNode::backward()
{
    Node* x = parents[0];

    for (size_t i = 0; i < x->value.size(); ++i)
        x->grad.data[i] +=
            grad.data[i] / x->value.data[i];
}

//
// ============================================================
// EXP
// ============================================================
//

ExpNode::ExpNode(Node* x)
    : Node(Tensor(x->value.shape))
{
    parents.push_back(x);

    for (size_t i = 0; i < x->value.size(); ++i)
        value.data[i] = std::exp(x->value.data[i]);
}

void ExpNode::backward()
{
    Node* x = parents[0];

    for (size_t i = 0; i < x->value.size(); ++i)
        x->grad.data[i] +=
            grad.data[i] * value.data[i];
}

//
// ============================================================
// INDEXED MUL NODE (Conv)
// ============================================================
//

IndexedMulNode::IndexedMulNode(Node* input,
                               Node* weight,
                               int input_index,
                               int weight_index)
    : Node(Tensor({1})),
      input_index(input_index),
      weight_index(weight_index)
{
    parents = {input, weight};

    value.data[0] =
        input->value.data[input_index] *
        weight->value.data[weight_index];
}

void IndexedMulNode::backward()
{
    Node* input = parents[0];
    Node* weight = parents[1];

    input->grad.data[input_index] +=
        weight->value.data[weight_index] * grad.data[0];

    weight->grad.data[weight_index] +=
        input->value.data[input_index] * grad.data[0];
}

//
// ============================================================
// TANH NODE (RNN)
// ============================================================
//

TanhNode::TanhNode(Node* x)
    : Node(Tensor(x->value.shape))
{
    parents.push_back(x);

    for (size_t i = 0; i < x->value.size(); ++i)
        value.data[i] = std::tanh(x->value.data[i]);
}

void TanhNode::backward()
{
    Node* x = parents[0];

    for (size_t i = 0; i < value.size(); ++i) {
        float t = value.data[i];
        x->grad.data[i] +=
            grad.data[i] * (1.0f - t * t);
    }
}
//
// ============================================================
// SUM NODE
// ============================================================
//

SumNode::SumNode(Node* x)
    : Node(Tensor({1}))
{
    parents.push_back(x);

    const int n = static_cast<int>(x->value.size());
    float s = 0.0f;
#if defined(GOD_USE_OPENMP)
#pragma omp parallel for reduction(+:s) schedule(static) if(static_cast<long long>(n) >= 16384)
#endif
    for (int i = 0; i < n; ++i)
        s += x->value.data[i];

    value.data[0] = s;
}

void SumNode::backward()
{
    Node* x = parents[0];
    const int n = static_cast<int>(x->value.size());

#if defined(GOD_USE_OPENMP)
#pragma omp parallel for schedule(static) if(static_cast<long long>(n) >= 16384)
#endif
    for (int i = 0; i < n; ++i)
        x->grad.data[i] += grad.data[0];
}

//
// ============================================================
// SAFE BACKWARD
// ============================================================
//

static void build_topo(Node* node,
                       std::unordered_set<Node*>& visited,
                       std::vector<Node*>& topo)
{
    if (!node || visited.count(node))
        return;

    visited.insert(node);

    for (auto parent : node->parents)
        build_topo(parent, visited, topo);

    topo.push_back(node);
}

namespace {

bool is_scalar_leaf(Node* node, float* value_out = nullptr)
{
    if (dynamic_cast<LeafNode*>(node) == nullptr) {
        return false;
    }
    if (node->value.size() != 1) {
        return false;
    }
    if (value_out) {
        *value_out = node->value.data[0];
    }
    return true;
}

bool is_near(float v, float target)
{
    return std::fabs(v - target) <= 1e-6f;
}

bool match_dense_add(Node* node, Node*& input, Node*& weights, Node*& bias)
{
    auto* add = dynamic_cast<AddNode*>(node);
    if (!add || add->parents.size() != 2) {
        return false;
    }

    Node* left = add->parents[0];
    Node* right = add->parents[1];

    auto* mm_left = dynamic_cast<MatMulNode*>(left);
    auto* mm_right = dynamic_cast<MatMulNode*>(right);

    MatMulNode* mm = nullptr;
    Node* bias_candidate = nullptr;

    if (mm_left) {
        mm = mm_left;
        bias_candidate = right;
    } else if (mm_right) {
        mm = mm_right;
        bias_candidate = left;
    } else {
        return false;
    }

    if (mm->parents.size() != 2) {
        return false;
    }

    if (bias_candidate->value.shape.size() != 2 ||
        bias_candidate->value.shape[0] != 1) {
        return false;
    }

    input = mm->parents[0];
    weights = mm->parents[1];
    bias = bias_candidate;

    if (input->value.shape.size() != 2 || weights->value.shape.size() != 2) {
        return false;
    }
    if (input->value.shape[1] != weights->value.shape[0]) {
        return false;
    }
    if (bias->value.shape[1] != weights->value.shape[1]) {
        return false;
    }

    return true;
}

Node* optimize_graph_impl(Node* node,
                          std::unordered_map<Node*, Node*>& memo)
{
    if (!node) {
        return nullptr;
    }

    auto found = memo.find(node);
    if (found != memo.end()) {
        return found->second;
    }

    // Leaves are already canonical constants/inputs.
    if (dynamic_cast<LeafNode*>(node) != nullptr) {
        memo[node] = node;
        return node;
    }

    std::vector<Node*> optimized_parents;
    optimized_parents.reserve(node->parents.size());
    for (Node* parent : node->parents) {
        optimized_parents.push_back(optimize_graph_impl(parent, memo));
    }

    Node* optimized = node;

    if (dynamic_cast<ReLUNode*>(node) != nullptr && optimized_parents.size() == 1) {
        Node* fused_input = nullptr;
        Node* fused_weights = nullptr;
        Node* fused_bias = nullptr;

        if (match_dense_add(optimized_parents[0], fused_input, fused_weights, fused_bias)) {
            optimized = new FusedDenseReLUNode(fused_input, fused_weights, fused_bias);
        } else if (optimized_parents[0] != node->parents[0]) {
            optimized = new ReLUNode(optimized_parents[0]);
        }
    } else if (dynamic_cast<AddNode*>(node) != nullptr && optimized_parents.size() == 2) {
        Node* a = optimized_parents[0];
        Node* b = optimized_parents[1];

        float scalar = 0.0f;
        if (is_scalar_leaf(a, &scalar) && is_near(scalar, 0.0f)) {
            optimized = b;
        } else if (is_scalar_leaf(b, &scalar) && is_near(scalar, 0.0f)) {
            optimized = a;
        } else if (dynamic_cast<LeafNode*>(a) && dynamic_cast<LeafNode*>(b)) {
            optimized = new LeafNode(a->value.add(b->value));
        } else if (a != node->parents[0] || b != node->parents[1]) {
            optimized = new AddNode(a, b);
        }
    } else if (dynamic_cast<MulNode*>(node) != nullptr && optimized_parents.size() == 2) {
        Node* a = optimized_parents[0];
        Node* b = optimized_parents[1];

        float scalar = 0.0f;
        if (is_scalar_leaf(a, &scalar) && is_near(scalar, 0.0f)) {
            optimized = a;
        } else if (is_scalar_leaf(b, &scalar) && is_near(scalar, 0.0f)) {
            optimized = b;
        } else if (is_scalar_leaf(a, &scalar) && is_near(scalar, 1.0f)) {
            optimized = b;
        } else if (is_scalar_leaf(b, &scalar) && is_near(scalar, 1.0f)) {
            optimized = a;
        } else if (dynamic_cast<LeafNode*>(a) && dynamic_cast<LeafNode*>(b)) {
            optimized = new LeafNode(a->value.mul(b->value));
        } else if (a != node->parents[0] || b != node->parents[1]) {
            optimized = new MulNode(a, b);
        }
    } else if (dynamic_cast<MatMulNode*>(node) != nullptr && optimized_parents.size() == 2) {
        if (optimized_parents[0] != node->parents[0] || optimized_parents[1] != node->parents[1]) {
            optimized = new MatMulNode(optimized_parents[0], optimized_parents[1]);
        }
    } else if (dynamic_cast<LogNode*>(node) != nullptr && optimized_parents.size() == 1) {
        if (dynamic_cast<LeafNode*>(optimized_parents[0])) {
            Tensor folded = optimized_parents[0]->value.clone();
            optimized = new LeafNode(folded);
            for (int i = 0; i < optimized->value.size(); ++i) {
                optimized->value.data[i] = std::log(optimized_parents[0]->value.data[i]);
            }
        } else if (optimized_parents[0] != node->parents[0]) {
            optimized = new LogNode(optimized_parents[0]);
        }
    } else if (dynamic_cast<ExpNode*>(node) != nullptr && optimized_parents.size() == 1) {
        if (dynamic_cast<LeafNode*>(optimized_parents[0])) {
            Tensor folded = optimized_parents[0]->value.clone();
            optimized = new LeafNode(folded);
            for (int i = 0; i < optimized->value.size(); ++i) {
                optimized->value.data[i] = std::exp(optimized_parents[0]->value.data[i]);
            }
        } else if (optimized_parents[0] != node->parents[0]) {
            optimized = new ExpNode(optimized_parents[0]);
        }
    } else if (dynamic_cast<SumNode*>(node) != nullptr && optimized_parents.size() == 1) {
        if (dynamic_cast<LeafNode*>(optimized_parents[0])) {
            optimized = new SumNode(optimized_parents[0]);
        } else if (optimized_parents[0] != node->parents[0]) {
            optimized = new SumNode(optimized_parents[0]);
        }
    }

    memo[node] = optimized;
    return optimized;
}

} // namespace

void collect_graph_nodes(Node* root,
                         std::vector<Node*>& out_nodes)
{
    build_execution_order(root, out_nodes);
}

Node* optimize_graph(Node* root)
{
    std::unordered_map<Node*, Node*> memo;
    memo.reserve(256);
    return optimize_graph_impl(root, memo);
}

void safe_backward(Node* loss)
{
    std::vector<Node*> topo;
    build_execution_order(loss, topo);
    safe_backward_with_order(loss, topo);
}

void build_execution_order(Node* root, std::vector<Node*>& topo)
{
    topo.clear();
    std::unordered_set<Node*> visited;
    build_topo(root, visited, topo);
}

void safe_backward_with_order(Node* loss, const std::vector<Node*>& topo)
{
    if (!loss) {
        return;
    }

    for (Node* node : topo)
        for (size_t i = 0; i < node->grad.size(); ++i)
            node->grad.data[i] = 0.0f;

    if (loss->grad.size() > 0)
        loss->grad.data[0] = 1.0f;

    for (size_t i = topo.size(); i-- > 0;)
        topo[i]->backward();
}

//
// ============================================================
// CLEANUP GRAPH
// ============================================================
//
void cleanup_graph(Node* root,
                   const std::vector<Node*>& keep_alive)
{
    std::unordered_set<Node*> visited;
    std::vector<Node*> topo;

    build_topo(root, visited, topo);

    std::unordered_set<Node*> keep_alive_reachable;
    keep_alive_reachable.reserve(keep_alive.size());
    for (Node* node : keep_alive) {
        if (visited.count(node)) {
            keep_alive_reachable.insert(node);
        }
    }

    // Delete in reverse topo order (safer)
    for (size_t i = topo.size(); i-- > 0;) {

        Node* node = topo[i];

        const bool keep = keep_alive_reachable.count(node) > 0;

        if (!keep) {
            delete node;
        }
    }
}
