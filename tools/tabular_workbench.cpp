#include "tabular_workbench.h"

#include "../autodiff/node.h"
#include "../engine/sequential.h"
#include "../layers/dense.h"
#include "../layers/dense_relu.h"
#include "../tools/graph_exporter.h"
#include "../tools/plotter.h"
#include "../trainer/trainer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace webtrain {
namespace {

struct TabularData {
    std::vector<std::vector<float>> features;
    std::vector<float> regression_targets;
    std::vector<int> class_targets;
    std::vector<std::string> feature_names;
    std::vector<std::string> class_names;
    bool classification = false;
};

struct SplitData {
    Tensor train_x;
    Tensor train_y;
    Tensor val_x;
    Tensor val_y;
    std::vector<std::vector<float>> train_features;
    std::vector<std::vector<float>> val_features;
    std::vector<int> train_labels;
    std::vector<int> val_labels;
    std::vector<float> train_targets;
    std::vector<float> val_targets;
    std::vector<float> means;
    std::vector<float> stds;
};

struct CandidateOutcome {
    std::string name;
    float train_metric = 0.0f;
    float validation_metric = 0.0f;
    std::vector<float> loss_history;
};

std::string trim(const std::string& value)
{
    std::size_t start = 0;
    while (start < value.size() &&
           std::isspace(static_cast<unsigned char>(value[start]))) {
        ++start;
    }

    std::size_t end = value.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }

    return value.substr(start, end - start);
}

bool try_parse_float(const std::string& text, float& out)
{
    std::string cleaned = trim(text);
    if (cleaned.empty()) {
        return false;
    }

    char* end = nullptr;
    const float value = std::strtof(cleaned.c_str(), &end);
    if (end == cleaned.c_str() || *end != '\0') {
        return false;
    }

    out = value;
    return true;
}

std::vector<std::string> parse_csv_line(const std::string& line)
{
    std::vector<std::string> cells;
    std::string current;
    bool in_quotes = false;

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];

        if (ch == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                current.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
            continue;
        }

        if (ch == ',' && !in_quotes) {
            cells.push_back(trim(current));
            current.clear();
            continue;
        }

        current.push_back(ch);
    }

    cells.push_back(trim(current));
    return cells;
}

std::vector<std::vector<std::string>> parse_csv_rows(const std::string& csv_text)
{
    std::vector<std::vector<std::string>> rows;
    std::stringstream stream(csv_text);
    std::string line;

    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (trim(line).empty()) {
            continue;
        }
        rows.push_back(parse_csv_line(line));
    }

    return rows;
}

bool should_treat_as_classification(const std::vector<std::string>& raw_targets)
{
    if (raw_targets.size() < 3) {
        return false;
    }

    std::set<std::string> unique_targets(raw_targets.begin(), raw_targets.end());
    if (unique_targets.size() <= 1) {
        return false;
    }

    bool all_numeric = true;
    bool all_integer_like = true;
    for (const std::string& raw : raw_targets) {
        float parsed = 0.0f;
        if (!try_parse_float(raw, parsed)) {
            all_numeric = false;
            all_integer_like = false;
            break;
        }

        if (std::fabs(parsed - std::round(parsed)) > 1e-5f) {
            all_integer_like = false;
        }
    }

    if (!all_numeric) {
        return true;
    }

    const std::size_t unique_count = unique_targets.size();
    const std::size_t max_reasonable_classes =
        std::max<std::size_t>(2, std::min<std::size_t>(20, raw_targets.size() / 3));

    return all_integer_like && unique_count >= 2 && unique_count <= max_reasonable_classes;
}

TabularData parse_tabular_data(const std::string& csv_text, bool has_header)
{
    const std::vector<std::vector<std::string>> rows = parse_csv_rows(csv_text);
    if (rows.size() < 2) {
        throw std::runtime_error("CSV must contain a header or at least two rows of data.");
    }

    std::vector<std::string> header;
    std::size_t data_start = 0;
    if (has_header) {
        header = rows.front();
        data_start = 1;
    }

    const std::size_t column_count = rows[data_start].size();
    if (column_count < 2) {
        throw std::runtime_error("CSV needs at least one feature column and one target column.");
    }

    for (std::size_t i = data_start; i < rows.size(); ++i) {
        if (rows[i].size() != column_count) {
            throw std::runtime_error("CSV rows have inconsistent column counts.");
        }
    }

    TabularData out;
    out.feature_names.reserve(column_count - 1);
    if (!header.empty()) {
        for (std::size_t i = 0; i + 1 < header.size(); ++i) {
            out.feature_names.push_back(header[i].empty()
                ? ("feature_" + std::to_string(i + 1))
                : header[i]);
        }
    } else {
        for (std::size_t i = 0; i + 1 < column_count; ++i) {
            out.feature_names.push_back("feature_" + std::to_string(i + 1));
        }
    }

    std::vector<std::string> raw_targets;
    for (std::size_t row_idx = data_start; row_idx < rows.size(); ++row_idx) {
        const std::vector<std::string>& row = rows[row_idx];
        std::vector<float> feature_row(column_count - 1, 0.0f);

        for (std::size_t col = 0; col + 1 < column_count; ++col) {
            float parsed = 0.0f;
            if (!try_parse_float(row[col], parsed)) {
                throw std::runtime_error(
                    "Only numeric feature columns are supported right now. "
                    "Found a non-numeric value in column " + std::to_string(col + 1) + ".");
            }
            feature_row[col] = parsed;
        }

        out.features.push_back(std::move(feature_row));
        raw_targets.push_back(row.back());
    }

    out.classification = should_treat_as_classification(raw_targets);

    if (out.classification) {
        std::unordered_map<std::string, int> class_to_index;
        for (const std::string& raw : raw_targets) {
            auto it = class_to_index.find(raw);
            if (it == class_to_index.end()) {
                const int next_index = static_cast<int>(out.class_names.size());
                class_to_index.emplace(raw, next_index);
                out.class_names.push_back(raw);
                out.class_targets.push_back(next_index);
            } else {
                out.class_targets.push_back(it->second);
            }
        }

        if (out.class_names.size() < 2) {
            throw std::runtime_error("Classification needs at least two target classes.");
        }
    } else {
        out.regression_targets.reserve(raw_targets.size());
        for (const std::string& raw : raw_targets) {
            float parsed = 0.0f;
            if (!try_parse_float(raw, parsed)) {
                throw std::runtime_error("Regression target column must be numeric.");
            }
            out.regression_targets.push_back(parsed);
        }
    }

    return out;
}

std::vector<int> shuffled_indices(int count)
{
    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(indices.begin(), indices.end(), rng);
    return indices;
}

void build_train_val_indices(const TabularData& data,
                             std::vector<int>& train_indices,
                             std::vector<int>& val_indices)
{
    train_indices.clear();
    val_indices.clear();

    if (data.classification) {
        std::map<int, std::vector<int>> by_class;
        for (int i = 0; i < static_cast<int>(data.class_targets.size()); ++i) {
            by_class[data.class_targets[i]].push_back(i);
        }

        std::mt19937 rng(42);
        for (auto& entry : by_class) {
            std::vector<int>& class_indices = entry.second;
            std::shuffle(class_indices.begin(), class_indices.end(), rng);

            int val_count = static_cast<int>(class_indices.size() / 5);
            if (class_indices.size() > 1) {
                val_count = std::max(1, val_count);
            }
            if (val_count >= static_cast<int>(class_indices.size())) {
                val_count = static_cast<int>(class_indices.size()) - 1;
            }

            for (int i = 0; i < val_count; ++i) {
                val_indices.push_back(class_indices[i]);
            }
            for (int i = val_count; i < static_cast<int>(class_indices.size()); ++i) {
                train_indices.push_back(class_indices[i]);
            }
        }
    } else {
        const std::vector<int> indices = shuffled_indices(static_cast<int>(data.features.size()));
        int val_count = std::max(1, static_cast<int>(indices.size() / 5));
        if (val_count >= static_cast<int>(indices.size())) {
            val_count = static_cast<int>(indices.size()) - 1;
        }

        val_indices.assign(indices.begin(), indices.begin() + val_count);
        train_indices.assign(indices.begin() + val_count, indices.end());
    }

    if (train_indices.empty() || val_indices.empty()) {
        throw std::runtime_error("Dataset is too small for training and validation split.");
    }
}

std::vector<float> compute_feature_means(const TabularData& data,
                                         const std::vector<int>& indices)
{
    const int feature_count = static_cast<int>(data.feature_names.size());
    std::vector<float> means(feature_count, 0.0f);

    for (int row : indices) {
        for (int col = 0; col < feature_count; ++col) {
            means[col] += data.features[row][col];
        }
    }

    for (float& mean : means) {
        mean /= static_cast<float>(indices.size());
    }

    return means;
}

std::vector<float> compute_feature_stds(const TabularData& data,
                                        const std::vector<int>& indices,
                                        const std::vector<float>& means)
{
    const int feature_count = static_cast<int>(data.feature_names.size());
    std::vector<float> stds(feature_count, 0.0f);

    for (int row : indices) {
        for (int col = 0; col < feature_count; ++col) {
            const float diff = data.features[row][col] - means[col];
            stds[col] += diff * diff;
        }
    }

    for (float& std_dev : stds) {
        std_dev = std::sqrt(std_dev / static_cast<float>(indices.size()));
        if (std_dev < 1e-6f) {
            std_dev = 1.0f;
        }
    }

    return stds;
}

Tensor build_feature_tensor(const TabularData& data,
                            const std::vector<int>& indices,
                            const std::vector<float>& means,
                            const std::vector<float>& stds)
{
    const int rows = static_cast<int>(indices.size());
    const int cols = static_cast<int>(data.feature_names.size());

    Tensor tensor({rows, cols});
    for (int i = 0; i < rows; ++i) {
        const int row_index = indices[i];
        for (int j = 0; j < cols; ++j) {
            tensor.data[i * cols + j] =
                (data.features[row_index][j] - means[j]) / stds[j];
        }
    }
    return tensor;
}

Tensor build_target_tensor(const TabularData& data, const std::vector<int>& indices)
{
    const int rows = static_cast<int>(indices.size());

    if (data.classification) {
        const int classes = static_cast<int>(data.class_names.size());
        Tensor target({rows, classes});
        for (int i = 0; i < rows; ++i) {
            const int cls = data.class_targets[indices[i]];
            for (int c = 0; c < classes; ++c) {
                target.data[i * classes + c] = 0.0f;
            }
            target.data[i * classes + cls] = 1.0f;
        }
        return target;
    }

    Tensor target({rows, 1});
    for (int i = 0; i < rows; ++i) {
        target.data[i] = data.regression_targets[indices[i]];
    }
    return target;
}

std::vector<std::vector<float>> build_feature_matrix(const TabularData& data,
                                                     const std::vector<int>& indices,
                                                     const std::vector<float>& means,
                                                     const std::vector<float>& stds)
{
    std::vector<std::vector<float>> matrix;
    matrix.reserve(indices.size());

    for (int row_index : indices) {
        std::vector<float> row(data.feature_names.size(), 0.0f);
        for (int col = 0; col < static_cast<int>(data.feature_names.size()); ++col) {
            row[col] = (data.features[row_index][col] - means[col]) / stds[col];
        }
        matrix.push_back(std::move(row));
    }

    return matrix;
}

std::vector<int> build_class_vector(const TabularData& data,
                                    const std::vector<int>& indices)
{
    std::vector<int> labels;
    labels.reserve(indices.size());
    for (int row_index : indices) {
        labels.push_back(data.class_targets[row_index]);
    }
    return labels;
}

std::vector<float> build_regression_vector(const TabularData& data,
                                           const std::vector<int>& indices)
{
    std::vector<float> values;
    values.reserve(indices.size());
    for (int row_index : indices) {
        values.push_back(data.regression_targets[row_index]);
    }
    return values;
}

SplitData build_split_data(const TabularData& data)
{
    std::vector<int> train_indices;
    std::vector<int> val_indices;
    build_train_val_indices(data, train_indices, val_indices);

    SplitData split;
    split.means = compute_feature_means(data, train_indices);
    split.stds = compute_feature_stds(data, train_indices, split.means);
    split.train_x = build_feature_tensor(data, train_indices, split.means, split.stds);
    split.train_y = build_target_tensor(data, train_indices);
    split.val_x = build_feature_tensor(data, val_indices, split.means, split.stds);
    split.val_y = build_target_tensor(data, val_indices);
    split.train_features = build_feature_matrix(data, train_indices, split.means, split.stds);
    split.val_features = build_feature_matrix(data, val_indices, split.means, split.stds);
    if (data.classification) {
        split.train_labels = build_class_vector(data, train_indices);
        split.val_labels = build_class_vector(data, val_indices);
    } else {
        split.train_targets = build_regression_vector(data, train_indices);
        split.val_targets = build_regression_vector(data, val_indices);
    }
    return split;
}

float argmax_row(const float* row_ptr, int size)
{
    int best_index = 0;
    float best_value = row_ptr[0];
    for (int i = 1; i < size; ++i) {
        if (row_ptr[i] > best_value) {
            best_value = row_ptr[i];
            best_index = i;
        }
    }
    return static_cast<float>(best_index);
}

float dot_product(const std::vector<float>& a,
                  const std::vector<float>& b)
{
    float value = 0.0f;
    for (int i = 0; i < static_cast<int>(a.size()); ++i) {
        value += a[i] * b[i];
    }
    return value;
}

float squared_distance(const std::vector<float>& a,
                       const std::vector<float>& b)
{
    float value = 0.0f;
    for (int i = 0; i < static_cast<int>(a.size()); ++i) {
        const float diff = a[i] - b[i];
        value += diff * diff;
    }
    return value;
}

std::vector<float> softmax_scores(const std::vector<float>& logits)
{
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(logits.size(), 0.0f);
    float sum = 0.0f;
    for (int i = 0; i < static_cast<int>(logits.size()); ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }
    if (sum <= 0.0f) {
        return probs;
    }
    for (float& value : probs) {
        value /= sum;
    }
    return probs;
}

int argmax_vector(const std::vector<float>& values)
{
    return static_cast<int>(std::distance(
        values.begin(),
        std::max_element(values.begin(), values.end())));
}

std::string json_escape(const std::string& value);

class ClassicalModel {
public:
    virtual ~ClassicalModel() = default;

    virtual bool supports_classification() const = 0;
    virtual bool supports_regression() const = 0;

    virtual void fit_classification(const std::vector<std::vector<float>>&,
                                    const std::vector<int>&,
                                    int,
                                    int)
    {
        throw std::runtime_error("Classification is not supported by this model.");
    }

    virtual void fit_regression(const std::vector<std::vector<float>>&,
                                const std::vector<float>&,
                                int)
    {
        throw std::runtime_error("Regression is not supported by this model.");
    }

    virtual int predict_class(const std::vector<float>&) const
    {
        throw std::runtime_error("Classification is not supported by this model.");
    }

    virtual float predict_value(const std::vector<float>&) const
    {
        throw std::runtime_error("Regression is not supported by this model.");
    }

    virtual std::string export_json() const = 0;
};

class LinearRegressionModel final : public ClassicalModel {
private:
    std::vector<float> weights;
    float bias = 0.0f;

public:
    bool supports_classification() const override { return false; }
    bool supports_regression() const override { return true; }

    void fit_regression(const std::vector<std::vector<float>>& x,
                        const std::vector<float>& y,
                        int epochs) override
    {
        const int feature_count = static_cast<int>(x[0].size());
        weights.assign(feature_count, 0.0f);
        bias = 0.0f;

        const int iterations = std::max(120, epochs * 24);
        const float learning_rate = 0.03f;
        const float l2 = 0.0005f;

        for (int iter = 0; iter < iterations; ++iter) {
            std::vector<float> grad_w(feature_count, 0.0f);
            float grad_b = 0.0f;

            for (int row = 0; row < static_cast<int>(x.size()); ++row) {
                const float pred = predict_value(x[row]);
                const float diff = pred - y[row];
                for (int col = 0; col < feature_count; ++col) {
                    grad_w[col] += diff * x[row][col];
                }
                grad_b += diff;
            }

            const float inv_n = 1.0f / static_cast<float>(x.size());
            for (int col = 0; col < feature_count; ++col) {
                weights[col] -= learning_rate * (grad_w[col] * inv_n + l2 * weights[col]);
            }
            bias -= learning_rate * grad_b * inv_n;
        }
    }

    float predict_value(const std::vector<float>& row) const override
    {
        return dot_product(weights, row) + bias;
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"linear_regression\",";
        out << "\"bias\":" << bias << ",";
        out << "\"weights\":[";
        for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << weights[i];
        }
        out << "]";
        out << "}";
        return out.str();
    }
};

class LogisticRegressionModel final : public ClassicalModel {
private:
    std::vector<std::vector<float>> weights;
    std::vector<float> bias;

public:
    bool supports_classification() const override { return true; }
    bool supports_regression() const override { return false; }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int class_count,
                            int epochs) override
    {
        const int feature_count = static_cast<int>(x[0].size());
        weights.assign(class_count, std::vector<float>(feature_count, 0.0f));
        bias.assign(class_count, 0.0f);

        const int iterations = std::max(150, epochs * 30);
        const float learning_rate = 0.05f;
        const float l2 = 0.0005f;

        for (int iter = 0; iter < iterations; ++iter) {
            std::vector<std::vector<float>> grad_w(class_count, std::vector<float>(feature_count, 0.0f));
            std::vector<float> grad_b(class_count, 0.0f);

            for (int row = 0; row < static_cast<int>(x.size()); ++row) {
                std::vector<float> logits(class_count, 0.0f);
                for (int cls = 0; cls < class_count; ++cls) {
                    logits[cls] = dot_product(weights[cls], x[row]) + bias[cls];
                }
                const std::vector<float> probs = softmax_scores(logits);

                for (int cls = 0; cls < class_count; ++cls) {
                    const float target = (y[row] == cls) ? 1.0f : 0.0f;
                    const float diff = probs[cls] - target;
                    for (int col = 0; col < feature_count; ++col) {
                        grad_w[cls][col] += diff * x[row][col];
                    }
                    grad_b[cls] += diff;
                }
            }

            const float inv_n = 1.0f / static_cast<float>(x.size());
            for (int cls = 0; cls < class_count; ++cls) {
                for (int col = 0; col < feature_count; ++col) {
                    weights[cls][col] -= learning_rate * (grad_w[cls][col] * inv_n + l2 * weights[cls][col]);
                }
                bias[cls] -= learning_rate * grad_b[cls] * inv_n;
            }
        }
    }

    int predict_class(const std::vector<float>& row) const override
    {
        std::vector<float> logits(weights.size(), 0.0f);
        for (int cls = 0; cls < static_cast<int>(weights.size()); ++cls) {
            logits[cls] = dot_product(weights[cls], row) + bias[cls];
        }
        return argmax_vector(logits);
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"logistic_regression\",";
        out << "\"bias\":[";
        for (int i = 0; i < static_cast<int>(bias.size()); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << bias[i];
        }
        out << "],";
        out << "\"weights\":[";
        for (int cls = 0; cls < static_cast<int>(weights.size()); ++cls) {
            if (cls > 0) {
                out << ",";
            }
            out << "[";
            for (int col = 0; col < static_cast<int>(weights[cls].size()); ++col) {
                if (col > 0) {
                    out << ",";
                }
                out << weights[cls][col];
            }
            out << "]";
        }
        out << "]";
        out << "}";
        return out.str();
    }
};

struct TreeNode {
    bool leaf = true;
    int feature_index = -1;
    float threshold = 0.0f;
    int class_prediction = 0;
    float value_prediction = 0.0f;
    std::unique_ptr<TreeNode> left;
    std::unique_ptr<TreeNode> right;
};

int majority_class(const std::vector<int>& y,
                   const std::vector<int>& indices)
{
    std::map<int, int> counts;
    for (int idx : indices) {
        counts[y[idx]] += 1;
    }

    int best_class = counts.begin()->first;
    int best_count = counts.begin()->second;
    for (const auto& entry : counts) {
        if (entry.second > best_count) {
            best_class = entry.first;
            best_count = entry.second;
        }
    }
    return best_class;
}

float mean_target(const std::vector<float>& y,
                  const std::vector<int>& indices)
{
    float sum = 0.0f;
    for (int idx : indices) {
        sum += y[idx];
    }
    return sum / static_cast<float>(indices.size());
}

float gini_impurity(const std::vector<int>& y,
                    const std::vector<int>& indices)
{
    if (indices.empty()) {
        return 0.0f;
    }

    std::map<int, int> counts;
    for (int idx : indices) {
        counts[y[idx]] += 1;
    }

    float impurity = 1.0f;
    for (const auto& entry : counts) {
        const float p = static_cast<float>(entry.second) / static_cast<float>(indices.size());
        impurity -= p * p;
    }
    return impurity;
}

float mse_impurity(const std::vector<float>& y,
                   const std::vector<int>& indices)
{
    if (indices.empty()) {
        return 0.0f;
    }

    const float mean = mean_target(y, indices);
    float error = 0.0f;
    for (int idx : indices) {
        const float diff = y[idx] - mean;
        error += diff * diff;
    }
    return error / static_cast<float>(indices.size());
}

std::string tree_to_json(const TreeNode* node)
{
    if (node == nullptr) {
        return "null";
    }

    std::ostringstream out;
    out << "{";
    out << "\"leaf\":" << (node->leaf ? "true" : "false");
    if (node->leaf) {
        out << ",\"class_prediction\":" << node->class_prediction;
        out << ",\"value_prediction\":" << node->value_prediction;
    } else {
        out << ",\"feature_index\":" << node->feature_index;
        out << ",\"threshold\":" << node->threshold;
        out << ",\"left\":" << tree_to_json(node->left.get());
        out << ",\"right\":" << tree_to_json(node->right.get());
    }
    out << "}";
    return out.str();
}

float predict_tree_value_node(const TreeNode* node,
                              const std::vector<float>& row)
{
    const TreeNode* current = node;
    while (current != nullptr && !current->leaf) {
        current = (row[current->feature_index] <= current->threshold)
            ? current->left.get()
            : current->right.get();
    }
    return current ? current->value_prediction : 0.0f;
}

std::vector<int> sample_indices(int sample_count,
                                float subsample_ratio,
                                std::mt19937& rng)
{
    std::vector<int> indices(sample_count);
    std::iota(indices.begin(), indices.end(), 0);

    if (subsample_ratio >= 0.999f) {
        return indices;
    }

    std::shuffle(indices.begin(), indices.end(), rng);
    const int keep_count = std::max(2, static_cast<int>(std::round(subsample_ratio * sample_count)));
    indices.resize(std::min(sample_count, keep_count));
    return indices;
}

std::unique_ptr<TreeNode> build_tree_classifier(const std::vector<std::vector<float>>& x,
                                                const std::vector<int>& y,
                                                const std::vector<int>& indices,
                                                int depth,
                                                int max_depth,
                                                int min_samples_split,
                                                int max_features,
                                                std::mt19937* rng)
{
    auto node = std::make_unique<TreeNode>();
    node->class_prediction = majority_class(y, indices);
    if (depth >= max_depth || static_cast<int>(indices.size()) <= min_samples_split ||
        gini_impurity(y, indices) < 1e-6f) {
        return node;
    }

    const int feature_count = static_cast<int>(x[0].size());
    std::vector<int> feature_indices(feature_count);
    std::iota(feature_indices.begin(), feature_indices.end(), 0);
    if (max_features > 0 && max_features < feature_count && rng != nullptr) {
        std::shuffle(feature_indices.begin(), feature_indices.end(), *rng);
        feature_indices.resize(max_features);
    }

    float best_score = std::numeric_limits<float>::infinity();
    int best_feature = -1;
    float best_threshold = 0.0f;
    std::vector<int> best_left;
    std::vector<int> best_right;

    for (int feature : feature_indices) {
        std::vector<float> values;
        values.reserve(indices.size());
        for (int idx : indices) {
            values.push_back(x[idx][feature]);
        }
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        if (values.size() <= 1) {
            continue;
        }

        const int stride = std::max(1, static_cast<int>(values.size() / 10));
        for (int i = stride; i < static_cast<int>(values.size()); i += stride) {
            const float threshold = 0.5f * (values[i - 1] + values[i]);
            std::vector<int> left;
            std::vector<int> right;
            left.reserve(indices.size());
            right.reserve(indices.size());
            for (int idx : indices) {
                if (x[idx][feature] <= threshold) {
                    left.push_back(idx);
                } else {
                    right.push_back(idx);
                }
            }
            if (left.empty() || right.empty()) {
                continue;
            }

            const float score =
                (static_cast<float>(left.size()) * gini_impurity(y, left) +
                 static_cast<float>(right.size()) * gini_impurity(y, right)) /
                static_cast<float>(indices.size());

            if (score < best_score) {
                best_score = score;
                best_feature = feature;
                best_threshold = threshold;
                best_left = left;
                best_right = right;
            }
        }
    }

    if (best_feature < 0) {
        return node;
    }

    node->leaf = false;
    node->feature_index = best_feature;
    node->threshold = best_threshold;
    node->left = build_tree_classifier(x, y, best_left, depth + 1, max_depth, min_samples_split, max_features, rng);
    node->right = build_tree_classifier(x, y, best_right, depth + 1, max_depth, min_samples_split, max_features, rng);
    return node;
}

std::unique_ptr<TreeNode> build_tree_regressor(const std::vector<std::vector<float>>& x,
                                               const std::vector<float>& y,
                                               const std::vector<int>& indices,
                                               int depth,
                                               int max_depth,
                                               int min_samples_split,
                                               int max_features,
                                               std::mt19937* rng)
{
    auto node = std::make_unique<TreeNode>();
    node->value_prediction = mean_target(y, indices);
    if (depth >= max_depth || static_cast<int>(indices.size()) <= min_samples_split ||
        mse_impurity(y, indices) < 1e-6f) {
        return node;
    }

    const int feature_count = static_cast<int>(x[0].size());
    std::vector<int> feature_indices(feature_count);
    std::iota(feature_indices.begin(), feature_indices.end(), 0);
    if (max_features > 0 && max_features < feature_count && rng != nullptr) {
        std::shuffle(feature_indices.begin(), feature_indices.end(), *rng);
        feature_indices.resize(max_features);
    }

    float best_score = std::numeric_limits<float>::infinity();
    int best_feature = -1;
    float best_threshold = 0.0f;
    std::vector<int> best_left;
    std::vector<int> best_right;

    for (int feature : feature_indices) {
        std::vector<float> values;
        values.reserve(indices.size());
        for (int idx : indices) {
            values.push_back(x[idx][feature]);
        }
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        if (values.size() <= 1) {
            continue;
        }

        const int stride = std::max(1, static_cast<int>(values.size() / 10));
        for (int i = stride; i < static_cast<int>(values.size()); i += stride) {
            const float threshold = 0.5f * (values[i - 1] + values[i]);
            std::vector<int> left;
            std::vector<int> right;
            left.reserve(indices.size());
            right.reserve(indices.size());
            for (int idx : indices) {
                if (x[idx][feature] <= threshold) {
                    left.push_back(idx);
                } else {
                    right.push_back(idx);
                }
            }
            if (left.empty() || right.empty()) {
                continue;
            }

            const float score =
                (static_cast<float>(left.size()) * mse_impurity(y, left) +
                 static_cast<float>(right.size()) * mse_impurity(y, right)) /
                static_cast<float>(indices.size());

            if (score < best_score) {
                best_score = score;
                best_feature = feature;
                best_threshold = threshold;
                best_left = left;
                best_right = right;
            }
        }
    }

    if (best_feature < 0) {
        return node;
    }

    node->leaf = false;
    node->feature_index = best_feature;
    node->threshold = best_threshold;
    node->left = build_tree_regressor(x, y, best_left, depth + 1, max_depth, min_samples_split, max_features, rng);
    node->right = build_tree_regressor(x, y, best_right, depth + 1, max_depth, min_samples_split, max_features, rng);
    return node;
}

class DecisionTreeModel final : public ClassicalModel {
private:
    bool classification_mode = true;
    std::unique_ptr<TreeNode> root;
    int max_depth = 6;
    int min_samples_split = 3;

    int predict_class_node(const TreeNode* node, const std::vector<float>& row) const
    {
        const TreeNode* current = node;
        while (current != nullptr && !current->leaf) {
            current = (row[current->feature_index] <= current->threshold)
                ? current->left.get()
                : current->right.get();
        }
        return current ? current->class_prediction : 0;
    }

    float predict_value_node(const TreeNode* node, const std::vector<float>& row) const
    {
        const TreeNode* current = node;
        while (current != nullptr && !current->leaf) {
            current = (row[current->feature_index] <= current->threshold)
                ? current->left.get()
                : current->right.get();
        }
        return current ? current->value_prediction : 0.0f;
    }

public:
    explicit DecisionTreeModel(bool classification_mode)
        : classification_mode(classification_mode)
    {
    }

    bool supports_classification() const override { return classification_mode; }
    bool supports_regression() const override { return !classification_mode; }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int,
                            int) override
    {
        std::vector<int> indices(x.size());
        std::iota(indices.begin(), indices.end(), 0);
        root = build_tree_classifier(x, y, indices, 0, max_depth, min_samples_split, 0, nullptr);
    }

    void fit_regression(const std::vector<std::vector<float>>& x,
                        const std::vector<float>& y,
                        int) override
    {
        std::vector<int> indices(x.size());
        std::iota(indices.begin(), indices.end(), 0);
        root = build_tree_regressor(x, y, indices, 0, max_depth, min_samples_split, 0, nullptr);
    }

    int predict_class(const std::vector<float>& row) const override
    {
        return predict_class_node(root.get(), row);
    }

    float predict_value(const std::vector<float>& row) const override
    {
        return predict_value_node(root.get(), row);
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"" << (classification_mode ? "decision_tree_classifier" : "decision_tree_regressor") << "\",";
        out << "\"max_depth\":" << max_depth << ",";
        out << "\"tree\":" << tree_to_json(root.get());
        out << "}";
        return out.str();
    }
};

class RandomForestModel final : public ClassicalModel {
private:
    bool classification_mode = true;
    int tree_count = 15;
    int max_depth = 6;
    int min_samples_split = 3;
    std::vector<std::unique_ptr<TreeNode>> trees;

public:
    explicit RandomForestModel(bool classification_mode)
        : classification_mode(classification_mode)
    {
    }

    bool supports_classification() const override { return classification_mode; }
    bool supports_regression() const override { return !classification_mode; }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int,
                            int) override
    {
        trees.clear();
        std::mt19937 rng(42);
        const int feature_count = static_cast<int>(x[0].size());
        const int max_features = std::max(1, static_cast<int>(std::sqrt(static_cast<float>(feature_count))));

        for (int tree_index = 0; tree_index < tree_count; ++tree_index) {
            std::vector<int> bootstrap(x.size(), 0);
            for (int i = 0; i < static_cast<int>(x.size()); ++i) {
                bootstrap[i] = static_cast<int>(rng() % x.size());
            }
            trees.push_back(build_tree_classifier(x, y, bootstrap, 0, max_depth, min_samples_split, max_features, &rng));
        }
    }

    void fit_regression(const std::vector<std::vector<float>>& x,
                        const std::vector<float>& y,
                        int) override
    {
        trees.clear();
        std::mt19937 rng(42);
        const int feature_count = static_cast<int>(x[0].size());
        const int max_features = std::max(1, feature_count / 3);

        for (int tree_index = 0; tree_index < tree_count; ++tree_index) {
            std::vector<int> bootstrap(x.size(), 0);
            for (int i = 0; i < static_cast<int>(x.size()); ++i) {
                bootstrap[i] = static_cast<int>(rng() % x.size());
            }
            trees.push_back(build_tree_regressor(x, y, bootstrap, 0, max_depth, min_samples_split, max_features, &rng));
        }
    }

    int predict_class(const std::vector<float>& row) const override
    {
        std::map<int, int> votes;
        for (const auto& tree : trees) {
            const TreeNode* current = tree.get();
            while (current != nullptr && !current->leaf) {
                current = (row[current->feature_index] <= current->threshold)
                    ? current->left.get()
                    : current->right.get();
            }
            votes[current ? current->class_prediction : 0] += 1;
        }

        int best_class = 0;
        int best_votes = -1;
        for (const auto& entry : votes) {
            if (entry.second > best_votes) {
                best_class = entry.first;
                best_votes = entry.second;
            }
        }
        return best_class;
    }

    float predict_value(const std::vector<float>& row) const override
    {
        if (trees.empty()) {
            return 0.0f;
        }

        float sum = 0.0f;
        for (const auto& tree : trees) {
            const TreeNode* current = tree.get();
            while (current != nullptr && !current->leaf) {
                current = (row[current->feature_index] <= current->threshold)
                    ? current->left.get()
                    : current->right.get();
            }
            sum += current ? current->value_prediction : 0.0f;
        }
        return sum / static_cast<float>(trees.size());
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"" << (classification_mode ? "random_forest_classifier" : "random_forest_regressor") << "\",";
        out << "\"tree_count\":" << tree_count << ",";
        out << "\"trees\":[";
        for (int i = 0; i < static_cast<int>(trees.size()); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << tree_to_json(trees[i].get());
        }
        out << "]";
        out << "}";
        return out.str();
    }
};

enum class BoostFlavor {
    GradientBoosting,
    XGBoostStyle,
    LightGBMStyle
};

class GradientBoostModel final : public ClassicalModel {
private:
    bool classification_mode = true;
    BoostFlavor flavor = BoostFlavor::GradientBoosting;
    int rounds = 20;
    int max_depth = 2;
    float learning_rate = 0.1f;
    float subsample_ratio = 1.0f;
    float feature_ratio = 1.0f;
    float base_prediction = 0.0f;
    std::vector<float> class_bias;
    std::vector<std::unique_ptr<TreeNode>> regression_trees;
    std::vector<std::vector<std::unique_ptr<TreeNode>>> classification_trees;

    void configure(int feature_count, int epochs)
    {
        switch (flavor) {
            case BoostFlavor::GradientBoosting:
                rounds = std::max(18, epochs * 3);
                max_depth = 2;
                learning_rate = 0.12f;
                subsample_ratio = 1.0f;
                feature_ratio = 1.0f;
                break;
            case BoostFlavor::XGBoostStyle:
                rounds = std::max(24, epochs * 4);
                max_depth = 3;
                learning_rate = 0.14f;
                subsample_ratio = 0.85f;
                feature_ratio = 0.85f;
                break;
            case BoostFlavor::LightGBMStyle:
                rounds = std::max(30, epochs * 5);
                max_depth = 2;
                learning_rate = 0.09f;
                subsample_ratio = 0.75f;
                feature_ratio = std::max(0.5f, 2.0f / static_cast<float>(std::max(2, feature_count)));
                break;
        }
    }

    int max_features_for(const std::vector<std::vector<float>>& x) const
    {
        const int feature_count = static_cast<int>(x[0].size());
        if (feature_ratio >= 0.999f) {
            return 0;
        }
        return std::max(1, static_cast<int>(std::round(feature_ratio * static_cast<float>(feature_count))));
    }

    std::string flavor_name() const
    {
        switch (flavor) {
            case BoostFlavor::GradientBoosting:
                return "gradient_boosting";
            case BoostFlavor::XGBoostStyle:
                return "xgboost_style";
            case BoostFlavor::LightGBMStyle:
                return "lightgbm_style";
        }
        return "gradient_boosting";
    }

public:
    GradientBoostModel(bool classification_mode, BoostFlavor flavor)
        : classification_mode(classification_mode),
          flavor(flavor)
    {
    }

    bool supports_classification() const override { return classification_mode; }
    bool supports_regression() const override { return !classification_mode; }

    void fit_regression(const std::vector<std::vector<float>>& x,
                        const std::vector<float>& y,
                        int epochs) override
    {
        configure(static_cast<int>(x[0].size()), epochs);
        regression_trees.clear();
        classification_trees.clear();
        base_prediction = std::accumulate(y.begin(), y.end(), 0.0f) / static_cast<float>(y.size());

        std::vector<float> preds(y.size(), base_prediction);
        std::mt19937 rng(42);
        const int max_features = max_features_for(x);

        for (int round = 0; round < rounds; ++round) {
            std::vector<float> residuals(y.size(), 0.0f);
            for (int row = 0; row < static_cast<int>(y.size()); ++row) {
                residuals[row] = y[row] - preds[row];
            }

            const std::vector<int> indices = sample_indices(static_cast<int>(y.size()), subsample_ratio, rng);
            std::unique_ptr<TreeNode> tree = build_tree_regressor(
                x, residuals, indices, 0, max_depth, 2, max_features, &rng);

            for (int row = 0; row < static_cast<int>(y.size()); ++row) {
                preds[row] += learning_rate * predict_tree_value_node(tree.get(), x[row]);
            }

            regression_trees.push_back(std::move(tree));
        }
    }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int class_count,
                            int epochs) override
    {
        configure(static_cast<int>(x[0].size()), epochs);
        regression_trees.clear();
        classification_trees.clear();
        class_bias.assign(class_count, 0.0f);

        std::vector<int> counts(class_count, 0);
        for (int label : y) {
            counts[label] += 1;
        }
        for (int cls = 0; cls < class_count; ++cls) {
            class_bias[cls] = std::log((static_cast<float>(counts[cls]) + 1.0f) /
                                       (static_cast<float>(y.size()) + static_cast<float>(class_count)));
        }

        std::vector<std::vector<float>> logits(y.size(), class_bias);
        std::mt19937 rng(42);
        const int max_features = max_features_for(x);

        for (int round = 0; round < rounds; ++round) {
            std::vector<std::unique_ptr<TreeNode>> round_trees;
            round_trees.reserve(class_count);

            std::vector<std::vector<float>> probs(y.size(), std::vector<float>(class_count, 0.0f));
            for (int row = 0; row < static_cast<int>(y.size()); ++row) {
                probs[row] = softmax_scores(logits[row]);
            }

            for (int cls = 0; cls < class_count; ++cls) {
                std::vector<float> residuals(y.size(), 0.0f);
                for (int row = 0; row < static_cast<int>(y.size()); ++row) {
                    const float target = (y[row] == cls) ? 1.0f : 0.0f;
                    residuals[row] = target - probs[row][cls];
                }

                const std::vector<int> indices = sample_indices(static_cast<int>(y.size()), subsample_ratio, rng);
                std::unique_ptr<TreeNode> tree = build_tree_regressor(
                    x, residuals, indices, 0, max_depth, 2, max_features, &rng);

                for (int row = 0; row < static_cast<int>(y.size()); ++row) {
                    logits[row][cls] += learning_rate * predict_tree_value_node(tree.get(), x[row]);
                }

                round_trees.push_back(std::move(tree));
            }

            classification_trees.push_back(std::move(round_trees));
        }
    }

    int predict_class(const std::vector<float>& row) const override
    {
        std::vector<float> logits = class_bias;
        for (const auto& round_trees : classification_trees) {
            for (int cls = 0; cls < static_cast<int>(round_trees.size()); ++cls) {
                logits[cls] += learning_rate * predict_tree_value_node(round_trees[cls].get(), row);
            }
        }
        return argmax_vector(logits);
    }

    float predict_value(const std::vector<float>& row) const override
    {
        float value = base_prediction;
        for (const auto& tree : regression_trees) {
            value += learning_rate * predict_tree_value_node(tree.get(), row);
        }
        return value;
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"" << flavor_name() << "\",";
        out << "\"mode\":\"" << (classification_mode ? "classification" : "regression") << "\",";
        out << "\"rounds\":" << rounds << ",";
        out << "\"learning_rate\":" << learning_rate << ",";
        out << "\"max_depth\":" << max_depth << ",";
        if (classification_mode) {
            out << "\"class_bias\":[";
            for (int i = 0; i < static_cast<int>(class_bias.size()); ++i) {
                if (i > 0) {
                    out << ",";
                }
                out << class_bias[i];
            }
            out << "],";
            out << "\"trees\":[";
            for (int round = 0; round < static_cast<int>(classification_trees.size()); ++round) {
                if (round > 0) {
                    out << ",";
                }
                out << "[";
                for (int cls = 0; cls < static_cast<int>(classification_trees[round].size()); ++cls) {
                    if (cls > 0) {
                        out << ",";
                    }
                    out << tree_to_json(classification_trees[round][cls].get());
                }
                out << "]";
            }
            out << "]";
        } else {
            out << "\"base_prediction\":" << base_prediction << ",";
            out << "\"trees\":[";
            for (int i = 0; i < static_cast<int>(regression_trees.size()); ++i) {
                if (i > 0) {
                    out << ",";
                }
                out << tree_to_json(regression_trees[i].get());
            }
            out << "]";
        }
        out << "}";
        return out.str();
    }
};

class KNNModel final : public ClassicalModel {
private:
    bool classification_mode = true;
    int k = 5;
    std::vector<std::vector<float>> train_x;
    std::vector<int> train_y_class;
    std::vector<float> train_y_reg;

public:
    explicit KNNModel(bool classification_mode)
        : classification_mode(classification_mode)
    {
    }

    bool supports_classification() const override { return classification_mode; }
    bool supports_regression() const override { return !classification_mode; }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int,
                            int) override
    {
        train_x = x;
        train_y_class = y;
        k = std::max(1, std::min(9, static_cast<int>(std::sqrt(static_cast<float>(x.size())))));
        if ((k % 2) == 0) {
            ++k;
        }
    }

    void fit_regression(const std::vector<std::vector<float>>& x,
                        const std::vector<float>& y,
                        int) override
    {
        train_x = x;
        train_y_reg = y;
        k = std::max(1, std::min(9, static_cast<int>(std::sqrt(static_cast<float>(x.size())))));
    }

    int predict_class(const std::vector<float>& row) const override
    {
        std::vector<std::pair<float, int>> distances;
        distances.reserve(train_x.size());
        for (int i = 0; i < static_cast<int>(train_x.size()); ++i) {
            distances.push_back({squared_distance(row, train_x[i]), train_y_class[i]});
        }
        std::nth_element(distances.begin(), distances.begin() + std::min(k, static_cast<int>(distances.size())) - 1, distances.end());

        std::map<int, int> counts;
        for (int i = 0; i < std::min(k, static_cast<int>(distances.size())); ++i) {
            counts[distances[i].second] += 1;
        }

        int best_class = 0;
        int best_count = -1;
        for (const auto& entry : counts) {
            if (entry.second > best_count) {
                best_class = entry.first;
                best_count = entry.second;
            }
        }
        return best_class;
    }

    float predict_value(const std::vector<float>& row) const override
    {
        std::vector<std::pair<float, float>> distances;
        distances.reserve(train_x.size());
        for (int i = 0; i < static_cast<int>(train_x.size()); ++i) {
            distances.push_back({squared_distance(row, train_x[i]), train_y_reg[i]});
        }
        std::nth_element(distances.begin(), distances.begin() + std::min(k, static_cast<int>(distances.size())) - 1, distances.end());

        float sum = 0.0f;
        for (int i = 0; i < std::min(k, static_cast<int>(distances.size())); ++i) {
            sum += distances[i].second;
        }
        return sum / static_cast<float>(std::min(k, static_cast<int>(distances.size())));
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"" << (classification_mode ? "knn_classifier" : "knn_regressor") << "\",";
        out << "\"k\":" << k << ",";
        out << "\"train_x\":[";
        for (int row = 0; row < static_cast<int>(train_x.size()); ++row) {
            if (row > 0) {
                out << ",";
            }
            out << "[";
            for (int col = 0; col < static_cast<int>(train_x[row].size()); ++col) {
                if (col > 0) {
                    out << ",";
                }
                out << train_x[row][col];
            }
            out << "]";
        }
        out << "],";
        if (classification_mode) {
            out << "\"train_y\":[";
            for (int i = 0; i < static_cast<int>(train_y_class.size()); ++i) {
                if (i > 0) {
                    out << ",";
                }
                out << train_y_class[i];
            }
            out << "]";
        } else {
            out << "\"train_y\":[";
            for (int i = 0; i < static_cast<int>(train_y_reg.size()); ++i) {
                if (i > 0) {
                    out << ",";
                }
                out << train_y_reg[i];
            }
            out << "]";
        }
        out << "}";
        return out.str();
    }
};

class NaiveBayesModel final : public ClassicalModel {
private:
    std::vector<std::vector<float>> means;
    std::vector<std::vector<float>> variances;
    std::vector<float> priors;

public:
    bool supports_classification() const override { return true; }
    bool supports_regression() const override { return false; }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int class_count,
                            int) override
    {
        const int feature_count = static_cast<int>(x[0].size());
        means.assign(class_count, std::vector<float>(feature_count, 0.0f));
        variances.assign(class_count, std::vector<float>(feature_count, 1.0f));
        priors.assign(class_count, 0.0f);

        std::vector<int> counts(class_count, 0);
        for (int row = 0; row < static_cast<int>(x.size()); ++row) {
            counts[y[row]] += 1;
            for (int col = 0; col < feature_count; ++col) {
                means[y[row]][col] += x[row][col];
            }
        }

        for (int cls = 0; cls < class_count; ++cls) {
            const float inv_count = 1.0f / static_cast<float>(std::max(1, counts[cls]));
            priors[cls] = static_cast<float>(counts[cls]) / static_cast<float>(x.size());
            for (int col = 0; col < feature_count; ++col) {
                means[cls][col] *= inv_count;
            }
        }

        for (int row = 0; row < static_cast<int>(x.size()); ++row) {
            for (int col = 0; col < feature_count; ++col) {
                const float diff = x[row][col] - means[y[row]][col];
                variances[y[row]][col] += diff * diff;
            }
        }

        for (int cls = 0; cls < class_count; ++cls) {
            const float inv_count = 1.0f / static_cast<float>(std::max(1, counts[cls]));
            for (int col = 0; col < feature_count; ++col) {
                variances[cls][col] = std::max(1e-4f, variances[cls][col] * inv_count);
            }
        }
    }

    int predict_class(const std::vector<float>& row) const override
    {
        int best_class = 0;
        float best_log_prob = -std::numeric_limits<float>::infinity();

        for (int cls = 0; cls < static_cast<int>(means.size()); ++cls) {
            float log_prob = std::log(std::max(priors[cls], 1e-6f));
            for (int col = 0; col < static_cast<int>(row.size()); ++col) {
                const float variance = variances[cls][col];
                const float diff = row[col] - means[cls][col];
                log_prob += -0.5f * std::log(2.0f * 3.14159265f * variance)
                    - (diff * diff) / (2.0f * variance);
            }
            if (log_prob > best_log_prob) {
                best_log_prob = log_prob;
                best_class = cls;
            }
        }

        return best_class;
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"naive_bayes\",";
        out << "\"class_count\":" << means.size() << ",";
        out << "\"priors\":[";
        for (int i = 0; i < static_cast<int>(priors.size()); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << priors[i];
        }
        out << "],";
        out << "\"means\":[";
        for (int cls = 0; cls < static_cast<int>(means.size()); ++cls) {
            if (cls > 0) {
                out << ",";
            }
            out << "[";
            for (int col = 0; col < static_cast<int>(means[cls].size()); ++col) {
                if (col > 0) {
                    out << ",";
                }
                out << means[cls][col];
            }
            out << "]";
        }
        out << "],";
        out << "\"variances\":[";
        for (int cls = 0; cls < static_cast<int>(variances.size()); ++cls) {
            if (cls > 0) {
                out << ",";
            }
            out << "[";
            for (int col = 0; col < static_cast<int>(variances[cls].size()); ++col) {
                if (col > 0) {
                    out << ",";
                }
                out << variances[cls][col];
            }
            out << "]";
        }
        out << "]";
        out << "}";
        return out.str();
    }
};

class SVMModel final : public ClassicalModel {
private:
    std::vector<std::vector<float>> weights;
    std::vector<float> bias;

public:
    bool supports_classification() const override { return true; }
    bool supports_regression() const override { return false; }

    void fit_classification(const std::vector<std::vector<float>>& x,
                            const std::vector<int>& y,
                            int class_count,
                            int epochs) override
    {
        const int feature_count = static_cast<int>(x[0].size());
        weights.assign(class_count, std::vector<float>(feature_count, 0.0f));
        bias.assign(class_count, 0.0f);

        const int iterations = std::max(80, epochs * 18);
        const float lambda = 0.01f;
        const float base_lr = 0.04f;

        for (int iter = 0; iter < iterations; ++iter) {
            const float learning_rate = base_lr / (1.0f + 0.02f * static_cast<float>(iter));
            for (int row = 0; row < static_cast<int>(x.size()); ++row) {
                for (int cls = 0; cls < class_count; ++cls) {
                    const float target = (y[row] == cls) ? 1.0f : -1.0f;
                    const float score = dot_product(weights[cls], x[row]) + bias[cls];
                    if (target * score < 1.0f) {
                        for (int col = 0; col < feature_count; ++col) {
                            weights[cls][col] =
                                (1.0f - learning_rate * lambda) * weights[cls][col] +
                                learning_rate * target * x[row][col];
                        }
                        bias[cls] += learning_rate * target;
                    } else {
                        for (int col = 0; col < feature_count; ++col) {
                            weights[cls][col] *= (1.0f - learning_rate * lambda);
                        }
                    }
                }
            }
        }
    }

    int predict_class(const std::vector<float>& row) const override
    {
        std::vector<float> scores(weights.size(), 0.0f);
        for (int cls = 0; cls < static_cast<int>(weights.size()); ++cls) {
            scores[cls] = dot_product(weights[cls], row) + bias[cls];
        }
        return argmax_vector(scores);
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"svm\",";
        out << "\"class_count\":" << weights.size() << ",";
        out << "\"bias\":[";
        for (int i = 0; i < static_cast<int>(bias.size()); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << bias[i];
        }
        out << "],";
        out << "\"weights\":[";
        for (int cls = 0; cls < static_cast<int>(weights.size()); ++cls) {
            if (cls > 0) {
                out << ",";
            }
            out << "[";
            for (int col = 0; col < static_cast<int>(weights[cls].size()); ++col) {
                if (col > 0) {
                    out << ",";
                }
                out << weights[cls][col];
            }
            out << "]";
        }
        out << "]";
        out << "}";
        return out.str();
    }
};

class SVRModel final : public ClassicalModel {
private:
    std::vector<float> weights;
    float bias = 0.0f;
    float epsilon = 0.1f;

public:
    bool supports_classification() const override { return false; }
    bool supports_regression() const override { return true; }

    void fit_regression(const std::vector<std::vector<float>>& x,
                        const std::vector<float>& y,
                        int epochs) override
    {
        const int feature_count = static_cast<int>(x[0].size());
        weights.assign(feature_count, 0.0f);
        bias = 0.0f;

        const int iterations = std::max(100, epochs * 20);
        const float lambda = 0.01f;
        const float base_lr = 0.03f;

        for (int iter = 0; iter < iterations; ++iter) {
            const float learning_rate = base_lr / (1.0f + 0.02f * static_cast<float>(iter));
            for (int row = 0; row < static_cast<int>(x.size()); ++row) {
                const float pred = predict_value(x[row]);
                const float diff = pred - y[row];
                float grad = 0.0f;
                if (diff > epsilon) {
                    grad = 1.0f;
                } else if (diff < -epsilon) {
                    grad = -1.0f;
                }

                for (int col = 0; col < feature_count; ++col) {
                    weights[col] -= learning_rate * (grad * x[row][col] + lambda * weights[col]);
                }
                bias -= learning_rate * grad;
            }
        }
    }

    float predict_value(const std::vector<float>& row) const override
    {
        return dot_product(weights, row) + bias;
    }

    std::string export_json() const override
    {
        std::ostringstream out;
        out << "{";
        out << "\"algorithm\":\"svr\",";
        out << "\"bias\":" << bias << ",";
        out << "\"weights\":[";
        for (int i = 0; i < static_cast<int>(weights.size()); ++i) {
            if (i > 0) {
                out << ",";
            }
            out << weights[i];
        }
        out << "]";
        out << "}";
        return out.str();
    }
};

bool is_neural_candidate(const std::string& name)
{
    return name == "compact_ann" || name == "deep_ann";
}

Sequential build_candidate_model(const std::string& name, int input_dim, int output_dim)
{
    Sequential model;

    if (name == "compact_ann") {
        model.add(new DenseReLU(input_dim, 32));
        model.add(new Dense(32, output_dim));
        return model;
    }

    if (name == "deep_ann") {
        model.add(new DenseReLU(input_dim, 64));
        model.add(new DenseReLU(64, 32));
        model.add(new Dense(32, output_dim));
        return model;
    }

    throw std::runtime_error("Unsupported neural candidate model: " + name);
}

std::unique_ptr<ClassicalModel> build_classical_model(const std::string& name,
                                                      bool classification)
{
    if (name == "linear_regression") {
        return std::make_unique<LinearRegressionModel>();
    }
    if (name == "logistic_regression") {
        return std::make_unique<LogisticRegressionModel>();
    }
    if (name == "decision_tree") {
        return std::make_unique<DecisionTreeModel>(classification);
    }
    if (name == "random_forest") {
        return std::make_unique<RandomForestModel>(classification);
    }
    if (name == "knn") {
        return std::make_unique<KNNModel>(classification);
    }
    if (name == "naive_bayes") {
        return std::make_unique<NaiveBayesModel>();
    }
    if (name == "svm") {
        return std::make_unique<SVMModel>();
    }
    if (name == "svr") {
        return std::make_unique<SVRModel>();
    }
    if (name == "gradient_boosting") {
        return std::make_unique<GradientBoostModel>(classification, BoostFlavor::GradientBoosting);
    }
    if (name == "xgboost_style") {
        return std::make_unique<GradientBoostModel>(classification, BoostFlavor::XGBoostStyle);
    }
    if (name == "lightgbm_style") {
        return std::make_unique<GradientBoostModel>(classification, BoostFlavor::LightGBMStyle);
    }

    throw std::runtime_error("Unsupported classical model: " + name);
}

float evaluate_classification_metric(Model& model, const Tensor& x, const Tensor& y)
{
    Node* x_node = new LeafNode(x);
    Node* pred = model.forward(x_node);

    const int rows = x.shape[0];
    const int classes = y.shape[1];
    int correct = 0;

    for (int row = 0; row < rows; ++row) {
        const int pred_class = static_cast<int>(argmax_row(pred->value.data + row * classes, classes));
        const int true_class = static_cast<int>(argmax_row(y.data + row * classes, classes));
        if (pred_class == true_class) {
            ++correct;
        }
    }

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(pred, params);

    return static_cast<float>(correct) / static_cast<float>(rows);
}

float evaluate_regression_metric(Model& model, const Tensor& x, const Tensor& y)
{
    Node* x_node = new LeafNode(x);
    Node* pred = model.forward(x_node);

    double sum_sq = 0.0;
    for (int i = 0; i < pred->value.size(); ++i) {
        const double diff = static_cast<double>(pred->value.data[i]) -
                            static_cast<double>(y.data[i]);
        sum_sq += diff * diff;
    }

    std::vector<Node*> params;
    model.parameters(params);
    cleanup_graph(pred, params);

    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(y.shape[0])));
}

float evaluate_classification_metric(const ClassicalModel& model,
                                     const std::vector<std::vector<float>>& x,
                                     const std::vector<int>& y)
{
    int correct = 0;
    for (int row = 0; row < static_cast<int>(x.size()); ++row) {
        if (model.predict_class(x[row]) == y[row]) {
            ++correct;
        }
    }
    return static_cast<float>(correct) / static_cast<float>(x.size());
}

float evaluate_regression_metric(const ClassicalModel& model,
                                 const std::vector<std::vector<float>>& x,
                                 const std::vector<float>& y)
{
    double sum_sq = 0.0;
    for (int row = 0; row < static_cast<int>(x.size()); ++row) {
        const double diff = static_cast<double>(model.predict_value(x[row])) -
                            static_cast<double>(y[row]);
        sum_sq += diff * diff;
    }
    return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(x.size())));
}

CandidateOutcome train_candidate_model(const std::string& name,
                                       const SplitData& split,
                                       bool classification,
                                       int epochs)
{
    CandidateOutcome outcome;
    outcome.name = name;

    if (is_neural_candidate(name)) {
        const int input_dim = split.train_x.shape[1];
        const int output_dim = split.train_y.shape[1];
        Sequential model = build_candidate_model(name, input_dim, output_dim);

        Trainer trainer;
        trainer.set_static_graph_mode(true);
        trainer.set_gradient_clip_value(1.0f);
        trainer.set_precision_float64_accum(true);

        const int batch_size = std::max(1, std::min(16, split.train_x.shape[0]));
        const float learning_rate = classification ? 0.01f : 0.005f;
        trainer.train(model,
                      split.train_x,
                      split.train_y,
                      epochs,
                      learning_rate,
                      batch_size);

        outcome.loss_history = trainer.get_loss_history();
        outcome.train_metric = classification
            ? evaluate_classification_metric(model, split.train_x, split.train_y)
            : evaluate_regression_metric(model, split.train_x, split.train_y);
        outcome.validation_metric = classification
            ? evaluate_classification_metric(model, split.val_x, split.val_y)
            : evaluate_regression_metric(model, split.val_x, split.val_y);
        return outcome;
    }

    std::unique_ptr<ClassicalModel> model = build_classical_model(name, classification);
    if (classification) {
        model->fit_classification(split.train_features,
                                  split.train_labels,
                                  split.train_y.shape[1],
                                  epochs);
        outcome.train_metric = evaluate_classification_metric(*model, split.train_features, split.train_labels);
        outcome.validation_metric = evaluate_classification_metric(*model, split.val_features, split.val_labels);
    } else {
        model->fit_regression(split.train_features, split.train_targets, epochs);
        outcome.train_metric = evaluate_regression_metric(*model, split.train_features, split.train_targets);
        outcome.validation_metric = evaluate_regression_metric(*model, split.val_features, split.val_targets);
    }

    return outcome;
}

std::string make_run_id()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t time_now = std::chrono::system_clock::to_time_t(now);
    std::tm local_tm{};
#if defined(_WIN32)
    localtime_s(&local_tm, &time_now);
#else
    localtime_r(&time_now, &local_tm);
#endif

    std::ostringstream oss;
    oss << "run_" << std::put_time(&local_tm, "%Y%m%d_%H%M%S");
    oss << "_" << std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()).count() % 1000;
    return oss.str();
}

std::filesystem::path artifact_root()
{
    return std::filesystem::current_path() / "web_runs";
}

std::string json_escape(const std::string& value)
{
    std::ostringstream oss;
    for (char ch : value) {
        switch (ch) {
            case '\\':
                oss << "\\\\";
                break;
            case '"':
                oss << "\\\"";
                break;
            case '\n':
                oss << "\\n";
                break;
            case '\r':
                oss << "\\r";
                break;
            case '\t':
                oss << "\\t";
                break;
            default:
                oss << ch;
                break;
        }
    }
    return oss.str();
}

void save_metadata(const std::filesystem::path& path,
                   const TabularData& data,
                   const std::vector<float>& means,
                   const std::vector<float>& stds,
                   const std::string& source_name,
                   const std::string& best_model_name,
                   const std::string& task,
                   const std::string& metric_name,
                   float best_metric)
{
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to write metadata file.");
    }

    out << "{\n";
    out << "  \"source_name\": \"" << json_escape(source_name) << "\",\n";
    out << "  \"task\": \"" << task << "\",\n";
    out << "  \"best_model\": \"" << best_model_name << "\",\n";
    out << "  \"metric_name\": \"" << metric_name << "\",\n";
    out << "  \"metric_value\": " << std::fixed << std::setprecision(6) << best_metric << ",\n";
    out << "  \"feature_names\": [";
    for (std::size_t i = 0; i < data.feature_names.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << "\"" << json_escape(data.feature_names[i]) << "\"";
    }
    out << "],\n";
    out << "  \"class_names\": [";
    for (std::size_t i = 0; i < data.class_names.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << "\"" << json_escape(data.class_names[i]) << "\"";
    }
    out << "],\n";
    out << "  \"feature_means\": [";
    for (std::size_t i = 0; i < means.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << std::fixed << std::setprecision(6) << means[i];
    }
    out << "],\n";
    out << "  \"feature_stds\": [";
    for (std::size_t i = 0; i < stds.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << std::fixed << std::setprecision(6) << stds[i];
    }
    out << "]\n";
    out << "}\n";
}

void save_comparison_csv(const std::filesystem::path& path,
                         const std::vector<CandidateSummary>& candidates)
{
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to write comparison CSV.");
    }

    out << "model,train_metric,validation_metric\n";
    out << std::fixed << std::setprecision(6);
    for (const CandidateSummary& candidate : candidates) {
        out << candidate.name << ","
            << candidate.train_metric << ","
            << candidate.validation_metric << "\n";
    }
}

void save_classical_model_file(const std::filesystem::path& path,
                               const ClassicalModel& model,
                               const TabularData& data,
                               const std::vector<float>& means,
                               const std::vector<float>& stds,
                               const std::string& task)
{
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to write classical model file.");
    }

    out << "{\n";
    out << "  \"task\": \"" << task << "\",\n";
    out << "  \"feature_names\": [";
    for (std::size_t i = 0; i < data.feature_names.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << "\"" << json_escape(data.feature_names[i]) << "\"";
    }
    out << "],\n";
    out << "  \"class_names\": [";
    for (std::size_t i = 0; i < data.class_names.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << "\"" << json_escape(data.class_names[i]) << "\"";
    }
    out << "],\n";
    out << "  \"feature_means\": [";
    for (std::size_t i = 0; i < means.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << means[i];
    }
    out << "],\n";
    out << "  \"feature_stds\": [";
    for (std::size_t i = 0; i < stds.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << stds[i];
    }
    out << "],\n";
    out << "  \"model\": " << model.export_json() << "\n";
    out << "}\n";
}

Tensor slice_first_rows(const Tensor& x, int rows)
{
    const int cols = x.shape[1];
    Tensor slice({rows, cols});
    for (int i = 0; i < rows * cols; ++i) {
        slice.data[i] = x.data[i];
    }
    return slice;
}

} // namespace

RunResult run_training_workbench(const std::string& csv_text,
                                 const std::string& source_name,
                                 bool has_header,
                                 int epochs)
{
    if (epochs <= 0) {
        epochs = 30;
    }

    const TabularData data = parse_tabular_data(csv_text, has_header);
    if (data.features.size() < 5) {
        throw std::runtime_error("Please upload at least 5 rows so the app can compare models.");
    }

    const SplitData split = build_split_data(data);

    const std::vector<std::string> candidates = data.classification
        ? std::vector<std::string>{
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "knn",
            "naive_bayes",
            "svm",
            "gradient_boosting",
            "xgboost_style",
            "lightgbm_style",
            "compact_ann",
            "deep_ann"
        }
        : std::vector<std::string>{
            "linear_regression",
            "decision_tree",
            "random_forest",
            "knn",
            "svr",
            "gradient_boosting",
            "xgboost_style",
            "lightgbm_style",
            "compact_ann",
            "deep_ann"
        };

    std::vector<CandidateOutcome> outcomes;
    for (const std::string& candidate_name : candidates) {
        outcomes.push_back(train_candidate_model(candidate_name,
                                                 split,
                                                 data.classification,
                                                 epochs));
    }

    auto better = [&](const CandidateOutcome& a, const CandidateOutcome& b) {
        if (data.classification) {
            return a.validation_metric > b.validation_metric;
        }
        return a.validation_metric < b.validation_metric;
    };

    const CandidateOutcome* best = &outcomes.front();
    for (const CandidateOutcome& outcome : outcomes) {
        if (better(outcome, *best)) {
            best = &outcome;
        }
    }

    std::vector<int> all_indices(data.features.size());
    std::iota(all_indices.begin(), all_indices.end(), 0);
    const std::vector<float> full_means = compute_feature_means(data, all_indices);
    const std::vector<float> full_stds = compute_feature_stds(data, all_indices, full_means);
    const Tensor full_x = build_feature_tensor(data, all_indices, full_means, full_stds);
    const Tensor full_y = build_target_tensor(data, all_indices);
    const std::vector<std::vector<float>> full_features = build_feature_matrix(data, all_indices, full_means, full_stds);
    const std::vector<int> full_labels = data.classification
        ? build_class_vector(data, all_indices)
        : std::vector<int>{};
    const std::vector<float> full_targets = data.classification
        ? std::vector<float>{}
        : build_regression_vector(data, all_indices);

    std::vector<float> final_loss_history;

    const std::string run_id = make_run_id();
    const std::filesystem::path run_dir = artifact_root() / run_id;
    std::filesystem::create_directories(run_dir);

    std::vector<DownloadArtifact> downloads;
    if (is_neural_candidate(best->name)) {
        Sequential final_model = build_candidate_model(best->name,
                                                       full_x.shape[1],
                                                       full_y.shape[1]);

        Trainer final_trainer;
        final_trainer.set_static_graph_mode(true);
        final_trainer.set_gradient_clip_value(1.0f);
        final_trainer.set_precision_float64_accum(true);
        const int batch_size = std::max(1, std::min(16, full_x.shape[0]));
        const float learning_rate = data.classification ? 0.01f : 0.005f;
        final_trainer.train(final_model, full_x, full_y, epochs, learning_rate, batch_size);
        final_loss_history = final_trainer.get_loss_history();

        const std::filesystem::path model_path = run_dir / "trained_model.nn";
        final_model.save(model_path.string());

        const std::filesystem::path loss_curve_path = run_dir / "loss_curve.csv";
        Plotter::save_loss_curve(final_loss_history, loss_curve_path.string());

        const int graph_rows = std::max(1, std::min(8, full_x.shape[0]));
        Node* graph_input = new LeafNode(slice_first_rows(full_x, graph_rows));
        Node* graph_output = final_model.forward(graph_input);
        const std::filesystem::path graph_path = run_dir / "graph.dot";
        GraphExporter::export_to_dot(graph_output, graph_path.string());
        std::vector<Node*> params;
        final_model.parameters(params);
        cleanup_graph(graph_output, params);

        downloads = {
            {"Model Weights", "trained_model.nn"},
            {"Model Architecture", "trained_model.nn.json"},
            {"Metadata", "metadata.json"},
            {"Loss CSV", "loss_curve.csv"},
            {"Model Comparison", "model_comparison.csv"},
            {"Graph DOT", "graph.dot"}
        };
    } else {
        std::unique_ptr<ClassicalModel> final_model = build_classical_model(best->name, data.classification);
        if (data.classification) {
            final_model->fit_classification(full_features, full_labels, full_y.shape[1], epochs);
        } else {
            final_model->fit_regression(full_features, full_targets, epochs);
        }

        const std::filesystem::path model_path = run_dir / "trained_model.json";
        save_classical_model_file(model_path, *final_model, data, full_means, full_stds, data.classification ? "classification" : "regression");

        downloads = {
            {"Model File", "trained_model.json"},
            {"Metadata", "metadata.json"},
            {"Model Comparison", "model_comparison.csv"}
        };
    }

    std::vector<CandidateSummary> candidate_summaries;
    candidate_summaries.reserve(outcomes.size());
    for (const CandidateOutcome& outcome : outcomes) {
        CandidateSummary summary;
        summary.name = outcome.name;
        summary.train_metric = outcome.train_metric;
        summary.validation_metric = outcome.validation_metric;
        candidate_summaries.push_back(summary);
    }

    const std::filesystem::path comparison_csv_path = run_dir / "model_comparison.csv";
    save_comparison_csv(comparison_csv_path, candidate_summaries);

    const std::string metric_name = data.classification ? "Accuracy" : "RMSE";
    const std::string task_name = data.classification ? "classification" : "regression";
    const std::filesystem::path metadata_path = run_dir / "metadata.json";
    save_metadata(metadata_path,
                  data,
                  full_means,
                  full_stds,
                  source_name,
                  best->name,
                  task_name,
                  metric_name,
                  best->validation_metric);

    RunResult result;
    result.run_id = run_id;
    result.task = task_name;
    result.metric_name = metric_name;
    result.maximize_metric = data.classification;
    result.dataset.samples = static_cast<int>(data.features.size());
    result.dataset.features = static_cast<int>(data.feature_names.size());
    result.dataset.target_size = data.classification
        ? static_cast<int>(data.class_names.size())
        : 1;
    result.dataset.classification = data.classification;
    result.dataset.feature_names = data.feature_names;
    result.dataset.class_names = data.class_names;
    result.candidates = candidate_summaries;
    result.best_model_name = best->name;
    result.best_metric = best->validation_metric;
    result.loss_history = final_loss_history;
    result.downloads = downloads;

    return result;
}

} // namespace webtrain
