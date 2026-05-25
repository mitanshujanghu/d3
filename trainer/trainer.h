#pragma once

#include "../engine/model.h"
#include "loss.h"
#include "optimizer.h"
#include "graph.h"

#include <string>
#include <vector>

class Trainer {
private:
    enum class OptimizerPreference {
        Auto,
        SGD,
        Adam
    };

    enum class PrecisionMode {
        Float32,
        Float64Accum
    };

    enum class GradientClipMode {
        None,
        ByValue,
        ByNorm
    };

    std::vector<float> loss_history;
    bool static_graph_mode = false;
    float gradient_clip_value = 0.0f;
    float gradient_clip_norm = 0.0f;
    GradientClipMode gradient_clip_mode = GradientClipMode::None;
    PrecisionMode precision_mode = PrecisionMode::Float32;
    float label_smoothing = 0.0f;
    int checkpoint_interval = 0;
    std::string checkpoint_path;
    bool resume_from_checkpoint = false;
    std::string resume_checkpoint_path;
    OptimizerPreference optimizer_preference = OptimizerPreference::Auto;

public:
    void train(
        Model& model,
        const Tensor& X,
        const Tensor& Y,
        int epochs,
        float lr,
        int batch_size = 1
    );

    void set_static_graph_mode(bool enabled) {
        static_graph_mode = enabled;
    }

    void set_gradient_clip_value(float clip_value) {
        gradient_clip_value = clip_value;
        if (clip_value > 0.0f) {
            gradient_clip_mode = GradientClipMode::ByValue;
        } else if (gradient_clip_mode == GradientClipMode::ByValue) {
            gradient_clip_mode = GradientClipMode::None;
        }
    }

    void set_gradient_clip_norm(float clip_norm) {
        gradient_clip_norm = clip_norm;
        if (clip_norm > 0.0f) {
            gradient_clip_mode = GradientClipMode::ByNorm;
        } else if (gradient_clip_mode == GradientClipMode::ByNorm) {
            gradient_clip_mode = GradientClipMode::None;
        }
    }

    void set_precision_float64_accum(bool enabled) {
        precision_mode = enabled
            ? PrecisionMode::Float64Accum
            : PrecisionMode::Float32;
    }

    void set_label_smoothing(float value) {
        if (value < 0.0f) {
            label_smoothing = 0.0f;
        } else if (value > 0.99f) {
            label_smoothing = 0.99f;
        } else {
            label_smoothing = value;
        }
    }

    void set_checkpointing(const std::string& path, int every_n_epochs) {
        checkpoint_path = path;
        checkpoint_interval = every_n_epochs;
    }

    void load_checkpoint(const std::string& path) {
        resume_checkpoint_path = path;
        resume_from_checkpoint = true;
    }

    void set_optimizer(const std::string& name);

    void clear_optimizer_override() {
        optimizer_preference = OptimizerPreference::Auto;
    }

    bool is_static_graph_mode() const {
        return static_graph_mode;
    }

    float get_gradient_clip_value() const {
        return gradient_clip_value;
    }

    float get_gradient_clip_norm() const {
        return gradient_clip_norm;
    }

    bool is_float64_accum() const {
        return precision_mode == PrecisionMode::Float64Accum;
    }

    float get_label_smoothing() const {
        return label_smoothing;
    }

    bool is_clip_by_value() const {
        return gradient_clip_mode == GradientClipMode::ByValue;
    }

    bool is_clip_by_norm() const {
        return gradient_clip_mode == GradientClipMode::ByNorm;
    }

    const std::vector<float>& get_loss_history() const {
        return loss_history;
    }

    std::string get_optimizer_preference() const;
};
