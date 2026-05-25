#pragma once

#include <string>
#include <vector>

namespace webtrain {

struct CandidateSummary {
    std::string name;
    float train_metric = 0.0f;
    float validation_metric = 0.0f;
};

struct DatasetSummary {
    int samples = 0;
    int features = 0;
    int target_size = 0;
    bool classification = false;
    std::vector<std::string> feature_names;
    std::vector<std::string> class_names;
};

struct DownloadArtifact {
    std::string label;
    std::string filename;
};

struct RunResult {
    std::string run_id;
    std::string task;
    std::string metric_name;
    bool maximize_metric = false;
    DatasetSummary dataset;
    std::vector<CandidateSummary> candidates;
    std::string best_model_name;
    float best_metric = 0.0f;
    std::vector<float> loss_history;
    std::vector<DownloadArtifact> downloads;
};

RunResult run_training_workbench(const std::string& csv_text,
                                 const std::string& source_name,
                                 bool has_header,
                                 int epochs);

} // namespace webtrain
