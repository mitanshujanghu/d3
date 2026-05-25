#include "model_selector.h"

std::string ModelSelector::select_model(const DataInfo& info)
{
    if (info.is_sequence) {
        if (info.sequence_length > 20) {
            return "transformer";
        }
        return "rnn";
    }

    if (info.input_dims <= 1) {
        return "ann";
    }

    if (info.input_dims == 2) {
        return "cnn";
    }

    return "cnn";
}
