# NEXUS-GOD Engine

Production-style deep learning framework in modern C++17 with custom tensor ops, autodiff, ANN/CNN/RNN/Transformer support, AutoML selection, CLI workflows, config files, and training visualization artifacts.

## Overview

NEXUS-GOD Engine is a full-stack ML engine implemented from scratch in C++.

It supports:

- Custom tensor engine and autodiff graph
- Model APIs with sequential composition and auto-selection
- ANN, CNN, RNN, and Transformer blocks
- Trainer with SGD/Adam, loss selection, scheduling, and checkpointing
- AutoML heuristics for model type, optimizer, and learning rate
- CLI + YAML config workflow for reproducible training runs
- Computation graph export to DOT and loss curve export to CSV

## Key Features

- Custom Tensor Engine
- Reverse-Mode Autodiff
- ANN/CNN/RNN/Transformer Support
- AutoML Model + Optimizer + LR Selection
- CLI + YAML Configuration System
- Graph Visualization (DOT)
- Training Logs and Loss Curves (CSV)

## Installation

### Requirements

- C++17 compiler
- CMake 3.16+
- Python 3.x for benchmark scripts (optional)
- PyTorch for comparison benchmark (optional)

### Build

```bash
cmake -S . -B build
cmake --build build --config Debug
```

## Usage

### Train from CLI

```bash
./train --model transformer --epochs 10
```

Windows (from repo root):

```powershell
.\build\Debug\train.exe --model transformer --epochs 10
```

### Train with config + CLI override

```powershell
.\build\Debug\train.exe --config config/default.yaml --epochs 10 --lr 0.001
```

### AutoModel API usage

```cpp
AutoModel model;
model.fit(X, Y, 50, 0.01f, 32);
```

## Example Outputs

### Trainer log

```text
[AutoModel] AutoML selected model: ANN
Trainer started. Epochs = 5
[Trainer] Auto loss selected: MSE | Optimizer: Adam
[Epoch 1/5] LR: 0.0012 | Avg Loss: 3.10191 | ...
[Epoch 5/5] LR: 0.000857143 | Avg Loss: 2.98312 | ...
[Benchmark] Training time: 7.1301 ms
```

### Graph export (DOT)

```text
digraph G {
  rankdir=LR;
  node0 [label="Leaf\n[32,4,16]", shape=box];
  node1 [label="Leaf\n[32,4,16]", shape=box];
  node0 -> node2;
  ...
}
```

Render graph image:

```bash
dot -Tpng graph.dot -o graph.png
```

### Loss curve CSV

```text
epoch,loss
1,0.633782
2,0.632077
3,0.630527
...
20,0.615147
```

## Benchmark Results (Engine vs PyTorch)

Environment: local Windows run, Debug build, same synthetic regression setup where applicable.

| Framework | Samples | Epochs | Training Time (ms) | Time/Epoch (ms) | Final Loss |
|---|---:|---:|---:|---:|---:|
| NEXUS-GOD Engine | 1000 | 50 | 197.3020 | 3.9461 | 0.120158 |
| PyTorch (reference) | 1000 | 50 | 47.4946 | 0.9499 | 0.032282 |

Additional engine micro-benchmark output:

- MatMul 128x128 mean: 0.61465 ms
- AutoModel fit mean (small 5-epoch loop): 7.55159 ms

Benchmark commands:

```powershell
.\build\Debug\test_benchmark.exe
c:/Users/Kunal/OneDrive/Desktop/GOD_ENGINE_V2/.venv/Scripts/python.exe benchmarks/pytorch_same_model.py
```

## Folder Structure

```text
autodiff/       # graph nodes, backward engine
tensor/         # tensor core and memory utilities
layers/         # ANN/CNN/RNN/Transformer layers
trainer/        # loss, optimizers, train loop
engine/         # sequential + automodel APIs
automl/         # data analyzer + model/training selectors
tools/          # CLI, config loader, plotter, graph exporter
config/         # YAML defaults
tests/          # unit and integration tests
benchmarks/     # PyTorch/TensorFlow comparison scripts
```

## Architecture Summary

The full system flow is documented in ARCHITECTURE.md:

Tensor -> Autodiff Graph -> Layers -> Trainer -> AutoML -> CLI/Config -> Artifacts

Artifacts include:

- Model checkpoints
- CSV training curves
- DOT computation graphs

## Future Improvements

- Add Release-mode benchmark dashboard with CI publishing
- Add ONNX export adapter
- Add mixed precision and vectorized kernels
- Add dataset ingestion presets for common public datasets
- Add lightweight inference-only runtime binary

## License

Educational and research use.
