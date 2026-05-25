# NEXUS-GOD Engine Architecture

## System Overview

The engine is organized as a layered pipeline:

1. Tensor runtime for storage and math operations
2. Autodiff graph for forward/backward dependency tracking
3. Layer stack for ANN/CNN/RNN/Transformer model composition
4. Trainer for loss selection, optimization, scheduling, and logging
5. AutoML heuristic layer for model and training policy selection
6. CLI + YAML layer for runtime configuration and execution

## End-to-End Flow

```text
				 +---------------------+
				 |   CLI + YAML Config |
				 +----------+----------+
							|
							v
				 +---------------------+
				 |       AutoML        |
				 | model/opt/lr select |
				 +----------+----------+
							|
							v
+-------------+    +--------+--------+    +------------------+
|   Tensor    +--->+   Autodiff      +--->+      Layers      |
|  Engine     |    |  Computation    |    | ANN/CNN/RNN/Trf  |
+-------------+    |     Graph       |    +---------+--------+
				   +--------+--------+              |
							|                       v
							|              +------------------+
							+------------->+     Trainer      |
										   | loss/opt/sched   |
										   +---------+--------+
													 |
													 v
										   +------------------+
										   | Artifacts        |
										   | .dot, .csv, logs |
										   +------------------+
```

## Module Map

```text
tensor/         Core tensor structure, allocation, math primitives
autodiff/       Node graph, execution order, gradient propagation
layers/         Trainable building blocks and model components
trainer/        Losses, optimizers, train loop, history
engine/         Sequential model and AutoModel API
automl/         DataAnalyzer, ModelSelector, TrainingSelector
tools/          CLI parser, config loader, plotter, graph exporter
config/         Default YAML configs
tests/          Verification for tensor/autodiff/layers/tools/automl
benchmarks/     Cross-framework benchmark scripts and reports
```

## Detailed Pipeline

### 1) Tensor Layer

- Stores dense numeric buffers and shape metadata
- Supports shape-driven operations used by graph nodes

### 2) Graph Layer (Autodiff)

- Every operation creates a node with parent dependencies
- Backward pass traverses reverse topological order
- Gradients are accumulated and then consumed by optimizers

### 3) Model Layer

- Sequential composition of layers
- Supports ANN, CNN, RNN, Transformer blocks
- Unified `forward` and `parameters` interfaces

### 4) Training Layer

- Chooses loss based on target format
- Supports SGD and Adam updates
- Maintains epoch-level loss history for plotting

### 5) AutoML Layer

- `DataAnalyzer` inspects sample count and shape patterns
- `ModelSelector` picks `ann`/`cnn`/`rnn`/`transformer`
- `TrainingSelector` sets optimizer and base learning rate

### 6) Tooling Layer

- CLI parses runtime overrides (`--model`, `--epochs`, `--lr`, ...)
- YAML loader provides defaults for reproducible runs
- Plotter exports `loss_curve.csv`
- Graph exporter writes `graph.dot`

## Runtime Sequence

```text
Config load -> CLI parse -> Merge overrides
		   -> Data analyze -> Auto model/training select
		   -> Build model -> Train
		   -> Export loss CSV + graph DOT
```

## Outputs

- `loss_curve.csv`: epoch-wise loss trend for plotting
- `graph.dot`: computation graph for Graphviz rendering
- trainer logs: epoch loss, timing, learning rate, optimizer mode

## Design Principles

- Deterministic, heuristic-based AutoML
- Modular CMake targets and low coupling between subsystems
- Reusable utilities instead of duplicated training/IO logic
- Clear artifact generation for observability and debugging
