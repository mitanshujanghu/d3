import csv
import time


def maybe_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception as exc:  # pragma: no cover
        print(f"PyTorch not available: {exc}")
        return None


def run_benchmark(warmup_runs=3, timed_runs=10):
    torch = maybe_import_torch()
    if torch is None:
        return None

    torch.set_num_threads(1)

    a = torch.randn(128, 128, dtype=torch.float32)
    b = torch.randn(128, 128, dtype=torch.float32)

    for _ in range(warmup_runs):
        _ = a @ b

    samples = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = a @ b
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000.0)

    return {
        "metric": "matmul_128x128",
        "mean_ms": sum(samples) / len(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
    }


def make_demo_xy(torch):
    x = torch.zeros((8, 2), dtype=torch.float32)
    y = torch.zeros((8, 1), dtype=torch.float32)
    for i in range(8):
        a = float(i) * 0.1
        b = float(7 - i) * 0.1
        x[i, 0] = a
        x[i, 1] = b
        y[i, 0] = 2.0 * a + 3.0 * b
    return x, y


def run_fit_benchmark(torch, warmup_runs=3, timed_runs=10):
    x, y = make_demo_xy(torch)

    samples = []
    for i in range(warmup_runs + timed_runs):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = torch.nn.MSELoss()

        t0 = time.perf_counter()
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
        t1 = time.perf_counter()

        if i >= warmup_runs:
            samples.append((t1 - t0) * 1000.0)

    return {
        "metric": "fit_small_5epochs",
        "mean_ms": sum(samples) / len(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
    }


def main():
    matmul_result = run_benchmark()
    if matmul_result is None:
        return

    torch = maybe_import_torch()
    if torch is None:
        return
    fit_result = run_fit_benchmark(torch)

    with open("week5_pytorch_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["metric", "mean_ms", "min_ms", "max_ms", "warmup_runs", "timed_runs"],
        )
        writer.writeheader()
        writer.writerow(matmul_result)
        writer.writerow(fit_result)

    print("Wrote week5_pytorch_benchmark.csv")


if __name__ == "__main__":
    main()
