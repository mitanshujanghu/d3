import time
import importlib


def main():
    try:
        torch = importlib.import_module("torch")
        nn = importlib.import_module("torch.nn")
        optim = importlib.import_module("torch.optim")
    except Exception as exc:
        print(f"PyTorch not available: {exc}")
        return

    torch.manual_seed(42)

    samples = 1000
    in_features = 10
    epochs = 50

    x = torch.zeros((samples, in_features), dtype=torch.float32)
    y = torch.zeros((samples, 1), dtype=torch.float32)

    for i in range(samples):
        target = 0.0
        for j in range(in_features):
            v = float((i + j) % 37) * 0.01
            x[i, j] = v
            target += float(j + 1) * 0.05 * v
        y[i, 0] = target

    model = nn.Sequential(nn.Linear(in_features, 1))

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    model.train()

    t0 = time.perf_counter()
    final_loss = None
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu().item())
    t1 = time.perf_counter()

    total_ms = (t1 - t0) * 1000.0
    print("===== PYTORCH BENCHMARK =====")
    print(f"Samples: {samples}")
    print(f"Epochs: {epochs}")
    print(f"Time: {total_ms:.4f} ms")
    print(f"Time/epoch: {total_ms / epochs:.4f} ms")
    print(f"Final loss: {final_loss:.6f}")
    print("=============================")


if __name__ == "__main__":
    main()
