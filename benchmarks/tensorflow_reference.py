import csv
import time


def maybe_import_tf():
    try:
        import tensorflow as tf  # type: ignore

        return tf
    except Exception as exc:  # pragma: no cover
        print(f"TensorFlow not available: {exc}")
        return None


def run_benchmark(warmup_runs=3, timed_runs=10):
    tf = maybe_import_tf()
    if tf is None:
        return None

    a = tf.random.normal([128, 128], dtype=tf.float32)
    b = tf.random.normal([128, 128], dtype=tf.float32)

    for _ in range(warmup_runs):
        _ = tf.matmul(a, b)

    samples = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        _ = tf.matmul(a, b)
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


def make_demo_xy(tf):
    x_rows = []
    y_rows = []
    for i in range(8):
        a = float(i) * 0.1
        b = float(7 - i) * 0.1
        x_rows.append([a, b])
        y_rows.append([2.0 * a + 3.0 * b])
    x = tf.constant(x_rows, dtype=tf.float32)
    y = tf.constant(y_rows, dtype=tf.float32)
    return x, y


def run_fit_benchmark(tf, warmup_runs=3, timed_runs=10):
    x, y = make_demo_xy(tf)
    samples = []

    for i in range(warmup_runs + timed_runs):
        model = tf.keras.Sequential(
            [
                tf.keras.Input(shape=(2,)),
                tf.keras.layers.Dense(1, use_bias=True),
            ]
        )
        opt = tf.keras.optimizers.SGD(learning_rate=0.01)
        loss_fn = tf.keras.losses.MeanSquaredError()

        t0 = time.perf_counter()
        for _ in range(5):
            with tf.GradientTape() as tape:
                pred = model(x, training=True)
                loss = loss_fn(y, pred)
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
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
    result = run_benchmark()
    if result is None:
        return

    tf = maybe_import_tf()
    if tf is None:
        return
    fit_result = run_fit_benchmark(tf)

    with open("week5_tensorflow_benchmark.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["metric", "mean_ms", "min_ms", "max_ms", "warmup_runs", "timed_runs"],
        )
        writer.writeheader()
        writer.writerow(result)
        writer.writerow(fit_result)

    print("Wrote week5_tensorflow_benchmark.csv")


if __name__ == "__main__":
    main()
