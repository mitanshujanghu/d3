import csv
from pathlib import Path


ROOT = Path(".")
FILES = {
    "cpp": ROOT / "week5_cpp_benchmark.csv",
    "pytorch": ROOT / "week5_pytorch_benchmark.csv",
    "tensorflow": ROOT / "week5_tensorflow_benchmark.csv",
}


def load_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value, fallback=0.0):
    try:
        return float(value)
    except Exception:
        return fallback


def main():
    rows = {name: load_csv(path) for name, path in FILES.items()}

    out_md = ["# Week 5 Benchmark Comparison", ""]
    out_md.append("| Framework | Metric | Mean (ms) | Min (ms) | Max (ms) |")
    out_md.append("|---|---|---:|---:|---:|")

    for framework, framework_rows in rows.items():
        if not framework_rows:
            out_md.append(f"| {framework} | missing | - | - | - |")
            continue

        for row in framework_rows:
            out_md.append(
                "| {fw} | {metric} | {mean:.4f} | {mn:.4f} | {mx:.4f} |".format(
                    fw=framework,
                    metric=row.get("metric", "unknown"),
                    mean=to_float(row.get("mean_ms")),
                    mn=to_float(row.get("min_ms")),
                    mx=to_float(row.get("max_ms")),
                )
            )

    cpp_rows = rows.get("cpp", [])
    if cpp_rows:
        cpp_by_metric = {r.get("metric", "unknown"): to_float(r.get("mean_ms")) for r in cpp_rows}
        out_md.append("")
        out_md.append("## Speed Ratios vs C++")
        out_md.append("")
        out_md.append("| Framework | Metric | Ratio (framework / cpp) |")
        out_md.append("|---|---|---:|")

        for framework in ("pytorch", "tensorflow"):
            framework_rows = rows.get(framework, [])
            if not framework_rows:
                out_md.append(f"| {framework} | missing | - |")
                continue

            for row in framework_rows:
                metric = row.get("metric", "unknown")
                cpp_mean = cpp_by_metric.get(metric)
                fw_mean = to_float(row.get("mean_ms"))
                if cpp_mean and cpp_mean > 0:
                    ratio = fw_mean / cpp_mean
                    out_md.append(f"| {framework} | {metric} | {ratio:.4f} |")
                else:
                    out_md.append(f"| {framework} | {metric} | - |")

    output_path = ROOT / "week5_comparison_report.md"
    output_path.write_text("\n".join(out_md) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
