import csv
import gc
import sys
import tracemalloc as mem
import numpy as np
from math import isclose
from time import perf_counter
from statistics import median
from argparse import ArgumentParser
from pathlib import Path
from typing import Callable
from matplotlib import pyplot as plt
from scipy.optimize import linear_sum_assignment

from models import (
    Matrix,
    generate_cost_matrix,
    hungarian,
    naive_assignment,
    read_matrix_from_txt,
    write_matrix_to_txt,
)

BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmark_data"
BENCHMARK_SIZES = (2, 3, 4, 5, 6, 7, 8)#, 9, 16, 32, 64, 128, 256)
NAIVE_MAX_SIZE = 9
DEFAULT_SAMPLE_COUNT = 100
DATA_SIZES = tuple(sorted(set(BENCHMARK_SIZES + (512, 1024))))
CSV_FIELDS = (
    "language",
    "algorithm",
    "mode",
    "n",
    "samples",
    "runtime_ms",
    "memory_bytes",
    "total_cost",
)

def ensure_large_data_files(directory: str | Path = BENCHMARK_DIR) -> dict[int, Path]:
    """Create reproducible square text datasets if they do not already exist."""

    directory = Path(directory)
    paths = {}
    for size in DATA_SIZES:
        path = directory / f"assignment_{size}x{size}.txt"
        if not path.exists():
            matrix = generate_cost_matrix(size, size, seed=20261130 + size)
            write_matrix_to_txt(matrix, path)
        paths[size] = path
    return paths

def scipy_assignment(matrix: Matrix, maximize: bool = False) -> dict[int, int]:
    """Adapt SciPy's row/column result to the worker-to-job map used here."""

    rows, columns = matrix.get_shape()
    values = np.asarray(
        [matrix.get_row(row) for row in range(rows)],
        dtype=float,
    ).reshape(rows, columns)
    assigned_rows, assigned_columns = linear_sum_assignment(values, maximize=maximize)
    return {
        int(worker): int(job)
        for worker, job in zip(assigned_rows, assigned_columns)
    }

def assignment_cost(matrix: Matrix, assignment: dict[int, int]) -> float:
    return sum(float(matrix[worker, job]) for worker, job in assignment.items())

def measure(
    algorithm: Callable[[], dict[int, int]],
    repeats: int,
    measure_memory: bool = True,
) -> tuple[float, int, dict[int, int]]:
    """Return median runtime, optional traced peak memory, and the final result."""

    timings = []
    result = {}
    for _ in range(repeats):
        start = perf_counter()
        result = algorithm()
        timings.append((perf_counter() - start) * 1000)

    peak_bytes = 0
    if measure_memory:
        gc.collect()
        mem.start()
        algorithm()
        _, peak_bytes = mem.get_traced_memory()
        mem.stop()
    return median(timings), peak_bytes, result

def run_benchmarks(
    output_dir: str | Path = Path(__file__).resolve().parent,
    repeats: int = 3,
    samples: int = DEFAULT_SAMPLE_COUNT,
) -> list[dict[str, str | int | float]]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if samples < 1:
        raise ValueError("samples must be at least 1")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Preparing benchmark data for {samples} samples per size/mode...",
        flush=True,
    )
    data_paths = ensure_large_data_files(output_dir / "benchmark_data")

    records: list[dict] = []
    completed_samples = 0
    total_samples = len(BENCHMARK_SIZES) * samples
    benchmark_start = perf_counter()

    for size in BENCHMARK_SIZES:
        results = {
            mode: {"times": {}, "memory": {}, "costs": {}}
            for mode in ("min", "max")
        }

        for sample in range(samples):
            if sample == 0:
                matrix = read_matrix_from_txt(data_paths[size])
            else:
                matrix = generate_cost_matrix(
                    size,
                    size,
                    seed=20261130 + size * 1_000_000 + sample,
                )

            for mode, maximize in (("min", False), ("max", True)):
                algorithms = {
                    "scipy": lambda matrix=matrix: scipy_assignment(matrix, maximize),
                    "custom": lambda matrix=matrix: hungarian(
                        size, size, matrix, key=maximize
                    ),
                }
                if size <= NAIVE_MAX_SIZE:
                    algorithms["naive"] = lambda matrix=matrix: naive_assignment(
                        size, size, matrix, key=maximize
                    )

                expected_cost = None
                for name, run in algorithms.items():
                    runtime_ms, peak_bytes, assignment = measure(
                        run,
                        repeats,
                        measure_memory=(sample == 0),
                    )
                    total_cost = assignment_cost(matrix, assignment)
                    if expected_cost is None:
                        expected_cost = total_cost
                    elif not isclose(
                        total_cost,
                        expected_cost,
                        rel_tol=1e-10,
                        abs_tol=1e-8,
                    ):
                        raise AssertionError(
                            f"{name} returned cost {total_cost}, expected {expected_cost} "
                            f"for n={size}, sample={sample}, mode={mode}"
                        )

                    mode_results = results[mode]
                    mode_results["times"].setdefault(name, []).append(runtime_ms)
                    mode_results["memory"][name] = max(
                        mode_results["memory"].get(name, 0),
                        peak_bytes,
                    )
                    mode_results["costs"][name] = (
                        mode_results["costs"].get(name, 0.0) + total_cost
                    )

            completed_samples += 1
            elapsed = perf_counter() - benchmark_start
            eta = elapsed / completed_samples * (total_samples - completed_samples)
            print(
                f"\rProgress: {completed_samples}/{total_samples} matrices "
                f"({completed_samples / total_samples:.0%}), size={size}, "
                f"elapsed={elapsed:.1f}s, ETA={eta:.1f}s",
                end="",
                flush=True,
            )

        for mode in ("min", "max"):
            mode_results = results[mode]
            for name, timings in mode_results["times"].items():
                records.append({
                    "language": "python",
                    "algorithm": name,
                    "mode": mode,
                    "n": size,
                    "samples": samples,
                    "runtime_ms": median(timings),
                    "memory_bytes": mode_results["memory"][name],
                    "total_cost": mode_results["costs"][name] / samples,
                })

    print()
    csv_path = output_dir / "benchmark_python.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    print_results(records)
    plot_records = records
    cpp_csv = output_dir / "benchmark_cpp.csv"
    if cpp_csv.exists():
        with cpp_csv.open(newline="", encoding="utf-8") as file:
            plot_records = records + list(csv.DictReader(file))
    plot_results(plot_records, output_dir / "benchmark_runtime.png")
    print(f"\nData files: {output_dir / 'benchmark_data'}")
    print(f"Results: {csv_path}")
    print(f"Plot: {output_dir / 'benchmark_runtime.png'}")
    print(
        f"Completed {samples} matrices per size and mode "
        f"({repeats} timing repeats per matrix)."
    )
    print(
        "Memory is Python-traced on the first matrix per size/mode; "
        "native NumPy/SciPy allocations may be omitted."
    )
    return records

def print_results(records: list[dict]) -> None:
    print(f"{'Language':<8} {'Algorithm':<8} {'Mode':<4} {'n':>5} "
          f"{'Samples':>8} {'Time (ms)':>12} {'Memory (KiB)':>14} {'Avg cost':>12}")
    print("-" * 70)
    for row in records:
        print(
            f"{row['language']:<8} {row['algorithm']:<8} {row['mode']:<4} "
            f"{row['n']:>5} {row['samples']:>8} {row['runtime_ms']:>12.3f} "
            f"{(row['memory_bytes']) / 1024:>14.1f} {row['total_cost']:>12.1f}"
        )

def plot_results(
    records: list[dict[str, str | int | float]],
    output_path: str | Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    colors = {"custom": "tab:blue", "scipy": "tab:green", "naive": "tab:red"}
    for axis, mode in zip(axes, ("min", "max")):
        mode_records = [row for row in records if row["mode"] == mode]
        for language, algorithm in sorted({
            (str(row["language"]), str(row["algorithm"]))
            for row in mode_records
        }):
            selected = sorted(
                (
                    row for row in mode_records
                    if row["language"] == language and row["algorithm"] == algorithm
                ),
                key=lambda row: int(row["n"]),
            )
            axis.plot(
                [int(row["n"]) for row in selected],
                [float(row["runtime_ms"]) for row in selected],
                marker="o",
                linestyle="-" if language == "python" else "-.",
                label=f"{language} {algorithm}",
                color=colors.get(algorithm),
            )

        custom = sorted(
            (
                row for row in mode_records
                if row["language"] == "python" and row["algorithm"] == "custom"
            ),
            key=lambda row: int(row["n"]),
        )
        anchor_size = int(custom[-1]["n"])
        anchor_time = float(custom[-1]["runtime_ms"])
        theory_sizes = np.asarray([int(row["n"]) for row in custom], dtype=float)
        axis.plot(
            theory_sizes,
            anchor_time * (theory_sizes / anchor_size) ** 3,
            linestyle="--",
            color="black",
            label="O(n^3), scaled",
        )
        axis.plot(
            theory_sizes,
            anchor_time * (theory_sizes / anchor_size) ** 4,
            linestyle=":",
            color="gray",
            label="O(n^4), scaled",
        )
        axis.set_title("Minimization" if mode == "min" else "Maximization")
        axis.set_xlabel("Workers / jobs (n)")
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()

    axes[0].set_ylabel("Median runtime (ms)")
    figure.suptitle("Assignment algorithm runtime")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

def main() -> None:
    parser = ArgumentParser(description="Benchmark assignment algorithms.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--samples",
        type=int,
        help=f"number of generated matrices per size and mode (default: {DEFAULT_SAMPLE_COUNT})",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    samples = args.samples
    if samples is None:
        if sys.stdin.isatty():
            entered = input(
                f"Number of samples per size and mode [{DEFAULT_SAMPLE_COUNT}]: "
            ).strip()
            try:
                samples = DEFAULT_SAMPLE_COUNT if not entered else int(entered)
            except ValueError:
                parser.error("--samples must be a positive integer")
        else:
            samples = DEFAULT_SAMPLE_COUNT

    if samples < 1:
        parser.error("--samples must be a positive integer")

    run_benchmarks(args.output_dir, args.repeats, samples)

if __name__ == "__main__":
    main()
