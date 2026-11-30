#include "models.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Measurement {
    double milliseconds;
    std::size_t memory_bytes;
    std::map<std::size_t, std::size_t> assignment;
};

Matrix generate_matrix(std::size_t size) {
    std::mt19937 generator(static_cast<std::uint32_t>(20261130 + size));
    std::uniform_int_distribution<int> cost(-1000, 1000);
    std::vector<double> values(size * size);

    for (double& value : values) {
        value = cost(generator);
    }

    return Matrix(std::move(values), size, size);
}

std::map<std::size_t, std::size_t> naive_assignment(
    const Matrix& costs,
    bool maximize
) {
    const auto [workers, jobs] = costs.get_shape();
    std::vector<bool> used(jobs, false);
    std::vector<std::size_t> current(workers);
    std::map<std::size_t, std::size_t> best_assignment;
    double best_cost = maximize
        ? -std::numeric_limits<double>::infinity()
        : std::numeric_limits<double>::infinity();

    std::function<void(std::size_t, double)> search =
        [&](std::size_t worker, double total_cost) {
            if (worker == workers) {
                if ((maximize && total_cost > best_cost)
                    || (!maximize && total_cost < best_cost)) {
                    best_cost = total_cost;
                    best_assignment.clear();
                    for (std::size_t row = 0; row < workers; ++row) {
                        best_assignment[row] = current[row];
                    }
                }
                return;
            }

            for (std::size_t job = 0; job < jobs; ++job) {
                if (used[job]) {
                    continue;
                }
                used[job] = true;
                current[worker] = job;
                search(worker + 1, total_cost + costs(worker, job));
                used[job] = false;
            }
        };

    search(0, 0.0);
    return best_assignment;
}

double assignment_cost(
    const Matrix& costs,
    const std::map<std::size_t, std::size_t>& assignment
) {
    double total = 0.0;
    for (const auto& [worker, job] : assignment) {
        total += costs(worker, job);
    }
    return total;
}

template <typename Algorithm>
Measurement measure(Algorithm algorithm, int repeats, std::size_t memory_bytes) {
    std::vector<double> timings;
    std::map<std::size_t, std::size_t> assignment;

    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        assignment = algorithm();
        const auto finish = std::chrono::steady_clock::now();
        timings.push_back(
            std::chrono::duration<double, std::milli>(finish - start).count()
        );
    }

    std::sort(timings.begin(), timings.end());
    return {timings[timings.size() / 2], memory_bytes, std::move(assignment)};
}

std::size_t custom_memory_estimate(std::size_t workers, std::size_t jobs) {
    // Approximate temporary cost table, potentials, path, slack, and visited arrays.
    return workers * jobs * sizeof(double)
        + (workers + 1) * sizeof(double)
        + (jobs + 1) * (2 * sizeof(double) + 2 * sizeof(std::size_t) + sizeof(bool));
}

std::size_t naive_memory_estimate(std::size_t workers, std::size_t jobs) {
    // Excludes allocator overhead and the Matrix input.
    return (jobs + 7) / 8 + workers * (2 * sizeof(std::size_t) + sizeof(double));
}

void write_record(
    std::ofstream& output,
    const std::string& algorithm,
    const std::string& mode,
    std::size_t size,
    const Measurement& result,
    double total_cost
) {
    output << "cpp," << algorithm << ',' << mode << ',' << size << ','
           << std::setprecision(10) << result.milliseconds << ','
           << result.memory_bytes << ',' << total_cost << '\n';

    std::cout << std::left << std::setw(8) << algorithm << std::setw(5) << mode
              << std::right << std::setw(6) << size << std::setw(13)
              << std::fixed << std::setprecision(3) << result.milliseconds
              << std::setw(14) << result.memory_bytes << std::setw(13)
              << std::setprecision(1) << total_cost << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const std::string output_path = argc > 1 ? argv[1] : "benchmark_cpp.csv";
        constexpr int repeats = 3;
        const std::vector<std::size_t> sizes = {
            2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 64, 128, 256, 512
        };

        std::ofstream output(output_path);
        if (!output) {
            throw std::runtime_error("Cannot write benchmark results: " + output_path);
        }
        output << "language,algorithm,mode,n,runtime_ms,memory_bytes,total_cost\n";

        std::cout << "C++ assignment benchmark (median of " << repeats << " runs)\n"
                  << std::left << std::setw(10) << "Algorithm" << std::setw(5) << "Mode"
                  << std::right << std::setw(6) << "n" << std::setw(13) << "Time (ms)"
                  << std::setw(14) << "Memory (B)" << std::setw(13) << "Cost" << '\n';

        for (const std::size_t size : sizes) {
            const Matrix costs = generate_matrix(size);

            for (const bool maximize : {false, true}) {
                const std::string mode = maximize ? "max" : "min";
                const Measurement custom = measure(
                    [&] { return hungarian(size, size, costs, maximize); },
                    repeats,
                    custom_memory_estimate(size, size)
                );
                const double best_cost = assignment_cost(costs, custom.assignment);
                write_record(output, "custom", mode, size, custom, best_cost);

                if (size <= 9) {
                    const Measurement naive = measure(
                        [&] { return naive_assignment(costs, maximize); },
                        repeats,
                        naive_memory_estimate(size, size)
                    );
                    const double naive_cost = assignment_cost(costs, naive.assignment);
                    if (naive_cost != best_cost) {
                        throw std::runtime_error("Naive and custom results disagree");
                    }
                    write_record(output, "naive", mode, size, naive, naive_cost);
                }
            }
        }

        std::cout << "\nCSV results: " << output_path
                  << "\nC++ memory is an auxiliary-storage estimate, excluding input and allocator overhead.\n";
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }

    return 0;
}