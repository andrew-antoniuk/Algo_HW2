#include "models.hpp"

#include <iostream>
#include <utility>
#include <vector>

namespace {

void print_result(const Matrix& costs, bool maximize) {
    const auto [workers, jobs] = costs.get_shape();
    const auto assignment = hungarian(workers, jobs, costs, maximize);

    double total_cost = 0.0;
    std::cout << (maximize ? "Maximum" : "Minimum") << " assignment: ";

    for (const auto& [worker, job] : assignment) {
        std::cout << worker << " -> " << job << "  ";
        total_cost += costs(worker, job);
    }

    std::cout << "\nTotal cost: " << total_cost << "\n\n";
}

} // namespace

int main() {
    const std::size_t workers = 3;
    const std::size_t jobs = 4;

    const Matrix costs(
        {
            4, 1, 3, 2,
            2, 0, 5, 3,
            3, 2, 2, 1
        },
        workers,
        jobs
    );

    std::cout << costs << '\n';
    print_result(costs, false);
    print_result(costs, true);
    return 0;
}
