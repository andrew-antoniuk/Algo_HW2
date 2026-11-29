import numpy as np
from models import Matrix, hungarian
from scipy.optimize import linear_sum_assignment

shape_1 = (3, 4)
sample_1 = np.array([
    4, 1, 3, 2,
    2, 0, 5, 3,
    3, 2, 2, 1
])

shape_2 = (5, 6)
sample_2 = np.array([
    9, 2, 7, 8, 6, 4,
    6, 4, 3, 7, 5, 8,
    5, 8, 1, 8, 3, 7,
    7, 6, 9, 4, 2, 5,
    8, 5, 6, 2, 7, 1
])

shape_3 = (10, 12)
sample_3 = np.array([
    9, 2, 7, 8, 6, 4, 3, 5, 1, 10, 12, 11,
    6, 4, 3, 7, 5, 8, 9, 2, 10, 1, 11, 12,
    5, 8, 1, 8, 3, 7, 2, 9, 4, 6, 12, 10,
    7, 6, 9, 4, 2, 5, 11, 3, 8, 12, 1, 10,
    8, 5, 6, 2, 7, 1, 4, 10, 3, 11, 9, 12,
    3, 7, 5, 9, 1, 6, 12, 4, 11, 8, 2, 10,
    2, 9, 4, 6, 8, 3, 5, 1, 12, 7, 10, 11,
    10, 3, 8, 1, 9, 2, 6, 12, 5, 4, 11, 7,
    1, 6, 2, 5, 4, 10, 8, 7, 3, 12, 9, 11,
    4, 10, 11, 3, 12, 9, 1, 6, 2, 5, 7, 8
])

def call_scipy_lsa(DATA: list | np.ndarray, SHAPE: tuple[int, int], key: bool = False) -> dict[int, int]:
    COSTS = np.array(DATA).reshape(SHAPE)
    ROWS, JOBS = linear_sum_assignment(COSTS, maximize = key)
    return dict(zip(ROWS.tolist(), JOBS.tolist()))

def display_custom(costs, workers, jobs):
    # MINIMUM
    assignment = hungarian(workers, jobs, costs, key = False)
    total_cost = sum(
        float(costs.get_row(worker)[job])
        for worker, job in assignment.items()
    )

    print(f"minimum: {assignment}, total cost: {total_cost:g}")

    # MAXIMUM
    assignment = hungarian(workers, jobs, costs, key = True)
    total_cost = sum(
        float(costs.get_row(worker)[job])
        for worker, job in assignment.items()
    )

    print(f"maximum: {assignment}, total cost: {total_cost:g}")

def display_scipy(data, costs, shape):

    """
    Compare against SciPy's reference implementation
    """

    assignment = call_scipy_lsa(data, shape, False)
    total_cost = sum(
        float(costs.get_row(worker)[job])
        for worker, job in assignment.items()
    )

    print(f"SciPy minimum: {assignment}, total cost: {total_cost:g}")

    assignment = call_scipy_lsa(data, shape, True)
    total_cost = sum(
        float(costs.get_row(worker)[job])
        for worker, job in assignment.items()
    )

    print(f"SciPy maximum: {assignment}, total cost: {total_cost:g}")

def main(data, shape) -> None:
    WORKERS, JOBS = shape
    costs = Matrix(data, (WORKERS, JOBS))

    print(f"{WORKERS} workers, {JOBS} jobs:")
    print(costs)

    display_custom(costs, WORKERS, JOBS)
    display_scipy(data, costs, (WORKERS, JOBS))

if __name__ == "__main__":
    main(sample_1, shape_1)
