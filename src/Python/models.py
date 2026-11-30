import numpy as np
from typing import Sequence
from itertools import permutations
from pathlib import Path

from time import perf_counter
from functools import wraps
from typing import Callable, Any

class Matrix:
    def __init__(self, array, shape: tuple[int, int]) -> None:
        n, m = shape

        if not isinstance(n, int) or not isinstance(m, int) or n < 0 or m < 0:
            raise ValueError("Matrix shape dimensions must be non-negative integers")

        if len(array) != n * m:
            raise ValueError("The array length must fit the shape: len(arr) = rows * columns")

        self._M = np.array(array, dtype = float)
        self._row, self._col = n, m

    def get_shape(self) -> tuple[int, int]:
        return self._row, self._col

    def get_row(self, r: int) -> np.ndarray:
        start = r * self._col
        end = start + self._col
        return self._M[start:end]

    def get_col(self, c: int):
        return [self._M[row * self._col + c] for row in range(self._row)]

    def __getitem__(self, key: tuple[int, int]) -> Any:

        """
        Handles indexing and slicing only of these forms M[i, j], M[i, :], or M[:, j]
        """

        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("Index must be a pair like M[i, j], M[i, :], or M[:, j]")

        row, col = key

        # single item M[i, j]
        if isinstance(row, int) and row <= self._row and isinstance(col, int) and col <= self._col:
            return self._M[row * self._col + col]

        # entire row M[i, :]
        elif isinstance(row, int) and isinstance(col, slice):
            start = row * self._col
            end = start + self._col
            return self._M[start:end]

        # entire column M[:, j]
        elif isinstance(row, slice) and isinstance(col, int):
            return [self._M[r * self._col + col] for r in range(self._row)]

        raise TypeError("Unsupported index form; use M[i, j], M[i, :], or M[:, j]")

    def __setitem__(self, key: tuple[int, int], value):

        """
        Handles indexing and slicing only of these forms M[i, j], M[i, :], or M[:, j]
        """

        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("Index must be a pair like M[i, j], M[i, :], or M[:, j]")

        row, col = key

        # single item M[i, j]
        if isinstance(row, int) and row <= self._row and isinstance(col, int) and col <= self._col:
            self._M[row * self._col + col] = value
            return

        raise ValueError("")

    def fill_to_square(self, placeholder = 0) -> None:

        """
        Fill the rest of matrix with zeroes

        Time Complexity: O(N^2), where N = max(row, col)
        """

        size = max(self._row, self._col)
        matrix = self._M.reshape(self._row, self._col)

        self._M = np.pad(
            matrix,
            ((0, size - self._row), (0, size - self._col)),
            constant_values = placeholder
        ).flatten()

        self._row = self._col = size

    def rotate(self) -> None:

        """
        Rotates matrix by 90 degrees clockwise
        For example:

        | 1 2 3 |        | 7 4 1 |
        | 4 5 6 |   ->   | 8 5 2 |
        | 7 8 9 |        | 9 6 3 |

        """

        matrix = self._M.reshape(self._row, self._col)
        self._M = np.rot90(matrix).flatten()
        self._row, self._col = self._col, self._row

    def is_empty(self) -> bool:
        return self._row == 0 or self._col == 0

    def __str__(self) -> str:
        if self.is_empty():
            return "Matrix is empty"

        matrix = self._M.reshape(self._row, self._col)
        values = [[str(value) for value in row] for row in matrix]

        widths = [
            max(len(values[row][col]) for row in range(self._row))
            for col in range(self._col)
        ]

        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

        rows = [
            "|" + "|".join(
                f" {value.rjust(widths[col])} "
                for col, value in enumerate(row)
            ) + "|" for row in values
        ]

        return "\n".join([border, *rows, border])

def flatten(data) -> np.ndarray:

    """
    USE FOR 2D ARRAYS BEFORE PLUGGING INTO THE MATRIX CONSRUCTOR
    """

    return np.array(data).flatten()

def hungarian(n: int, m: int, C: Matrix, key: bool = False) -> dict[int, int]:

    """
    Find an optimal worker-to-job assignment.
    Returns a dictionary of zero-based worker indices to zero-based job indices.

    n, m - Matrix shape
    C - Matrix of costs; C_ij = assignment cost for worker I to job J
    key - direction; key=False for overall minimization, key=True for vice versa

    Time Complexity: O(n^2 * m), or O(n^3) for square matrices.
    """

    if n < 0 or m < 0 or n > m or C.get_shape() != (n, m):
        raise ValueError("Expected a cost matrix with shape (n, m) and n <= m")

    # negation turns maximization into minimization without changing assignments
    direction = -1 if key else 1
    costs = [
        [direction * float(value) for value in C.get_row(worker)]
        for worker in range(n)
    ]

    # potentials let each search compare reduced costs instead of rebuilding
    # a reduced matrix. p stores the current matching; way stores its path history
    # index 0 is a sentinel representing the worker currently being added

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for worker in range(1, n + 1):
        # start an augmenting-path search from this unmatched worker
        p[0] = worker
        # minv tracks the cheapest known connection to each unvisited job
        minv = [float("inf")] * (m + 1)
        # used marks jobs already reached by the current alternating tree
        used = [False] * (m + 1)
        job = 0

        while True:
            used[job] = True
            current_worker = p[job]
            delta = float("inf")
            next_job = 0

            for candidate in range(1, m + 1):
                if used[candidate]:
                    continue

                # account for the current dual prices when evaluating this edge.
                reduced_cost = (
                    costs[current_worker - 1][candidate - 1] - u[current_worker] - v[candidate]
                )

                if reduced_cost < minv[candidate]:
                    # Keep the cheapest route to this job and how that route arrived.
                    minv[candidate] = reduced_cost
                    way[candidate] = job

                if minv[candidate] < delta:
                    delta = minv[candidate]
                    next_job = candidate

            # shift prices by the smallest slack so at least one new edge becomes
            # tight, allowing the alternating tree to reach another job.
            for candidate in range(m + 1):
                if used[candidate]:
                    u[p[candidate]] += delta
                    v[candidate] -= delta

                else:
                    minv[candidate] -= delta

            job = next_job
            if p[job] == 0:
                break

        # follow the saved route backward to augment the matching by one worker.
        while job != 0:
            previous_job = way[job]
            p[job] = p[previous_job]
            job = previous_job

    # convert the job-to-worker matching into the requested worker-to-job map.
    assignment = [0] * n
    for job in range(1, m + 1):
        if p[job] != 0:
            assignment[p[job] - 1] = job - 1

    return dict(enumerate(assignment))

def naive_assignment(n: int, m: int, C: Matrix, key: bool = False) -> dict[int, int]:
    """
    Find an optimal assignment by testing every injective worker-to-job mapping.
    This factorial-time implementation is intended only for small benchmarks.
    """

    if n < 0 or m < 0 or n > m or C.get_shape() != (n, m):
        raise ValueError("Expected a cost matrix with shape (n, m) and n <= m")

    best_cost = float("-inf") if key else float("inf")
    best_assignment: dict[int, int] = {}

    for selected_jobs in permutations(range(m), n):
        total_cost = sum(float(C[worker, job]) for worker, job in enumerate(selected_jobs))
        if (key and total_cost > best_cost) or (not key and total_cost < best_cost):
            best_cost = total_cost
            best_assignment = dict(enumerate(selected_jobs))

    return best_assignment

def generate_cost_matrix(
    workers: int,
    jobs: int,
    seed: int | None = None,
    low: int = -1000,
    high: int = 1000
) -> Matrix:
    """Generate a reproducible rectangular integer-cost matrix."""

    if workers < 0 or jobs < 0 or workers > jobs:
        raise ValueError("Expected non-negative dimensions with workers <= jobs")
    if low > high:
        raise ValueError("low must be less than or equal to high")

    rng = np.random.default_rng(seed)
    values = rng.integers(low, high + 1, size=(workers, jobs))
    return Matrix(values.flatten(), (workers, jobs))

def write_matrix_to_txt(matrix: Matrix, path: str | Path) -> None:
    """Write a matrix as a `rows columns` header followed by one row per line."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows, columns = matrix.get_shape()

    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(f"{rows} {columns}\n")
        for row in range(rows):
            file.write(" ".join(format(float(value), ".17g") for value in matrix.get_row(row)))
            file.write("\n")

def read_matrix_from_txt(path: str | Path) -> Matrix:
    """Read the text format written by write_matrix_to_txt."""

    with Path(path).open("r", encoding="utf-8") as file:
        dimensions = file.readline().split()
        if len(dimensions) != 2:
            raise ValueError("The first line must contain the matrix row and column counts")

        try:
            rows, columns = map(int, dimensions)
        except ValueError as error:
            raise ValueError("Matrix dimensions must be integers") from error

        if rows < 0 or columns < 0:
            raise ValueError("Matrix dimensions must be non-negative")

        values = []
        for row in range(rows):
            line = file.readline()
            if not line:
                raise ValueError(f"Missing matrix data on row {row}")
            row_values = line.split()
            if len(row_values) != columns:
                raise ValueError(f"Expected {columns} values on row {row}")
            try:
                values.extend(map(float, row_values))
            except ValueError as error:
                raise ValueError(f"Invalid numeric value on row {row}") from error

        if any(line.strip() for line in file):
            raise ValueError("Unexpected data after the matrix values")

    return Matrix(values, (rows, columns))

def timer(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = perf_counter()
        result = func(*args, **kwargs)
        end_time = perf_counter()

        D = end_time - start_time
        if D < 1.0:
            print(f"[{func.__name__}] Час виконання: {D * 1000:.3f} мс")
        else:
            print(f"[{func.__name__}] Час виконання: {D:.4f} с")

        return result
    return wrapper
