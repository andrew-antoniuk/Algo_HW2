# Homework 2 Report: Hungarian Algorithm for the Assignment Problem

**Variant:** 3
**Algorithm:** Hungarian algorithm with dual potentials
**Languages:** Python and C++17
**Reference implementation:** `scipy.optimize.linear_sum_assignment`

---

## 1. Problem statement

Let there be `n` workers and `m` jobs, where `n <= m`. The input is a cost matrix

\[
C = (C_{ij}) \in \mathbb{R}^{n\times m},
\]

where `C[i][j]` is the cost of assigning worker `i` to job `j`. Every worker must receive exactly one job, and no job may be assigned to more than one worker. When `n < m`, some jobs may remain unassigned.

The goal is to find an injective mapping

\[
\pi : \{1,\ldots,n\} \to \{1,\ldots,m\}
\]

that optimizes the total assignment cost:

\[
\min_{\pi}\sum_{i=1}^{n} C_{i,\pi(i)}
\qquad\text{or}\qquad
\max_{\pi}\sum_{i=1}^{n} C_{i,\pi(i)}.
\]

The output is the selected job for each worker and the corresponding total cost. Indices in the implementation are zero-based.

### Graph interpretation

The problem can be represented as a complete weighted bipartite graph. One part contains the workers, the other contains the jobs, and edge `(i, j)` has weight `C[i][j]`. A valid assignment is a matching that covers every worker. The algorithm must find a minimum-weight (or maximum-weight) such matching.

### Possible applications

The same model can describe assigning technicians to repair requests, machines to production tasks, drivers to deliveries, students to examination slots, or employees to shifts. The matrix may represent time, monetary cost, distance, or a penalty. For a maximization problem it may instead represent profit, utility, or expected benefit.

---

## 2. Algorithm overview

The implementation uses the potential-based version of the Hungarian algorithm. It does not repeatedly draw lines through zero entries. Instead, it maintains row and column potentials and builds an augmenting path for each worker.

For maximization, the implementation first transforms the input matrix:

\[
A_{ij} =
\begin{cases}
C_{ij}, & \text{for minimization},\\
-C_{ij}, & \text{for maximization}.
\end{cases}
\]

Minimizing the sum of `-C[i][j]` is equivalent to maximizing the original sum, so the same algorithm handles both modes.

### 2.1. Potentials and reduced costs

The algorithm maintains two arrays of potentials:

- `u[i]` — a potential for worker `i`;
- `v[j]` — a potential for job `j`.

For an edge `(i, j)`, its reduced cost (also called slack) is

\[
\bar A_{ij} = A_{ij} - u_i - v_j.
\]

An edge is called **tight** when its reduced cost is zero. The algorithm maintains a matching using tight edges and updates the potentials when it needs to reach another job.

The implementation also uses the following arrays:

| Array | Purpose |
|---|---|
| `p[j]` | Worker currently matched to job `j`; `p[0]` is a sentinel for the worker being added. |
| `way[j]` | Previous job on the alternating path used to reach job `j`; it is used to reconstruct the augmenting path. |
| `minv[j]` | Smallest known reduced cost from a worker already reached in the current search to an unreached job `j`. |
| `used[j]` | Marks jobs that are already in the current alternating search tree. |
| `u`, `v` | Dual potentials for workers and jobs. |

The arrays use one-based indexing internally. Index `0` is reserved as a sentinel, while the public result is converted back to zero-based worker and job indices.

### 2.2. One augmentation phase

Workers are processed one at a time. At the beginning of a phase, the current worker is unmatched and becomes the root of an alternating search tree.

1. Set the sentinel `p[0]` to the worker being added. Initialize all `minv` values to infinity, all `used` flags to false, and the current job to the sentinel `0`.
2. Mark the current job as used and obtain its matched worker from `p`.
3. For every job not yet used, calculate the reduced cost from the current worker. If it improves `minv[j]`, store the new value and remember the predecessor in `way[j]`.
4. Select the unreached job with the smallest `minv`. Let that value be `delta`.
5. Update the potentials: increase the potentials of workers in the tree by `delta`, decrease the potentials of jobs in the tree by `delta`, and subtract `delta` from the remaining `minv` values. At least one new edge becomes tight.
6. Continue from the selected job. If it is already matched, its worker joins the alternating tree and the search continues. If it is free, an augmenting path has been found.
7. Follow `way` backwards and update `p` along the path. This flips matched and unmatched edges along the path and increases the matching size by one.

After all `n` phases, every worker is matched to a distinct job. The implementation converts the job-to-worker representation in `p` into the requested worker-to-job mapping.

### 2.3. Pseudocode

```text
Hungarian(n, m, C, maximize):
    A = C if not maximize else -C
    u[0..n] = 0
    v[0..m] = 0
    p[0..m] = 0
    way[0..m] = 0

    for i = 1..n:
        p[0] = i
        minv[0..m] = infinity
        used[0..m] = false
        j0 = 0

        repeat:
            used[j0] = true
            i0 = p[j0]
            delta = infinity
            j1 = 0

            for j = 1..m where not used[j]:
                cur = A[i0, j] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            for j = 0..m:
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
        until p[j0] == 0

        repeat:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
        until j0 == 0

    return the inverse mapping represented by p
```

The pseudocode omits input validation and the final conversion of the matching to a dictionary, but follows the search and augmentation performed in both language implementations.

---

## 3. Correctness justification

The proof is given for minimization of the transformed matrix `A`. Since maximization is reduced to minimization by negating all costs, the same proof applies to both modes.

### 3.1. Linear-programming formulation

Introduce a binary variable `x[i][j]` that is `1` if worker `i` is assigned to job `j`, and `0` otherwise. The assignment problem can be written as

\[
\begin{aligned}
\min\quad & \sum_{i=1}^{n}\sum_{j=1}^{m} A_{ij}x_{ij}\\
\text{subject to}\quad
& \sum_{j=1}^{m}x_{ij}=1 && \text{for every worker } i,\\
& \sum_{i=1}^{n}x_{ij}\leq 1 && \text{for every job } j,\\
& x_{ij}\geq 0.
\end{aligned}
\]

The corresponding dual problem is

\[
\begin{aligned}
\max\quad & \sum_{i=1}^{n}u_i+\sum_{j=1}^{m}v_j\\
\text{subject to}\quad
& u_i+v_j\leq A_{ij} && \text{for all } i,j,\\
& v_j\leq 0 && \text{for every job } j.
\end{aligned}
\]

The worker potentials `u[i]` are unrestricted in sign. The job potentials `v[j]` are non-positive.

The dual constraints are equivalent to non-negative reduced costs:

\[
A_{ij}-u_i-v_j\geq 0.
\]

### 3.2. The matching remains feasible

Initially, the matching is empty. During a phase, the algorithm starts from one unmatched worker and searches through alternating unmatched and matched edges. When a free job is reached, the predecessor links in `way` describe an augmenting path.

Flipping the status of the edges along an augmenting path preserves the property that no two selected edges share an endpoint. The path starts at an unmatched worker and ends at an unmatched job, so the number of matched edges increases by exactly one. Thus, after phase `i`, exactly `i` workers are matched. After all `n` phases, every worker is assigned to a distinct job.

### 3.3. Potential updates preserve dual feasibility and create tight edges

For the current alternating tree, `minv[j]` stores the smallest known reduced cost to each job outside the tree. The algorithm chooses

\[
\delta = \min_{j\text{ not used}} minv[j].
\]

The potential update increases `u` for workers already in the tree and decreases `v` for jobs already in the tree. For an edge between a reached worker and an unreached job, its reduced cost decreases by `delta`. Since `delta` is the smallest available slack, no such reduced cost becomes negative, and at least one becomes zero. Edges between reached workers and reached jobs keep their reduced costs unchanged; edges incident to a reached job and an unreached worker become no less feasible because that job potential is decreased.

When the costs contain negative values, the first `delta` of a phase may also be negative. This first update adjusts the potential of the newly added root worker to its smallest available reduced cost; the remaining slacks for that phase become non-negative. Later updates then expand the tree through non-negative slack values. This is why the implementation can work with negative finite costs without first adding an arbitrary constant to the whole matrix.

Consequently, once all workers have been processed, the potentials satisfy the dual constraints. The implementation starts job potentials at zero and only decreases them. A job with a negative potential is in the alternating tree and remains matched after its augmentation; therefore every unmatched job has `v[j] = 0`.

### 3.4. The final assignment is optimal

Every selected edge is tight at the end of the algorithm, so for each assigned pair `(i, j)`:

\[
A_{ij}=u_i+v_j.
\]

Because every worker is assigned exactly once and every unassigned job has zero potential, the cost of the final assignment is

\[
\begin{aligned}
\sum_{(i,j)\text{ assigned}} A_{ij}
&= \sum_{i=1}^{n}u_i + \sum_{j=1}^{m}v_j.
\end{aligned}
\]

The right-hand side is the value of a feasible dual solution. The left-hand side is the value of a feasible primal assignment. Since their objective values are equal, weak duality implies that neither solution can be improved. Therefore, the returned assignment is optimal.

For maximization, the algorithm minimizes `-C`. The assignment minimizing the negated sum is exactly the assignment maximizing the original sum, so optimality follows for that mode as well.

---

## 4. Complexity analysis

Let `n` be the number of workers and `m` the number of jobs, with `n <= m`.

There are exactly `n` augmentation phases. In one phase, the alternating search can add at most `O(n)` matched jobs/workers to its tree, because there are only `n` workers. Each search iteration scans up to `m` jobs to update their slacks and selects the next job; the potential/slack update also scans at most `m` jobs. Therefore, one phase costs `O(nm)`, and all phases cost

\[
\boxed{O(n^2m)}.
\]

For a square matrix, `n = m`, giving the required

\[
\boxed{O(n^3)}.
\]

The algorithm stores the adjusted cost matrix using `O(nm)` memory. The potential arrays and the matching/search arrays require `O(n+m)` additional memory. Thus, the total auxiliary storage used by the implementations is `O(nm)` when the adjusted matrix copy is included; excluding that copy, the algorithmic arrays use `O(n+m)`.

### Why a straightforward zero-cover implementation can be slower

The traditional matrix-reduction presentation repeatedly searches for zeros, covers them with lines, finds the smallest uncovered value, and adjusts the matrix. A straightforward implementation may rescan all `n^2` cells to find and cover zeros and rescan them again to update the matrix. If this process performs up to `O(n^2)` adjustments, the repeated full-matrix scans lead to an `O(n^4)` implementation. This is an implementation-level bound, not an inherent lower bound for every zero-based Hungarian implementation: more careful data structures can also achieve cubic time.

The potential-based implementation in this project avoids repeatedly rebuilding and covering the zero structure. It stores potentials and the minimum slack to unreached jobs, which gives `O(n^3)` time for square matrices.

The exhaustive-search implementation included for benchmarking is a different baseline: it enumerates every injective assignment. For a square `n x n` matrix, it examines `n!` complete assignments (and the Python implementation recomputes each assignment sum), so its running time grows factorially rather than cubically.

---

## 5. Implementation

The repository contains two implementations of the same potential-based algorithm.

### 5.1. Python

Relevant files:

- `src/Python/models.py` — `Matrix`, `hungarian`, brute-force reference solver, matrix generation and text input/output helpers.
- `src/Python/main.py` — prepared examples and comparison with SciPy.
- `src/Python/bench.py` — randomized benchmark, CSV output and plotting.

The `Matrix` class stores values in a flattened NumPy array and provides matrix-shaped access. Before the main Hungarian search, `hungarian` validates the dimensions and builds an adjusted list of costs. The search itself is implemented with explicit Python loops and the potential, matching, predecessor, and slack arrays described above. The `key` argument selects maximization when it is `True`.

NumPy is used by the Python project for matrix storage, flattening and random data generation. SciPy is used as an external reference implementation in the example and benchmark code; it is not called by the custom `hungarian` function. The core search and path augmentation are handwritten.

### 5.2. C++

Relevant files:

- `src/C++/models.hpp` and `src/C++/models.cpp` — `Matrix` and `hungarian` declarations/implementation.
- `src/C++/main.cpp` — a small example program.
- `src/C++/bench.cpp` — the C++ benchmark and brute-force baseline.

The C++ implementation uses `std::vector` for the matrix and the arrays and returns a `std::map` from worker indices to job indices. It uses `double` for costs and potentials. It checks that the matrix dimensions are consistent, that `n <= m`, and that the input costs are finite. The `maximize` flag performs the same sign transformation as the Python version.

Both implementations use the same sentinel-based, one-based internal representation for the matching and predecessor arrays. The resulting mapping is converted to zero-based indices before it is returned.

### 5.3. Compilation and execution

The following commands are taken from the repository README and assume they are run from the repository root.

**Python benchmark** (Python 3.13, NumPy, SciPy and Matplotlib required):

```powershell
py -3.13 src\Python\bench.py --samples 5 --repeats 1
```

The default is 100 generated samples per size and mode, and the default timing repeat count is 3. Omitting `--samples` prompts for a value in an interactive terminal; in a non-interactive run it uses the default.

**C++ benchmark** (C++17 compiler):

```powershell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic src\C++\models.cpp src\C++\bench.cpp -o src\C++\bench.exe
.\src\C++\bench.exe
```

To write the C++ benchmark records to the location read by the Python plotting script, use:

```powershell
.\src\C++\bench.exe src\Python\benchmark_cpp.csv
py -3.13 src\Python\bench.py
```

The last command runs the Python benchmark again and regenerates `src/Python/benchmark_runtime.png` from the Python records and, if present, `src/Python/benchmark_cpp.csv`.

---

## 6. Correctness testing

### 6.1. Hand-crafted examples

The Python example file defines three rectangular matrices. I checked the custom solver against SciPy for both minimization and maximization on all three examples. The two smaller cases were also checked against the exhaustive-search solver. The default `main.py` entry point runs the first example; the second and third matrices are defined in the file and can be selected by calling `main` with their data and shapes.

| Example | Matrix size | Minimum cost | Maximum cost | Custom result vs. SciPy |
|---|---:|---:|---:|---|
| 1 | `3 x 4` | 4 | 11 | Match in both modes |
| 2 | `5 x 6` | 12 | 41 | Match in both modes |
| 3 | `10 x 12` | 10 | 111 | Match in both modes |

For Example 1, the matrix is

\[
C=\begin{bmatrix}
4&1&3&2\\
2&0&5&3\\
3&2&2&1
\end{bmatrix}.
\]

One optimal minimum assignment is `0 -> 1`, `1 -> 0`, `2 -> 3`, with total cost `1 + 2 + 1 = 4`. One optimal maximum assignment is `0 -> 0`, `1 -> 2`, `2 -> 1`, with total cost `4 + 5 + 2 = 11`.

### 6.2. Randomized Python tests

The stored `src/Python/benchmark_python.csv` contains results for matrix sizes `n = 2, 3, 4, 5, 6, 7, 8`, with 100 generated matrices per size. Both minimization and maximization are tested. This represents

\[
7\text{ sizes}\times100\text{ matrices}\times2\text{ modes}=1{,}400
\]

matrix-mode test instances.

For each instance, the benchmark runs:

1. SciPy's `linear_sum_assignment` as the reference;
2. the custom Hungarian implementation;
3. exhaustive search (`naive_assignment`), since these sizes are below the configured limit of 9.

It compares the objective values using `math.isclose` with relative tolerance `1e-10` and absolute tolerance `1e-8`. It intentionally compares objective values rather than requiring identical worker-to-job mappings, because more than one assignment may have the same optimal cost.

Matrices are generated deterministically with integer values in `[-1000, 1000]`, so the tests include negative as well as positive costs. The size and mode are used in the seed, making the test data reproducible.

### 6.3. Randomized C++ checks

The C++ benchmark covers square matrices of sizes

`2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 64, 128, 256, 512`.

For sizes up to 9, it runs both the custom implementation and the brute-force solver and stops with an error if their objective values differ. For larger sizes it measures the custom solver only, because exhaustive enumeration is no longer practical. Each reported runtime is the median of three executions. Matrices are generated deterministically from a fixed seed derived from the matrix size, with integer costs in `[-1000, 1000]`.

---

## 7. Benchmark results

### 7.1. Python: custom implementation vs. SciPy and exhaustive search

The following values are taken from `src/Python/benchmark_python.csv`. Times are in milliseconds and are medians recorded by the benchmark.

| `n` | SciPy min | Custom min | Naive min | SciPy max | Custom max | Naive max |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.00420 | 0.00670 | 0.00300 | 0.00390 | 0.00630 | 0.00300 |
| 3 | 0.00485 | 0.01010 | 0.00825 | 0.00440 | 0.00970 | 0.00790 |
| 4 | 0.00740 | 0.01875 | 0.04015 | 0.00620 | 0.01760 | 0.03885 |
| 5 | 0.01225 | 0.02930 | 0.22800 | 0.00825 | 0.02455 | 0.22400 |
| 6 | 0.01000 | 0.03495 | 1.57145 | 0.00900 | 0.03335 | 1.52220 |
| 7 | 0.00765 | 0.03125 | 9.31765 | 0.00840 | 0.03155 | 9.04785 |
| 8 | 0.00830 | 0.03995 | 81.27945 | 0.00890 | 0.03800 | 81.22865 |

The custom Python implementation is slower than SciPy on these small matrices. This is expected in a benchmark where a handwritten Python loop is compared with a compiled numerical library. The SciPy function is a correctness and performance reference, not an implementation of the same source code: the current SciPy documentation describes `linear_sum_assignment` as a modified Jonker-Volgenant algorithm.

The exhaustive-search baseline is competitive only for the smallest inputs. Its running time grows rapidly: for `n = 8`, it takes about `81 ms`, compared with about `0.038-0.040 ms` for the custom Hungarian implementation. This difference illustrates the practical advantage of a polynomial-time algorithm as the matrix size increases.

The timing values for small `n` are very short, so fixed interpreter, function-call and timer overhead has a noticeable influence. Small non-monotonic changes between adjacent sizes should not be interpreted as a violation of the asymptotic complexity.

### 7.2. C++: Hungarian vs. exhaustive search

The following table is taken from `src/C++/benchmark_cpp.csv`. Times are in milliseconds. The brute-force method is present only for `n <= 9`.

| `n` | Hungarian min | Brute force min | Hungarian max | Brute force max |
|---:|---:|---:|---:|---:|
| 2 | 0.0037 | 0.0042 | 0.0219 | 0.0043 |
| 3 | 0.0071 | 0.0031 | 0.0041 | 0.0083 |
| 4 | 0.0058 | 0.0078 | 0.0144 | 0.0099 |
| 5 | 0.0093 | 0.0528 | 0.0138 | 0.0433 |
| 6 | 0.0258 | 0.2157 | 0.0219 | 0.4048 |
| 7 | 0.0150 | 1.7677 | 0.0273 | 1.8594 |
| 8 | 0.0274 | 16.5994 | 0.0303 | 13.7029 |
| 9 | 0.0265 | 120.8455 | 0.0219 | 113.3405 |

At `n = 2-4`, the measured times are so small that measurement noise and fixed overhead can make either method appear faster. From `n = 5` onward, exhaustive search becomes progressively slower. At `n = 9`, it takes approximately `113-121 ms`, while the Hungarian implementation takes approximately `0.022-0.027 ms` in this run.

The larger C++ cases use the Hungarian implementation only:

| `n` | Hungarian min (ms) | Hungarian max (ms) |
|---:|---:|---:|
| 16 | 0.0456 | 0.0697 |
| 32 | 0.2897 | 0.4559 |
| 64 | 1.6443 | 2.5851 |
| 128 | 7.0707 | 7.9504 |
| 256 | 31.4586 | 38.6545 |
| 512 | 168.0002 | 210.7943 |

The runtime increases as the matrix grows, consistent with the cubic complexity of the square assignment problem. The observed ratios are not expected to equal exactly eight for every doubling of `n`: cache effects, memory allocation, compiler settings, timer resolution and other fixed costs influence finite-size measurements.

### 7.3. Existing runtime plot

The repository contains the following plot, generated by `src/Python/bench.py`:

![Assignment algorithm runtime comparison](src/Python/benchmark_runtime.png)

It displays minimization and maximization on logarithmic axes, together with scaled `O(n^3)` and `O(n^4)` reference curves. The C++ series in this particular plot comes from `src/Python/benchmark_cpp.csv`, because that is the optional C++ file read by the Python plotting script.

**Benchmark data consistency note:** the repository also contains `src/C++/benchmark_cpp.csv`. Its C++ timings differ from those in `src/Python/benchmark_cpp.csv` (for example, the custom C++ result for `n = 512` is about `168 ms` in the former file and about `13.3 ms` in the latter for minimization). These are separate recorded benchmark outputs; the repository does not document the reason for the difference. Therefore, the C++ table in Section 7.2 uses the standalone `src/C++/benchmark_cpp.csv`, while the existing image above is presented as the stored integrated plot rather than as a plot of exactly the same C++ measurements. For a fully consistent final comparison, rerun the C++ benchmark with its output directed to `src/Python/benchmark_cpp.csv`, then rerun the Python benchmark to regenerate the figure.

### 7.4. Memory measurements

Python memory values are measured with `tracemalloc` on the first matrix for each size and mode. The README and benchmark code explicitly warn that native NumPy and SciPy allocations may not be fully included. For example, at `n = 8`, the recorded Python peaks for minimization are 2,203 bytes for SciPy, 5,024 bytes for the custom implementation and 3,144 bytes for the naive implementation. These values are measurements of Python-traced allocations, not total process memory.

The C++ benchmark uses an estimate of auxiliary algorithm storage rather than measuring process memory. It excludes the input matrix and allocator overhead. For the custom implementation, the estimate grows from 155 bytes at `n = 2` to 2,118,185 bytes at `n = 512`, reflecting the `O(n^2)` adjusted-cost table plus linear-size potential and search arrays. The C++ estimates and Python `tracemalloc` figures use different methods and should not be compared directly.

---

## 8. Numerical considerations and limitations

The implementations store costs and potentials as floating-point values (`float` in Python and `double` in C++). Negative finite costs are supported; the randomized benchmark deliberately includes them. The C++ implementation explicitly rejects non-finite costs. The Python implementation converts values to floating point but does not perform the same explicit finite-value validation.

Floating-point arithmetic can introduce small rounding errors when costs are real numbers. The internal algorithm uses direct comparisons to choose the smallest slack, so values that differ by less than floating-point precision may be treated as tied or may be ordered differently after rounding. For ordinary integer costs and moderate magnitudes, this is not an issue; the stored benchmark matrices use integers in `[-1000, 1000]`. When testing decimal-valued matrices, objective values should be compared with a tolerance rather than requiring bit-for-bit equality. The Python benchmark uses `rel_tol=1e-10` and `abs_tol=1e-8` for this reason.

The assignment model requires every worker to receive a job and assumes all matrix entries are allowed assignments. The current interface does not expose a separate forbidden-edge representation. If certain worker-job pairs are impossible, the input model would need to be extended or such pairs represented with a carefully chosen penalty while ensuring that a feasible assignment still exists.

The Python benchmark currently runs sizes `2` through `8`, although its naive cutoff is set to `9`. The C++ benchmark includes `n = 9` and then larger sizes up to `512`. This difference is reflected in the two result tables.

---

## 9. Conclusion

The project implements the potential-based Hungarian algorithm in Python and C++17 for rectangular cost matrices with `n <= m`. It supports both minimization and maximization, returns a one-to-one assignment for all workers, and handles negative finite costs.

The mathematical justification follows from the primal-dual formulation of the assignment problem. Potential updates maintain dual feasibility and create tight edges; augmenting paths increase the matching size by one. At termination, every worker is matched, all selected edges are tight, and unused jobs have zero potential. The primal and dual objective values are therefore equal, which proves optimality.

The implementations have `O(n^2m)` time complexity and `O(nm)` total storage, giving `O(n^3)` time for square matrices. The stored randomized tests show agreement of objective values with SciPy and, on small instances, exhaustive search. The benchmarks also show the expected practical separation between the cubic Hungarian method and factorial exhaustive enumeration. SciPy remains faster than the handwritten Python version on the small Python benchmark sizes, while the C++ measurements show the Hungarian implementation scaling to matrices of size `512 x 512`.

---

## 10. Use of AI

AI assistance was used substantially while preparing this report. It was used to inspect the assignment specification and repository, explain the potential-based Hungarian algorithm and its primal-dual correctness argument, analyze the existing CSV and PNG benchmark artifacts, structure the report, and independently check the three prepared Python examples against SciPy (with an additional brute-force check for the two smaller examples). Extra fixes to the algorithm. Creating C++ code structure(not the code itself)

---

## References

1. Assignment specification: `HomeWork_2_2026__Graphs.pdf`, Variant 3 (Hungarian algorithm for the assignment problem).
2. Project repository: [andrew-antoniuk/Algo_HW2](https://github.com/andrew-antoniuk/Algo_HW2).
3. SciPy API documentation: [`scipy.optimize.linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html). The documentation describes the reference solver's interface and notes that its current implementation is a modified Jonker-Volgenant algorithm.
4. Source files: `src/Python/`, `scr/C++/`
