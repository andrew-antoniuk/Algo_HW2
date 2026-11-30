# Algo_HW2

## Assignment algorithm benchmarks

Run the Python benchmarks from the repository root with an interpreter that has
NumPy, SciPy, and Matplotlib installed:

```powershell
py -3.13 src\Python\bench.py --samples 5 --repeats 1
```

This creates deterministic square matrices in `src\Python\benchmark_data`
and benchmarks the requested number of independently generated matrices per
size and mode (100 by default). Omit `--samples` to enter the count
interactively. A progress line shows completed matrices and estimated time
remaining. It compares
SciPy, the factorial-time naive solver (up to 9 workers), and the
custom Hungarian implementation, and writes CSV results plus
`src\Python\benchmark_runtime.png`. The plot includes scaled O(n^3) and O(n^4)
reference curves. Python memory figures use `tracemalloc`, so native NumPy and
SciPy allocations may not be included.

The C++ benchmark generates its own deterministic matrices and does not need
Python or the Python text datasets. Build and run it from the repository root:

```powershell
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic src\C++\models.cpp src\C++\bench.cpp -o src\C++\bench.exe
.\src\C++\bench.exe
```

It compares the C++ Hungarian solver with brute force for small inputs and
writes `benchmark_cpp.csv` in the current directory. Its memory figures
estimate auxiliary algorithm storage and exclude the input matrix and
allocator overhead. To place the C++ results where the Python plot can include
them, pass an output path:

```powershell
.\src\C++\bench.exe src\Python\benchmark_cpp.csv
py -3.13 src\Python\bench.py
```