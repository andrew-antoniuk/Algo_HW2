#pragma once

#include <cstddef>
#include <iosfwd>
#include <map>
#include <utility>
#include <vector>

class Matrix {

private:
    std::size_t rows;
    std::size_t columns;
    // Owns the elements; vector releases its allocation automatically.
    std::vector<double> Vector;

    std::size_t index(std::size_t row, std::size_t column) const;

public:
    Matrix(std::vector<double> values, std::size_t rows, std::size_t columns);

    std::pair<std::size_t, std::size_t> get_shape() const;
    std::vector<double> get_row(std::size_t row) const;
    std::vector<double> get_col(std::size_t column) const;

    double& operator()(std::size_t row, std::size_t column);
    const double& operator()(std::size_t row, std::size_t column) const;

    void fill_to_square(double placeholder = 0.0);
    void rotate();
    bool is_empty() const;

    std::size_t length() const;
    void load_vector(const std::vector<double>& values);
    void swap(Matrix& other) noexcept;

    friend std::ostream& operator<<(std::ostream& output, const Matrix& matrix);
};

std::map<std::size_t, std::size_t> hungarian(
    std::size_t workers,
    std::size_t jobs,
    const Matrix& costs,
    bool maximize = false
);
