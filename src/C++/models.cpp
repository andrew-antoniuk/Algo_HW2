#include "models.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string format_value(double value) {
    std::ostringstream stream;
    stream << std::setprecision(std::numeric_limits<double>::digits10 + 1) << value;
    std::string text = stream.str();
    if (!std::isfinite(value)) {
        return text;
    }

    const std::size_t decimal = text.find('.');
    if (decimal != std::string::npos) {
        while (text.size() > decimal + 2 && text.back() == '0') {
            text.pop_back();
        }
        if (text.back() == '.') {
            text.push_back('0');
        }
    } else if (text.find_first_of("eE") == std::string::npos) {
        text += ".0";
    }

    return text;
}

} // namespace

Matrix::Matrix(std::vector<double> values, std::size_t rows, std::size_t columns)
    : rows{rows}, columns{columns}, Vector{std::move(values)} {
    // Check before multiplying so an oversized shape cannot wrap around size_t.
    if (columns != 0 && rows > Vector.max_size() / columns) {
        throw std::length_error("Matrix shape is too large");
    }
    if (rows * columns != Vector.size()) {
        throw std::invalid_argument("The number of values must equal rows * columns");
    }
}

std::pair<std::size_t, std::size_t> Matrix::get_shape() const {
    return {rows, columns};
}

std::vector<double> Matrix::get_row(std::size_t row) const {
    if (row >= rows) {
        throw std::out_of_range("Matrix row is out of range");
    }

    const auto start = Vector.begin() + row * columns;
    return {start, start + columns};
}

std::vector<double> Matrix::get_col(std::size_t column) const {
    if (column >= columns) {
        throw std::out_of_range("Matrix column is out of range");
    }

    std::vector<double> result;
    result.reserve(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        result.push_back(Vector[index(row, column)]);
    }
    return result;
}

double& Matrix::operator()(std::size_t row, std::size_t column) {
    return Vector[index(row, column)];
}

const double& Matrix::operator()(std::size_t row, std::size_t column) const {
    return Vector[index(row, column)];
}

std::size_t Matrix::index(std::size_t row, std::size_t column) const {
    if (row >= rows || column >= columns) {
        throw std::out_of_range("Matrix index is out of range");
    }
    return row * columns + column;
}

void Matrix::fill_to_square(double placeholder) {
    // Avoid allocating a replacement when the matrix is already square,
    // including the empty 0x0 matrix.
    if (rows == columns) {
        return;
    }

    const std::size_t size = std::max(rows, columns);
    // Keep the old contents intact until the replacement buffer is ready.
    if (size > Vector.max_size() / size) {
        throw std::length_error("Square matrix shape is too large");
    }
    std::vector<double> padded(size * size, placeholder);

    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(
            Vector.begin() + row * columns,
            columns,
            padded.begin() + row * size
        );
    }

    Vector = std::move(padded);
    rows = columns = size;
}

void Matrix::rotate() {
    // A separate buffer prevents overwriting values that have not been moved yet.
    std::vector<double> rotated(Vector.size());

    // Match np.rot90: each old column becomes a reversed row (90 degrees counterclockwise).
    // Empty dimensions skip the loops, then only the shape is swapped.
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t new_row = columns - 1 - column;
            const std::size_t new_column = row;
            rotated[new_row * rows + new_column] = Vector[index(row, column)];
        }
    }

    Vector = std::move(rotated);
    std::swap(rows, columns);
}

bool Matrix::is_empty() const {
    return rows == 0 || columns == 0;
}

std::size_t Matrix::length() const {
    return Vector.size();
}

void Matrix::load_vector(const std::vector<double>& values) {
    if (values.size() != length()) {
        throw std::invalid_argument("The number of values must match the matrix shape");
    }
    Vector = values;
}

void Matrix::swap(Matrix& other) noexcept {
    // Swap vector ownership instead of copying or manually freeing element storage.
    using std::swap;
    swap(rows, other.rows);
    swap(columns, other.columns);
    Vector.swap(other.Vector);
}

std::ostream& operator<<(std::ostream& output, const Matrix& matrix) {
    if (matrix.is_empty()) {
        return output << "Matrix is empty";
    }

    std::vector<std::string> formatted;
    formatted.reserve(matrix.length());
    std::vector<std::size_t> widths(matrix.columns, 0);

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t column = 0; column < matrix.columns; ++column) {
            std::string value = format_value(matrix(row, column));
            widths[column] = std::max(widths[column], value.size());
            formatted.push_back(std::move(value));
        }
    }

    const auto print_border = [&]() {
        output << '+';
        for (const std::size_t width : widths) {
            output << std::string(width + 2, '-') << '+';
        }
        output << '\n';
    };

    print_border();
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        output << '|';
        for (std::size_t column = 0; column < matrix.columns; ++column) {
            const std::string& value = formatted[row * matrix.columns + column];
            output << ' ' << std::string(widths[column] - value.size(), ' ')
                   << value << " |";
        }
        output << '\n';
    }
    print_border();
    return output;
}
