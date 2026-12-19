#include "matrix.hpp"

#include <iostream>
#include <string>
#include <stdexcept>

int passedTests = 0;
int failedTests = 0;

// Helper function
void check(bool condition, const std::string& test) {
    if (condition) {
        std::cout << "[PASSED] " << test << '\n';
        passedTests++;
    }
    else {
        std::cout << "[FAILED] " << test << '\n';
        failedTests++;
    }
}

// Checks whether a function throws invalid_argument

// Return true only if the exception invalid_argument occurs
template <typename Function>
bool throwsInvalidArgument(Function function) {
    try {
        function();
    }
    catch (const std::invalid_argument&) {
        return true;
    }
    catch (...) {
        return false;
    }

    return false;
}

// Checks whether a function throws out_of_range
// Return true only if the exception out_of_range occurs
template <typename Function>
bool throwsOutOfRange(Function function) {
    try {
        function();
    }
    catch (const std::out_of_range&) {
        return true;
    }
    catch (...) {
        return false;
    }

    return false;
}

void testMatrixCreation() {
    Matrix M(4, 5);

    check(
        M.rowsMatrix() == 4 && M.colsMatrix() == 5,
        "Matrix Creation"
    );
}

void testZeroInitialization(const Matrix& m) {
    bool allZero = true;

    for (int i = 0; i < m.rowsMatrix(); i++) {
        for (int j = 0; j < m.colsMatrix(); j++) {
            if (m(i, j) != 0.0) {
                allZero = false;
                break;
            }
        }

        if (!allZero) {
            break;
        }
    }

    check(allZero, "Zero Initialization");
}

void testElementAccess(Matrix& m) {
    m(2, 3) = 5.5;

    check(m(2, 3) == 5.5, "Element Write and Read");
}

void testInvalidDimensions() {
    check(
        throwsInvalidArgument([] { Matrix M(0, 5); }),
        "Zero Rows"
    );

    check(
        throwsInvalidArgument([] { Matrix M(-2, 5); }),
        "Negative Rows"
    );

    check(
        throwsInvalidArgument([] { Matrix M(4, 0); }),
        "Zero Columns"
    );
}

void testOutOfRange() {
    Matrix M(4, 5);

    check(
        throwsOutOfRange([&] { M(4, 0); }),
        "Out of Range Row"
    );

    check(
        throwsOutOfRange([&] { M(0, 5); }),
        "Out of Range Column"
    );

    check(
        throwsOutOfRange([&] { M(-1, 0); }),
        "Negative Row Index"
    );
}

void testConstAccess() {
    const Matrix A(4, 5);

    const double element = A(2, 3);

    check(element == 0.0, "Const Matrix Access");
}

int main() {
    testMatrixCreation();

    Matrix M(4, 5);

    testZeroInitialization(M);
    testElementAccess(M);
    testInvalidDimensions();
    testOutOfRange();
    testConstAccess();

    std::cout << "\n===== TEST SUMMARY =====\n";
    std::cout << "Passed: " << passedTests << '\n';
    std::cout << "Failed: " << failedTests << '\n';

    return failedTests == 0 ? 0 : 1;
}