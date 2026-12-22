#include "multiplication.hpp"

#include <iostream>
#include <cmath>
#include <stdexcept>
#include <string>
#include <random>

// Test counters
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

// Compares two matrices
bool compareMultRes(const Matrix& m1, const Matrix& m2) {
    if (m1.rowsMatrix() != m2.rowsMatrix() || m1.colsMatrix() != m2.colsMatrix()) {
        throw std::invalid_argument("Matrices have different dimensions.");
    }

    for (int i = 0; i < m1.rowsMatrix(); ++i) {
        for (int j = 0; j < m1.colsMatrix(); ++j) {
            if (std::abs(m1(i, j) - m2(i, j)) > 1e-9) {
                throw std::runtime_error("Mismatch at element (" + std::to_string(i) + ", " + std::to_string(j) + ")." );
            }
        }
    }

    return true;
}

int main() {

    std::mt19937 gen(28);

    // Original multiplication comparisons
    Matrix A1(2, 2), B1(2, 2);
    Matrix A2(4, 6), B2(6, 5);
    Matrix A3(3, 10), B3(10, 2);
    Matrix A4(1, 5), B4(5, 1);
    Matrix A5(10, 1), B5(1, 10);

    randInitMatrix(A1, gen);
    randInitMatrix(B1, gen);

    randInitMatrix(A2, gen);
    randInitMatrix(B2, gen);

    randInitMatrix(A3, gen);
    randInitMatrix(B3, gen);

    randInitMatrix(A4, gen);
    randInitMatrix(B4, gen);

    randInitMatrix(A5, gen);
    randInitMatrix(B5, gen);

    check(compareMultRes(multiplication(A1, B1),multiplicationLoopOpt(A1, B1)),"Loop ordering: 2x2 * 2x2");
    check(compareMultRes(multiplication(A2, B2),multiplicationLoopOpt(A2, B2)),"Loop ordering: 4x6 * 6x5");
    check(compareMultRes(multiplication(A3, B3),multiplicationLoopOpt(A3, B3)),"Loop ordering: 3x10 * 10x2");
    check(compareMultRes(multiplication(A4, B4),multiplicationLoopOpt(A4, B4)),"Loop ordering: 1x5 * 5x1");
    check(compareMultRes(multiplication(A5, B5),multiplicationLoopOpt(A5, B5)),"Loop ordering: 10x1 * 1x10");

    // Blocked multiplication tests
    Matrix A(13, 19);
    Matrix B(19, 7);

    randInitMatrix(A, gen);
    randInitMatrix(B, gen);

    // Reference result
    Matrix reference = multiplication(A, B);

    // Different block sizes
    const int blockSizes[] = {1, 2, 3, 7, 10, 16, 32};

    for (int blockSize : blockSizes) {
        Matrix result = multiplicationBlockedCache(A, B, blockSize);

        check(compareMultRes(reference, result),"Blocked multiplication: blockSize = " + std::to_string(blockSize));
    }

    // Invalid block sizes
    check(throwsInvalidArgument([&] {(void)multiplicationBlockedCache(A, B, 0);}),"Blocked multiplication: blockSize = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationBlockedCache(A, B, -1);}),"Blocked multiplication: blockSize = -1");

    // Summary
    std::cout << "\n===== TEST SUMMARY =====\n";
    std::cout << "Passed: " << passedTests << '\n';
    std::cout << "Failed: " << failedTests << '\n';

    return failedTests == 0 ? 0 : 1;
}