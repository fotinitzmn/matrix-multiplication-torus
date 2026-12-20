#include "multiplication.hpp"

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

// Multiplication 2x2
void testMultiplication2x2() {

    Matrix A(2, 2);
    Matrix B(2, 2);

    A(0, 0) = 1;
    A(0, 1) = 2;
    A(1, 0) = 3;
    A(1, 1) = 4;

    B(0, 0) = 5;
    B(0, 1) = 6;
    B(1, 0) = 7;
    B(1, 1) = 8;

    Matrix C = multiplication(A, B);

    bool correct =
        C.rowsMatrix() == 2 &&
        C.colsMatrix() == 2 &&
        C(0, 0) == 19 &&
        C(0, 1) == 22 &&
        C(1, 0) == 43 &&
        C(1, 1) == 50;

    check(correct, "Multiplication 2x2");
}

// Multiplication 3x2 * 2x4
void testRectangularMultiplication() {

    Matrix A(3, 2);
    Matrix B(2, 4);

    A(0, 0) = 1;
    A(0, 1) = 2;
    A(1, 0) = 3;
    A(1, 1) = 4;
    A(2, 0) = 5;
    A(2, 1) = 6;

    B(0, 0) = 1;
    B(0, 1) = 2;
    B(0, 2) = 3;
    B(0, 3) = 4;

    B(1, 0) = 5;
    B(1, 1) = 6;
    B(1, 2) = 7;
    B(1, 3) = 8;

    Matrix C = multiplication(A, B);

    bool correct =
        C.rowsMatrix() == 3 &&
        C.colsMatrix() == 4 &&

        C(0, 0) == 11 &&
        C(0, 1) == 14 &&
        C(0, 2) == 17 &&
        C(0, 3) == 20 &&

        C(1, 0) == 23 &&
        C(1, 1) == 30 &&
        C(1, 2) == 37 &&
        C(1, 3) == 44 &&

        C(2, 0) == 35 &&
        C(2, 1) == 46 &&
        C(2, 2) == 57 &&
        C(2, 3) == 68;

    check(correct, "Rectangular Multiplication 3x2 * 2x4");
}

// Multiplication with zero matrix
void testZeroMatrix() {

    Matrix A(3, 2);
    Matrix B(2, 4);

    A(0, 0) = 1;
    A(0, 1) = 2;
    A(1, 0) = 3;
    A(1, 1) = 4;
    A(2, 0) = 5;
    A(2, 1) = 6;

    Matrix C = multiplication(A, B);

    bool allZero = true;

    for (int i = 0; i < C.rowsMatrix(); i++) {
        for (int j = 0; j < C.colsMatrix(); j++) {
            if (C(i, j) != 0.0) {
                allZero = false;
                break;
            }
        }

        if (!allZero) {
            break;
        }
    }

    check(allZero, "Multiplication with Zero Matrix");
}

// Invalid dimensions
void testInvalidDimensions() {

    Matrix A(2, 4);
    Matrix B(3, 2);

    check(
        throwsInvalidArgument([&] { multiplication(A, B); }),
        "Multiplication with Invalid Dimensions"
    );
}

// Multiplication with identity matrix
void testIdentityMatrix() {

    Matrix A(2, 2);
    Matrix I(2, 2);

    A(0, 0) = 3;
    A(0, 1) = 7;
    A(1, 0) = 2;
    A(1, 1) = 5;

    I(0, 0) = 1;
    I(0, 1) = 0;
    I(1, 0) = 0;
    I(1, 1) = 1;

    Matrix C = multiplication(A, I);

    bool correct =
        C(0, 0) == A(0, 0) &&
        C(0, 1) == A(0, 1) &&
        C(1, 0) == A(1, 0) &&
        C(1, 1) == A(1, 1);

    check(correct, "Multiplication with Identity Matrix");
}

// Test 6: Input matrices remain unchanged
void testInputMatricesUnchanged() {

    Matrix A(2, 2);
    Matrix B(2, 2);

    A(0, 0) = 1;
    A(0, 1) = 2;
    A(1, 0) = 3;
    A(1, 1) = 4;

    B(0, 0) = 5;
    B(0, 1) = 6;
    B(1, 0) = 7;
    B(1, 1) = 8;

    multiplication(A, B);

    bool unchanged =
        A(0, 0) == 1 &&
        A(0, 1) == 2 &&
        A(1, 0) == 3 &&
        A(1, 1) == 4 &&

        B(0, 0) == 5 &&
        B(0, 1) == 6 &&
        B(1, 0) == 7 &&
        B(1, 1) == 8;

    check(unchanged, "Input Matrices Remain Unchanged");
}

int main() {

    testMultiplication2x2();
    testRectangularMultiplication();
    testZeroMatrix();
    testInvalidDimensions();
    testIdentityMatrix();
    testInputMatricesUnchanged();

    std::cout << "\n===== TEST SUMMARY =====\n";
    std::cout << "Passed: " << passedTests << '\n';
    std::cout << "Failed: " << failedTests << '\n';

    return failedTests == 0 ? 0 : 1;
}