#include "multiplication.hpp"

#include <iostream>
#include <cmath>
#include <stdexcept>
#include <string>
#include <random>
#include <array>
#include <vector>
#include <algorithm>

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
    Matrix Arb(67,53), Brb(53,71);
    Matrix A1(2, 2), B1(2, 2);
    Matrix A2(4, 6), B2(6, 5);
    Matrix A3(3, 10), B3(10, 2);
    Matrix A4(1, 5), B4(5, 1);
    Matrix A5(10, 1), B5(1, 10);

    randInitMatrix(Arb, gen);
    randInitMatrix(Brb, gen);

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
    check(compareMultRes(multiplication(Arb, Brb),multiplicationRegisterBlocked4x8(Arb, Brb)),"Register blocking 4x8: 67x53 * 53x71");
    check(compareMultRes(multiplication(Arb, Brb),multiplicationRegisterBlocked8x8(Arb, Brb)),"Register blocking 8x8: 67x53 * 53x71");

    // Blocked multiplication tests
    Matrix A(13, 19);
    Matrix B(19, 7);

    randInitMatrix(A, gen);
    randInitMatrix(B, gen);

    // Reference result
    Matrix reference = multiplication(A, B);

    // Same cache block sizes
    const int blockSizes[] = {1, 2, 3, 7, 10, 16, 32};

    for (int blockSize : blockSizes) {
        Matrix result = multiplicationBlockedCache(A, B, blockSize);

        check(compareMultRes(reference, result),"Blocked multiplication: blockSize = " + std::to_string(blockSize));
    }

    // Invalid block sizes
    check(throwsInvalidArgument([&] {(void)multiplicationBlockedCache(A, B, 0);}),"Blocked multiplication: blockSize = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationBlockedCache(A, B, -1);}),"Blocked multiplication: blockSize = -1");



    //Different cache block sizes
    Matrix A_rect(67, 53);
    Matrix B_rect(53, 71);

    randInitMatrix(A_rect, gen);
    randInitMatrix(B_rect, gen);

    Matrix reference_rect = multiplication(A_rect, B_rect);

    const std::vector<std::array<int, 3>> configurations = {{16, 32, 32},{16, 64, 32},{32, 32, 16},{32, 16, 32},{16, 32, 64}};

    for (const auto& config : configurations) {
        int BM = config[0];
        int BK = config[1];
        int BN = config[2];

        Matrix result = multiplicationDifBlockedCache(A_rect, B_rect, BM, BK, BN);

        check(compareMultRes(reference_rect, result),"Different block dimensions: BM=" + std::to_string(BM) +", BK=" + std::to_string(BK) +", BN=" + std::to_string(BN));
    }

    check(throwsInvalidArgument([&] {(void)multiplicationDifBlockedCache(A_rect, B_rect, 0, 32, 32);}),"Different blocks: BM = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationDifBlockedCache(A_rect, B_rect, 16, 0, 32);}),"Different blocks: BK = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationDifBlockedCache(A_rect, B_rect, 16, 32, 0);}),"Different blocks: BN = 0");


    // Cache blocking & Register blocking 8x16 

    Matrix A_reg(67, 53);
    Matrix B_reg(53, 71);

    randInitMatrix(A_reg, gen);
    randInitMatrix(B_reg, gen);

    Matrix reference_reg = multiplication(A_reg, B_reg);

    //Cache block configurations
    const std::vector<std::array<int, 3>> registerConfigurations = {{64, 32, 64},{32, 32, 32},{16, 16, 32},{16, 32, 16},{7, 10, 10}};

    for (const auto& config : registerConfigurations) {

        int BM = config[0];
        int BK = config[1];
        int BN = config[2];

        Matrix result = multCacheRegisterBlocked(A_reg, B_reg, BM, BK, BN);

        check(compareMultRes(reference_reg, result),"Cache & Register blocking 8x16: BM=" + std::to_string(BM) + ", BK=" + std::to_string(BK) + ", BN=" + std::to_string(BN));
    }

    // Invalid block sizes
    check(throwsInvalidArgument([&] {(void)multCacheRegisterBlocked(A_reg, B_reg, 0, 32, 64);}),"Cache + Register blocking 8x16: BM = 0");
    check(throwsInvalidArgument([&] {(void)multCacheRegisterBlocked(A_reg, B_reg, 64, 0, 64);}),"Cache + Register blocking 8x16: BK = 0");
    check(throwsInvalidArgument([&] {(void)multCacheRegisterBlocked(A_reg, B_reg, 64, 32, 0);}),"Cache + Register blocking 8x16: BN = 0");


    //Packing Tests for packA
    Matrix A_test(8, 4);

    for (int i = 0; i < 8; ++i) {
        for (int k = 0; k < 4; ++k) {
            A_test(i, k) = i * 10 + k;
        }
    }

    int BM = 8;
    int BK = 4;

    std::vector<double> packedA(BM * BK);

    packA(A_test, packedA.data(), 0, 0, BM, BK, 8, 4);

    bool correct = true;

    for (int k = 0; k < BK; ++k) {
        for (int i = 0; i < 8; ++i) {

            const double expected = A_test(i, k);
            const double actual = packedA[k * 8 + i];

            if (actual != expected) {
                correct = false;
            }
        }
    }

    check(correct, "Micro-panel packing A: 8x4");


    //Packing tests for B
    Matrix B_test(4, 16);

    for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 16; ++j) {
            B_test(k, j) = k * 100 + j;
        }
    }

    BK = 4;
    const int  BN = 16;

    std::vector<double> packedB(BK * BN);

    packB(B_test, packedB.data(), 0, 0, BK, BN, 4, 16);

    correct = true;

    for (int k = 0; k < BK; ++k) {
        for (int j = 0; j < 16; ++j) {

            const double expected = B_test(k, j);
            const double actual = packedB[k * 16 + j];

            if (actual != expected) {
                correct = false;
            }
        }
    }

    check(correct, "Micro-panel packing B: 4x16");

    //Tests for multipplicaiton packed
    Matrix A_packed(67, 53);
    Matrix B_packed(53, 71);

    randInitMatrix(A_packed, gen);
    randInitMatrix(B_packed, gen);

    Matrix reference_packed = multiplication(A_packed, B_packed);

    const std::vector<std::array<int, 3>> packedConfigurations = {{64, 32, 64},{64, 64, 64},{32, 32, 32},{16, 16, 16},{128, 64, 128}};

    for (const auto& config : packedConfigurations) {
        int BM = config[0];
        int BK = config[1];
        int BN = config[2];

        Matrix result = multiplicationPacked(A_packed,B_packed,BM,BK,BN);

        check(compareMultRes(reference_packed, result),"Packed multiplication: BM=" + std::to_string(BM) + ", BK=" + std::to_string(BK) + ", BN=" + std::to_string(BN));
    }

    //Small edge dimension to check that the scalar fallback works
    Matrix A_small(1, 5);
    Matrix B_small(5, 1);

    randInitMatrix(A_small, gen);
    randInitMatrix(B_small, gen);

    Matrix reference_small = multiplication(A_small, B_small);

    Matrix result_small = multiplicationPacked(A_small,B_small,8,4,16);

    check(compareMultRes(reference_small, result_small),"Packed multiplication: 1x5 * 5x1");


    //Test for invalid block dimensions
    check(throwsInvalidArgument([&] {(void)multiplicationPacked(A_packed, B_packed, 0, 32, 64);}),"Packed multiplication: BM = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationPacked(A_packed, B_packed, 64, 0, 64);}),"Packed multiplication: BK = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationPacked(A_packed, B_packed, 64, 32, 0);}),"Packed multiplication: BN = 0");
    check(throwsInvalidArgument([&] {(void)multiplicationPacked(A_packed, B_packed, 10, 32, 64);}),"Packed multiplication: BM not multiple of 8");
    check(throwsInvalidArgument([&] {(void)multiplicationPacked(A_packed, B_packed, 64, 32, 20);}),"Packed multiplication: BN not multiple of 16");

    // Summary
    std::cout << "\n===== TEST SUMMARY =====\n";
    std::cout << "Passed: " << passedTests << '\n';
    std::cout << "Failed: " << failedTests << '\n';

    return failedTests == 0 ? 0 : failedTests;
}