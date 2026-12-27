#include "multiplication.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <array>

void consumeResult(const Matrix& result){
    double checksum = 0.0;

    for (int i = 0; i < result.rowsMatrix(); i++){
        for (int j = 0; j < result.colsMatrix(); j++){
            checksum += result(i, j);
        }
    }

    volatile double sink = checksum;
    (void)sink;
}


template <typename Func> double measureTime(Func&& func){

    const auto start = std::chrono::steady_clock::now();

    Matrix result = func();

    const auto end = std::chrono::steady_clock::now();

    // Avoid dead code elimination by using a volatile variable
    consumeResult(result);

    const std::chrono::duration<double, std::milli> elapsed = end - start;

    return elapsed.count();
}

// Warm-up
template <typename Func> double benchmark(Func&& func, int warmups = 2, int repetitions = 11){
    // Warm-up executions
    for (int i = 0; i < warmups; i++){
        Matrix result = func();
        consumeResult(result);
    }

    std::vector<double> times;
    times.reserve(repetitions);

    // Timed executions
    for (int i = 0; i < repetitions; i++){
        times.push_back(measureTime(func));
    }

    // Find the median
    std::sort(times.begin(), times.end());

    return times[times.size() / 2];
}

int main(){
    std::mt19937 gen(28);

    const std::vector<int> sizes = {128, 256, 512, 1024};
    const std::vector<int> blockSizes = {16, 24, 32, 48, 64, 96, 128};
    const std::vector<std::array<int, 3>> blockConfigurations = {{16, 32, 32},{16, 64, 32},{32, 32, 16},{32, 16, 32},{16, 32, 64}};

    for (int N : sizes){
        Matrix A(N, N);
        Matrix B(N, N);

        randInitMatrix(A, gen);
        randInitMatrix(B, gen);

        std::cout << "\nMatrix size: " << N << " x " << N << '\n';

        double naiveTime = benchmark([&]() {
            return multiplication(A, B);
        });

        double optimizedTime = benchmark([&]() {
            return multiplicationLoopOpt(A, B);
        });

        std::cout << "Naive i-j-k: " << naiveTime << " ms\n";
        std::cout << "Optimized i-k-j: " << optimizedTime << " ms\n";

        double registerBlocked4x8Time = benchmark([&]() {
            return multiplicationRegisterBlocked4x8(A, B);
        });

        std::cout << "Register blocked 4x8: " << registerBlocked4x8Time << " ms\n";

        double registerBlocked8x8Time = benchmark([&]() {
            return multiplicationRegisterBlocked8x8(A, B);
        });

        std::cout << "Register blocked 8x8: " << registerBlocked8x8Time << " ms\n";

        double registerBlocked12x8Time = benchmark([&]() {
            return multiplicationRegisterBlocked12x8(A, B);
        });

        std::cout << "Register blocked 12x8: " << registerBlocked12x8Time << " ms\n";

        double registerBlocked8x16Time = benchmark([&]() {
            return multiplicationRegisterBlocked8x16(A, B);
        });

        std::cout << "Register blocked 8x16: " << registerBlocked8x16Time << " ms\n";

        double registerBlocked12x16Time = benchmark([&]() {
            return multiplicationRegisterBlocked12x16(A, B);
        });

        std::cout << "Register blocked 12x16: " << registerBlocked12x16Time << " ms\n";

        for (int blockSize : blockSizes){
            double blockedTime = benchmark([&]() {
                return multiplicationBlockedCache(A, B, blockSize);
            });

            std::cout << "Blocked (" << blockSize << "): " << blockedTime << " ms\n";
        }

        for (int blockSize : blockSizes){
            double blockedTime = benchmark([&]() {
                return multiplicationBlockedCache2(A, B, blockSize);
            });

            std::cout << "Blocked V2 (" << blockSize << "): " << blockedTime << " ms\n";
        }


        std::cout << "\nDifferent block dimensions:\n";

        for (const auto& config : blockConfigurations) {
            const int BM = config[0];
            const int BK = config[1];
            const int BN = config[2];

            double blockedTime = benchmark([&]() {
            
                return multiplicationDifBlockedCache(A, B, BM, BK, BN);
        });

        std::cout << "Blocked (" << BM << ", " << BK << ", " << BN  << "): " << blockedTime << " ms\n";}
    }

    return 0;
}