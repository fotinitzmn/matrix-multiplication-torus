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

double calculateGFLOPS(int N, double timeMs) {
    const double operations = 2.0 * N * N * N;

    return operations / (timeMs * 1e6);
}

int main(){
    std::mt19937 gen(28);

    const std::vector<int> sizes = {128, 256, 512, 1024, 2000, 2048, 2050, 3000, 4096};
    const std::vector<std::array<int, 3>> blockConfigurations = {{32, 32, 32},{64, 32, 64},{64, 64, 64},{128, 64, 128},{256, 128, 128},{256, 256, 128},{512, 128, 64}};

    std::cout << " CACHE & REGISTER BLOCKING 8x16 \n";

    for (int N : sizes){
        Matrix A(N, N);
        Matrix B(N, N);

        randInitMatrix(A, gen);
        randInitMatrix(B, gen);

        std::cout << "\nMatrix size: " << N << " x " << N << '\n';

        // Register blocking baseline
        double registerTime = benchmark([&]() {
            return multiplicationRegisterBlocked8x16(A, B);
        });

        std::cout << "Register blocked 8x16: " << registerTime << " ms\n";

        // Cache & Register blocking
        for (const auto& config : blockConfigurations) {

            const int BM = config[0];
            const int BK = config[1];
            const int BN = config[2];

            double combinedTime = benchmark([&]() {
                return multCacheRegisterBlocked(A, B, BM, BK, BN);
            });

            const double speedup = registerTime / combinedTime;

            std::cout << "Cache + Register (" << BM << ", " << BK << ", " << BN << "): " << combinedTime << " ms" << " | Speedup: " << speedup << "x\n";

            // Packed + Cache + Register
            double packedTime = benchmark([&]() {
                return multiplicationPacked(A, B, BM, BK, BN);
            });

            const double packedSpeedup = registerTime / packedTime;
            const double packingSpeedup = combinedTime / packedTime;

            const double packedGFLOPS = calculateGFLOPS(N, packedTime);

            std::cout << "Packed + Cache + Register (" << BM << ", " << BK << ", " << BN << "): " << packedTime << " ms"  << " | GFLOP/s: " << packedGFLOPS << " | vs Register: " << packedSpeedup << "x" << " | vs Cache + Register: " << packingSpeedup << "x\n";
        }

    }

    return 0;
}