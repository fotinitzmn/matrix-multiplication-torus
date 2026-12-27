cmake_minimum_required(VERSION 3.16)

project(MatrixMultiplicationTorus
    VERSION 1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)



# Matrix library
# Compiles the src/matrix.cpp into a libraby named matrix
# Includes the /include to have access to the header files
add_library(matrix 
            src/matrix.cpp
            src/multiplication.cpp)

target_include_directories(matrix PUBLIC ${PROJECT_SOURCE_DIR}/include)



# Τests
# Makes an excecutable named ..._tests from the tests/....cpp file
add_executable(matrix_tests tests/test_matrix.cpp)
add_executable(multiplication_tests tests/test_multiplication.cpp)
add_executable(comparison_tests tests/test_multiplicationLoopOpt.cpp)
add_executable(benchmark_multiplication benchmarks/benchmark_multiplication.cpp)
add_executable(benchmark_blocked_cacheRegister benchmarks/benchmarkCacheRegBlocked.cpp)

target_link_libraries(matrix_tests PRIVATE matrix)
target_link_libraries(multiplication_tests PRIVATE matrix)
target_link_libraries(comparison_tests PRIVATE matrix)
target_link_libraries(benchmark_multiplication PRIVATE matrix)
target_link_libraries(benchmark_blocked_cacheRegister PRIVATE matrix)



# Enables the test system of CMake(CTest)
# Files the executable matrix_tests as official test named MatrixTest
enable_testing()

add_test(NAME MatrixTests COMMAND matrix_tests)
add_test(NAME MultiplicationTests COMMAND multiplication_tests)
add_test(NAME MultiplicationComparisonTests COMMAND comparison_tests)