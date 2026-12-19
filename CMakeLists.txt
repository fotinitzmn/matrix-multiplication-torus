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
add_library(matrix src/matrix.cpp)

target_include_directories(matrix PUBLIC ${PROJECT_SOURCE_DIR}/include)



# Matrix tests
# Makes an excecutable named matrix_tests from the tests/test_matrix.cpp file
add_executable(matrix_tests tests/test_matrix.cpp)

target_link_libraries(matrix_tests PRIVATE matrix)



# Enables the test system of CMake(CTest)
# Files the executable matrix_tests as official test named MatrixTest
enable_testing()

add_test(NAME MatrixTests COMMAND matrix_tests)