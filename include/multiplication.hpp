#pragma once 

#include "matrix.hpp"
#include <random>


Matrix multiplication(const Matrix& A, const Matrix& B);
Matrix multiplicationLoopOpt(const Matrix& A, const Matrix& B);

void randInitMatrix(Matrix& m, std::mt19937& gen);