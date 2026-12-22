#pragma once 

#include "matrix.hpp"
#include <random>


Matrix multiplication(const Matrix& A, const Matrix& B);

//Loop reordering
Matrix multiplicationLoopOpt(const Matrix& A, const Matrix& B);

//Cache Blocking
Matrix multiplicationBlockedCache(const Matrix& A,const Matrix& B,int blockSize);

void randInitMatrix(Matrix& m, std::mt19937& gen);