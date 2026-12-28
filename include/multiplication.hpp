#pragma once 

#include "matrix.hpp"
#include <random>


Matrix multiplication(const Matrix& A, const Matrix& B);

//Loop reordering
Matrix multiplicationLoopOpt(const Matrix& A, const Matrix& B);

//Cache Blocking
Matrix multiplicationBlockedCache(const Matrix& A,const Matrix& B,int blockSize);   //ii->kk->jj
Matrix multiplicationBlockedCache2(const Matrix& A,const Matrix& B,int blockSize);  //ii->jj->kk

Matrix multiplicationDifBlockedCache(const Matrix& A,const Matrix& B,int BM, int BK, int BN);

//Register Blocking
Matrix multiplicationRegisterBlocked4x8(const Matrix& A, const Matrix& B);
Matrix multiplicationRegisterBlocked8x8(const Matrix& A, const Matrix& B);
Matrix multiplicationRegisterBlocked12x8(const Matrix& A, const Matrix& B);
Matrix multiplicationRegisterBlocked8x16(const Matrix& A, const Matrix& B);
Matrix multiplicationRegisterBlocked12x16(const Matrix& A, const Matrix& B);

//Cache & Register(8x16) Blocking
Matrix multCacheRegisterBlocked(const Matrix& A,const Matrix& B,int BM,int BK,int BN);

//Packing
void packA(const Matrix& A,double* packedA,int iStart,int kStart,int BM,int BK,int validM,int validK);
void packB(const Matrix& B,double* packedB,int kStart,int jStart,int BK,int BN,int validK,int validN);
Matrix multiplicationPacked(const Matrix& A,const Matrix& B,int BM,int BK,int BN);


void randInitMatrix(Matrix& m, std::mt19937& gen);