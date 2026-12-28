#include "../include/multiplication.hpp"
#include <algorithm>
#include <immintrin.h>
#include <stdexcept>
#include <vector>
#include <cstddef>

Matrix multiplication(const Matrix& A, const Matrix& B){
    if(A.colsMatrix() != B.rowsMatrix()) 
        throw std::invalid_argument("Incompatible matrix dimensions");

    Matrix C(A.rowsMatrix(),B.colsMatrix());

    double acc;

    for(int i=0; i< A.rowsMatrix(); i++){
        for(int j=0; j<B.colsMatrix(); j++){
            acc = 0;
            for(int k=0; k<A.colsMatrix(); k++){
                acc += A(i,k) * B(k,j);
            }
            C(i,j) = acc;
        }
    }

    return C;
};

Matrix multiplicationLoopOpt(const Matrix& A, const Matrix& B){
    if(A.colsMatrix() != B.rowsMatrix()) 
        throw std::invalid_argument("Incompatible matrix dimensions");

    Matrix C(A.rowsMatrix(),B.colsMatrix());


    for(int i=0; i< A.rowsMatrix(); i++){
        for(int k=0; k<A.colsMatrix(); k++){
            double a = A(i,k);

            for(int j=0; j<B.colsMatrix(); j++){
                C(i,j) += a * B(k,j);
            }
        }
    }

    return C;
};


Matrix multiplicationBlockedCache(const Matrix& A,const Matrix& B,int blockSize){
    if(A.colsMatrix() != B.rowsMatrix()) 
        throw std::invalid_argument("Incompatible matrix dimensions");

    if(blockSize<=0) 
        throw std::invalid_argument("Block size must be positive\n");


    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M,N);

    for(int ii=0; ii< M; ii+= blockSize){
        for(int kk=0 ; kk< K; kk+=blockSize){
            for(int jj=0; jj< N; jj+=blockSize){
                
                for(int i=ii; i< std::min(ii + blockSize, M); i++){
                    for(int k=kk; k< std::min(kk + blockSize, K); k++){
                        double a = A(i,k);
                        for(int j=jj; j< std::min(jj + blockSize, N); j++){
                            C(i,j)+= a*B(k,j);
                        }
                    }
                }
            }
        }
    }

    return C;
};

Matrix multiplicationBlockedCache2(const Matrix& A,const Matrix& B,int blockSize){
    if(A.colsMatrix() != B.rowsMatrix()) 
        throw std::invalid_argument("Incompatible matrix dimensions");

    if(blockSize<=0) 
        throw std::invalid_argument("Block size must be positive\n");


    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M,N);

    for(int ii=0; ii< M; ii+= blockSize){
        for(int jj=0; jj< N; jj+=blockSize){
            for(int kk=0 ; kk< K; kk+=blockSize){
                
                for (int i = ii; i < std::min(ii + blockSize, M); i++) {
                    for (int j = jj; j < std::min(jj + blockSize, N); j++) {
                        double sum = C(i, j);
                        for (int k = kk; k < std::min(kk + blockSize, K); k++) {
                            sum += A(i, k) * B(k, j);
                        }
                    
                        C(i, j) = sum;
                    }
                }
            }
        }
    }

    return C;
};


Matrix multiplicationDifBlockedCache(const Matrix& A,const Matrix& B,int BM, int BK, int BN){
    
    if(A.colsMatrix() != B.rowsMatrix()) 
        throw std::invalid_argument("Incompatible matrix dimensions");

    if(BM<=0 || BN<=0 || BK<=0) 
        throw std::invalid_argument("Block size must be positive\n");


    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M,N);

    for(int ii=0; ii< M; ii+= BM){
        for(int kk=0; kk< K; kk+= BK){
            for(int jj=0; jj< N; jj+= BN){

                for(int i=ii; i<std::min(ii+BM,M); i++){
                    for(int k=kk; k<std::min(kk+BK,K); k++){
                        double a = A(i,k);
                        for(int j=jj; j<std::min(jj+BN,N); j++){
                            C(i,j)+= a*B(k,j);
                        }
                    }
                }
            }
        }
    }
    
    return C;
};

Matrix multiplicationRegisterBlocked4x8(const Matrix& A, const Matrix& B){
    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    const double* Bdata = B.data();
    double* Cdata = C.data();

    int i = 0;

    //Process 4 rows at a time
    for (; i + 3 < M; i += 4) {

        int j = 0;

        //Process 8 columns at a time
        for (; j + 7 < N; j += 8) {

            //Use 4 vector accumulators for the c matrix
            __m512d c0 = _mm512_setzero_pd();
            __m512d c1 = _mm512_setzero_pd();
            __m512d c2 = _mm512_setzero_pd();
            __m512d c3 = _mm512_setzero_pd();

            for (int k = 0; k < K; k++) {
                //Load 8 continued elements from B
                __m512d b = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j);

                //Broadcast the 4 elements from A
                __m512d a0 = _mm512_set1_pd(A(i, k));
                __m512d a1 = _mm512_set1_pd(A(i + 1, k));
                __m512d a2 = _mm512_set1_pd(A(i + 2, k));
                __m512d a3 = _mm512_set1_pd(A(i + 3, k));

                //Vector FMA
                c0 = _mm512_fmadd_pd(a0, b, c0);
                c1 = _mm512_fmadd_pd(a1, b, c1);
                c2 = _mm512_fmadd_pd(a2, b, c2);
                c3 = _mm512_fmadd_pd(a3, b, c3);
            }

            // Store 4 rows of 8 results
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j, c0);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j, c1);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j, c2);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j, c3);
        }

        //Handle the remaining columns
        for (; j < N; j++) {
            for (int r = 0; r < 4; r++) {

                double sum = 0.0;

                for (int k = 0; k < K; k++) {
                    sum += A(i + r, k) * B(k, j);
                }

                C(i + r, j) = sum;
            }
        }
    }

    //Handle the remaining rows
    for (; i < M; i++) {
        for (int j = 0; j < N; j++) {

            double sum = 0.0;

            for (int k = 0; k < K; k++) {
                sum += A(i, k) * B(k, j);
            }

            C(i, j) = sum;
        }
    }

    return C;
};

Matrix multiplicationRegisterBlocked8x8(const Matrix& A, const Matrix& B){
    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    const double* Bdata = B.data();
    double* Cdata = C.data();

    int i = 0;

    //Process 8 rows at a time
    for (; i + 7 < M; i += 8) {

        int j = 0;

        //Process 8 columns at a time
        for (; j + 7 < N; j += 8) {

            //Use 8 vector accumulators for the c matrix
            __m512d c0 = _mm512_setzero_pd();
            __m512d c1 = _mm512_setzero_pd();
            __m512d c2 = _mm512_setzero_pd();
            __m512d c3 = _mm512_setzero_pd();
            __m512d c4 = _mm512_setzero_pd();
            __m512d c5 = _mm512_setzero_pd();
            __m512d c6 = _mm512_setzero_pd();
            __m512d c7 = _mm512_setzero_pd();

            for (int k = 0; k < K; k++) {
                //Load 8 continued elements from B
                __m512d b = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j);

                //Broadcast the 8 elements from A
                __m512d a0 = _mm512_set1_pd(A(i, k));
                __m512d a1 = _mm512_set1_pd(A(i + 1, k));
                __m512d a2 = _mm512_set1_pd(A(i + 2, k));
                __m512d a3 = _mm512_set1_pd(A(i + 3, k));
                __m512d a4 = _mm512_set1_pd(A(i + 4, k));
                __m512d a5 = _mm512_set1_pd(A(i + 5, k));
                __m512d a6 = _mm512_set1_pd(A(i + 6, k));
                __m512d a7 = _mm512_set1_pd(A(i + 7, k));

                //Vector FMA
                c0 = _mm512_fmadd_pd(a0, b, c0);
                c1 = _mm512_fmadd_pd(a1, b, c1);
                c2 = _mm512_fmadd_pd(a2, b, c2);
                c3 = _mm512_fmadd_pd(a3, b, c3);
                c4 = _mm512_fmadd_pd(a4, b, c4);
                c5 = _mm512_fmadd_pd(a5, b, c5);
                c6 = _mm512_fmadd_pd(a6, b, c6);
                c7 = _mm512_fmadd_pd(a7, b, c7);
            }

            // Store 8 rows of 8 results
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j, c0);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j, c1);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j, c2);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j, c3);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 4) * N + j, c4);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 5) * N + j, c5);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 6) * N + j, c6);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 7) * N + j, c7);
        }

        //Handle the remaining columns
        for (; j < N; j++) {
            for (int r = 0; r < 8; r++) {

                double sum = 0.0;

                for (int k = 0; k < K; k++) {
                    sum += A(i + r, k) * B(k, j);
                }

                C(i + r, j) = sum;
            }
        }
    }

    //Handle the remaining rows
    for (; i < M; i++) {
        for (int j = 0; j < N; j++) {

            double sum = 0.0;

            for (int k = 0; k < K; k++) {
                sum += A(i, k) * B(k, j);
            }

            C(i, j) = sum;
        }
    }

    return C;
};

Matrix multiplicationRegisterBlocked12x8(const Matrix& A, const Matrix& B){
    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    const double* Bdata = B.data();
    double* Cdata = C.data();

    int i = 0;

    //Process 12 rows at a time
    for (; i + 11 < M; i += 12) {

        int j = 0;

        //Process 8 columns at a time
        for (; j + 7 < N; j += 8) {

            //Use 8 vector accumulators for the c matrix
            __m512d c0 = _mm512_setzero_pd();
            __m512d c1 = _mm512_setzero_pd();
            __m512d c2 = _mm512_setzero_pd();
            __m512d c3 = _mm512_setzero_pd();
            __m512d c4 = _mm512_setzero_pd();
            __m512d c5 = _mm512_setzero_pd();
            __m512d c6 = _mm512_setzero_pd();
            __m512d c7 = _mm512_setzero_pd();
            __m512d c8 = _mm512_setzero_pd();
            __m512d c9 = _mm512_setzero_pd();
            __m512d c10 = _mm512_setzero_pd();
            __m512d c11 = _mm512_setzero_pd();

            for (int k = 0; k < K; k++) {
                //Load 8 continued elements from B
                __m512d b = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j);

                //Broadcast the 12 elements from A
                __m512d a0 = _mm512_set1_pd(A(i, k));
                __m512d a1 = _mm512_set1_pd(A(i + 1, k));
                __m512d a2 = _mm512_set1_pd(A(i + 2, k));
                __m512d a3 = _mm512_set1_pd(A(i + 3, k));
                __m512d a4 = _mm512_set1_pd(A(i + 4, k));
                __m512d a5 = _mm512_set1_pd(A(i + 5, k));
                __m512d a6 = _mm512_set1_pd(A(i + 6, k));
                __m512d a7 = _mm512_set1_pd(A(i + 7, k));
                __m512d a8 = _mm512_set1_pd(A(i + 8, k));
                __m512d a9 = _mm512_set1_pd(A(i + 9, k));
                __m512d a10 = _mm512_set1_pd(A(i + 10, k));
                __m512d a11 = _mm512_set1_pd(A(i + 11, k));

                //Vector FMA
                c0 = _mm512_fmadd_pd(a0, b, c0);
                c1 = _mm512_fmadd_pd(a1, b, c1);
                c2 = _mm512_fmadd_pd(a2, b, c2);
                c3 = _mm512_fmadd_pd(a3, b, c3);
                c4 = _mm512_fmadd_pd(a4, b, c4);
                c5 = _mm512_fmadd_pd(a5, b, c5);
                c6 = _mm512_fmadd_pd(a6, b, c6);
                c7 = _mm512_fmadd_pd(a7, b, c7);
                c8 = _mm512_fmadd_pd(a8, b, c8);
                c9 = _mm512_fmadd_pd(a9, b, c9);
                c10 = _mm512_fmadd_pd(a10, b, c10);
                c11 = _mm512_fmadd_pd(a11, b, c11);
            }

            // Store 12 rows of 8 results
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j, c0);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j, c1);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j, c2);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j, c3);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 4) * N + j, c4);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 5) * N + j, c5);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 6) * N + j, c6);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 7) * N + j, c7);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 8) * N + j, c8);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 9) * N + j, c9);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 10) * N + j, c10);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 11) * N + j, c11);
        }

        //Handle the remaining columns
        for (; j < N; j++) {
            for (int r = 0; r < 12; r++) {

                double sum = 0.0;

                for (int k = 0; k < K; k++) {
                    sum += A(i + r, k) * B(k, j);
                }

                C(i + r, j) = sum;
            }
        }
    }

    //Handle the remaining rows
    for (; i < M; i++) {
        for (int j = 0; j < N; j++) {

            double sum = 0.0;

            for (int k = 0; k < K; k++) {
                sum += A(i, k) * B(k, j);
            }

            C(i, j) = sum;
        }
    }

    return C;
};

Matrix multiplicationRegisterBlocked8x16(const Matrix& A, const Matrix& B){
    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    const double* Bdata = B.data();
    double* Cdata = C.data();

    int i = 0;

    //Process 8 rows at a time
    for (; i + 7 < M; i += 8) {

        int j = 0;

        //Process 16 columns at a time
        for (; j + 15 < N; j += 16) {

            //Use 8 vector accumulators for the c matrix
             __m512d c00 = _mm512_setzero_pd();
            __m512d c01 = _mm512_setzero_pd();

            __m512d c10 = _mm512_setzero_pd();
            __m512d c11 = _mm512_setzero_pd();

            __m512d c20 = _mm512_setzero_pd();
            __m512d c21 = _mm512_setzero_pd();

            __m512d c30 = _mm512_setzero_pd();
            __m512d c31 = _mm512_setzero_pd();

            __m512d c40 = _mm512_setzero_pd();
            __m512d c41 = _mm512_setzero_pd();

            __m512d c50 = _mm512_setzero_pd();
            __m512d c51 = _mm512_setzero_pd();

            __m512d c60 = _mm512_setzero_pd();
            __m512d c61 = _mm512_setzero_pd();

            __m512d c70 = _mm512_setzero_pd();
            __m512d c71 = _mm512_setzero_pd();

            for (int k = 0; k < K; k++) {
                //Load 16 continued elements from B
                __m512d b0 = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j);
                __m512d b1 = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j + 8);

                // Row 0
                double a = A(i, k);
                __m512d av = _mm512_set1_pd(a);
                c00 = _mm512_fmadd_pd(av, b0, c00);
                c01 = _mm512_fmadd_pd(av, b1, c01);

                // Row 1
                a = A(i + 1, k);
                av = _mm512_set1_pd(a);
                c10 = _mm512_fmadd_pd(av, b0, c10);
                c11 = _mm512_fmadd_pd(av, b1, c11);

                // Row 2
                a = A(i + 2, k);
                av = _mm512_set1_pd(a);
                c20 = _mm512_fmadd_pd(av, b0, c20);
                c21 = _mm512_fmadd_pd(av, b1, c21);

                // Row 3
                a = A(i + 3, k);
                av = _mm512_set1_pd(a);
                c30 = _mm512_fmadd_pd(av, b0, c30);
                c31 = _mm512_fmadd_pd(av, b1, c31);

                // Row 4
                a = A(i + 4, k);
                av = _mm512_set1_pd(a);
                c40 = _mm512_fmadd_pd(av, b0, c40);
                c41 = _mm512_fmadd_pd(av, b1, c41);

                // Row 5
                a = A(i + 5, k);
                av = _mm512_set1_pd(a);
                c50 = _mm512_fmadd_pd(av, b0, c50);
                c51 = _mm512_fmadd_pd(av, b1, c51);

                // Row 6
                a = A(i + 6, k);
                av = _mm512_set1_pd(a);
                c60 = _mm512_fmadd_pd(av, b0, c60);
                c61 = _mm512_fmadd_pd(av, b1, c61);

                // Row 7
                a = A(i + 7, k);
                av = _mm512_set1_pd(a);
                c70 = _mm512_fmadd_pd(av, b0, c70);
                c71 = _mm512_fmadd_pd(av, b1, c71);
            }

            // Store 8 rows of 16 results
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j, c00);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j + 8, c01);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j, c10);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j + 8, c11);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j, c20);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j + 8, c21);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j, c30);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j + 8, c31);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 4) * N + j, c40);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 4) * N + j + 8, c41);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 5) * N + j, c50);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 5) * N + j + 8, c51);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 6) * N + j, c60);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 6) * N + j + 8, c61);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 7) * N + j, c70);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 7) * N + j + 8, c71);
        }

        //Handle the remaining columns
        for (; j < N; j++) {
            for (int r = 0; r < 8; r++) {

                double sum = 0.0;

                for (int k = 0; k < K; k++) {
                    sum += A(i + r, k) * B(k, j);
                }

                C(i + r, j) = sum;
            }
        }
    }

    //Handle the remaining rows
    for (; i < M; i++) {
        for (int j = 0; j < N; j++) {

            double sum = 0.0;

            for (int k = 0; k < K; k++) {
                sum += A(i, k) * B(k, j);
            }

            C(i, j) = sum;
        }
    }

    return C;
};

Matrix multiplicationRegisterBlocked12x16(const Matrix& A, const Matrix& B){
    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    const double* Bdata = B.data();
    double* Cdata = C.data();

    int i = 0;

    //Process 12 rows at a time
    for (; i + 11 < M; i += 12) {

        int j = 0;

        //Process 16 columns at a time
        for (; j + 15 < N; j += 16) {

            //Use 8 vector accumulators for the c matrix
             __m512d c00 = _mm512_setzero_pd();
            __m512d c01 = _mm512_setzero_pd();

            __m512d c10 = _mm512_setzero_pd();
            __m512d c11 = _mm512_setzero_pd();

            __m512d c20 = _mm512_setzero_pd();
            __m512d c21 = _mm512_setzero_pd();

            __m512d c30 = _mm512_setzero_pd();
            __m512d c31 = _mm512_setzero_pd();

            __m512d c40 = _mm512_setzero_pd();
            __m512d c41 = _mm512_setzero_pd();

            __m512d c50 = _mm512_setzero_pd();
            __m512d c51 = _mm512_setzero_pd();

            __m512d c60 = _mm512_setzero_pd();
            __m512d c61 = _mm512_setzero_pd();

            __m512d c70 = _mm512_setzero_pd();
            __m512d c71 = _mm512_setzero_pd();

            __m512d c80 = _mm512_setzero_pd();
            __m512d c81 = _mm512_setzero_pd();

            __m512d c90 = _mm512_setzero_pd();
            __m512d c91 = _mm512_setzero_pd();

            __m512d c100 = _mm512_setzero_pd();
            __m512d c101 = _mm512_setzero_pd();

            __m512d c110 = _mm512_setzero_pd();
            __m512d c111 = _mm512_setzero_pd();

            for (int k = 0; k < K; k++) {
                //Load 16 continued elements from B
                __m512d b0 = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j);
                __m512d b1 = _mm512_loadu_pd(Bdata + static_cast<std::size_t>(k) * N + j + 8);

                // Row 0
                __m512d av = _mm512_set1_pd(A(i, k));
                c00 = _mm512_fmadd_pd(av, b0, c00);
                c01 = _mm512_fmadd_pd(av, b1, c01);

                // Row 1
                av = _mm512_set1_pd(A(i + 1, k));
                c10 = _mm512_fmadd_pd(av, b0, c10);
                c11 = _mm512_fmadd_pd(av, b1, c11);

                // Row 2
                av = _mm512_set1_pd(A(i + 2, k));
                c20 = _mm512_fmadd_pd(av, b0, c20);
                c21 = _mm512_fmadd_pd(av, b1, c21);

                // Row 3
                av = _mm512_set1_pd(A(i + 3, k));
                c30 = _mm512_fmadd_pd(av, b0, c30);
                c31 = _mm512_fmadd_pd(av, b1, c31);

                // Row 4
                av = _mm512_set1_pd(A(i + 4, k));
                c40 = _mm512_fmadd_pd(av, b0, c40);
                c41 = _mm512_fmadd_pd(av, b1, c41);

                // Row 5
                av = _mm512_set1_pd(A(i + 5, k));
                c50 = _mm512_fmadd_pd(av, b0, c50);
                c51 = _mm512_fmadd_pd(av, b1, c51);

                // Row 6
                av = _mm512_set1_pd(A(i + 6, k));
                c60 = _mm512_fmadd_pd(av, b0, c60);
                c61 = _mm512_fmadd_pd(av, b1, c61);

                // Row 7
                av = _mm512_set1_pd(A(i + 7, k));
                c70 = _mm512_fmadd_pd(av, b0, c70);
                c71 = _mm512_fmadd_pd(av, b1, c71);

                // Row 8
                av = _mm512_set1_pd(A(i + 8, k));
                c80 = _mm512_fmadd_pd(av, b0, c80);
                c81 = _mm512_fmadd_pd(av, b1, c81);

                // Row 9
                av = _mm512_set1_pd(A(i + 9, k));
                c90 = _mm512_fmadd_pd(av, b0, c90);
                c91 = _mm512_fmadd_pd(av, b1, c91);

                // Row 10
                av = _mm512_set1_pd(A(i + 10, k));
                c100 = _mm512_fmadd_pd(av, b0, c100);
                c101 = _mm512_fmadd_pd(av, b1, c101);

                // Row 11
                av = _mm512_set1_pd(A(i + 11, k));
                c110 = _mm512_fmadd_pd(av, b0, c110);
                c111 = _mm512_fmadd_pd(av, b1, c111);
            }

            // Store 12 rows of 16 results
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j, c00);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i) * N + j + 8, c01);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j, c10);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 1) * N + j + 8, c11);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j, c20);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 2) * N + j + 8, c21);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j, c30);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 3) * N + j + 8, c31);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 4) * N + j, c40);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 4) * N + j + 8, c41);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 5) * N + j, c50);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 5) * N + j + 8, c51);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 6) * N + j, c60);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 6) * N + j + 8, c61);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 7) * N + j, c70);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 7) * N + j + 8, c71);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 8) * N + j, c80);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 8) * N + j + 8, c81);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 9) * N + j, c90);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 9) * N + j + 8, c91);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 10) * N + j, c100);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 10) * N + j + 8, c101);

            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 11) * N + j, c110);
            _mm512_storeu_pd(Cdata + static_cast<std::size_t>(i + 11) * N + j + 8, c111);


        }

        //Handle the remaining columns
        for (; j < N; j++) {
            for (int r = 0; r < 12; r++) {

                double sum = 0.0;

                for (int k = 0; k < K; k++) {
                    sum += A(i + r, k) * B(k, j);
                }

                C(i + r, j) = sum;
            }
        }
    }

    //Handle the remaining rows
    for (; i < M; i++) {
        for (int j = 0; j < N; j++) {

            double sum = 0.0;

            for (int k = 0; k < K; k++) {
                sum += A(i, k) * B(k, j);
            }

            C(i, j) = sum;
        }
    }

    return C;
};

Matrix multCacheRegisterBlocked(const Matrix& A,const Matrix& B,int BM,int BK,int BN) {


    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    if (BM <= 0 || BK <= 0 || BN <= 0) {
        throw std::invalid_argument("Block sizes must be positive");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    const double* Adata = A.data();
    const double* Bdata = B.data();
    double* Cdata = C.data();


    for (int ii = 0; ii < M; ii += BM) {

        const int i_end = std::min(ii + BM, M);

        for (int jj = 0; jj < N; jj += BN) {

            const int j_end = std::min(jj + BN, N);

            
            for (int i = ii; i < i_end; i += 8) {

                for (int j = jj; j < j_end; j += 16) {

                    
                    if (i + 8 <= i_end && j + 16 <= j_end) {

                        __m512d c00 = _mm512_setzero_pd();
                        __m512d c01 = _mm512_setzero_pd();

                        __m512d c10 = _mm512_setzero_pd();
                        __m512d c11 = _mm512_setzero_pd();

                        __m512d c20 = _mm512_setzero_pd();
                        __m512d c21 = _mm512_setzero_pd();

                        __m512d c30 = _mm512_setzero_pd();
                        __m512d c31 = _mm512_setzero_pd();

                        __m512d c40 = _mm512_setzero_pd();
                        __m512d c41 = _mm512_setzero_pd();

                        __m512d c50 = _mm512_setzero_pd();
                        __m512d c51 = _mm512_setzero_pd();

                        __m512d c60 = _mm512_setzero_pd();
                        __m512d c61 = _mm512_setzero_pd();

                        __m512d c70 = _mm512_setzero_pd();
                        __m512d c71 = _mm512_setzero_pd();

                        // Cache blocking in K dimension
                        for (int kk = 0; kk < K; kk += BK) {

                            const int k_end = std::min(kk + BK, K);

                            for (int k = kk; k < k_end; ++k) {

                                // Load 16 serial elements from B
                                const __m512d b0 = _mm512_loadu_pd(Bdata + k * N + j);
                                const __m512d b1 = _mm512_loadu_pd(Bdata + k * N + j + 8);

                                // Broadcast the A elements
                                const __m512d a0 = _mm512_set1_pd(Adata[i * K + k]);
                                const __m512d a1 = _mm512_set1_pd(Adata[(i + 1) * K + k]);
                                const __m512d a2 = _mm512_set1_pd(Adata[(i + 2) * K + k]);
                                const __m512d a3 = _mm512_set1_pd(Adata[(i + 3) * K + k]);
                                const __m512d a4 = _mm512_set1_pd(Adata[(i + 4) * K + k]);
                                const __m512d a5 = _mm512_set1_pd(Adata[(i + 5) * K + k]);
                                const __m512d a6 = _mm512_set1_pd(Adata[(i + 6) * K + k]);
                                const __m512d a7 = _mm512_set1_pd(Adata[(i + 7) * K + k]);

                                // FMA operations
                                c00 = _mm512_fmadd_pd(a0, b0, c00);
                                c01 = _mm512_fmadd_pd(a0, b1, c01);

                                c10 = _mm512_fmadd_pd(a1, b0, c10);
                                c11 = _mm512_fmadd_pd(a1, b1, c11);

                                c20 = _mm512_fmadd_pd(a2, b0, c20);
                                c21 = _mm512_fmadd_pd(a2, b1, c21);

                                c30 = _mm512_fmadd_pd(a3, b0, c30);
                                c31 = _mm512_fmadd_pd(a3, b1, c31);

                                c40 = _mm512_fmadd_pd(a4, b0, c40);
                                c41 = _mm512_fmadd_pd(a4, b1, c41);

                                c50 = _mm512_fmadd_pd(a5, b0, c50);
                                c51 = _mm512_fmadd_pd(a5, b1, c51);

                                c60 = _mm512_fmadd_pd(a6, b0, c60);
                                c61 = _mm512_fmadd_pd(a6, b1, c61);

                                c70 = _mm512_fmadd_pd(a7, b0, c70);
                                c71 = _mm512_fmadd_pd(a7, b1, c71);
                            }
                        }

                        // Store the completed 8x16 microtile
                        _mm512_storeu_pd(Cdata + i * N + j,      c00);
                        _mm512_storeu_pd(Cdata + i * N + j + 8,  c01);

                        _mm512_storeu_pd(Cdata + (i + 1) * N + j,     c10);
                        _mm512_storeu_pd(Cdata + (i + 1) * N + j + 8, c11);

                        _mm512_storeu_pd(Cdata + (i + 2) * N + j,     c20);
                        _mm512_storeu_pd(Cdata + (i + 2) * N + j + 8, c21);

                        _mm512_storeu_pd(Cdata + (i + 3) * N + j,     c30);
                        _mm512_storeu_pd(Cdata + (i + 3) * N + j + 8, c31);

                        _mm512_storeu_pd(Cdata + (i + 4) * N + j,     c40);
                        _mm512_storeu_pd(Cdata + (i + 4) * N + j + 8, c41);

                        _mm512_storeu_pd(Cdata + (i + 5) * N + j,     c50);
                        _mm512_storeu_pd(Cdata + (i + 5) * N + j + 8, c51);

                        _mm512_storeu_pd(Cdata + (i + 6) * N + j,     c60);
                        _mm512_storeu_pd(Cdata + (i + 6) * N + j + 8, c61);

                        _mm512_storeu_pd(Cdata + (i + 7) * N + j,     c70);
                        _mm512_storeu_pd(Cdata + (i + 7) * N + j + 8, c71);
                    }

                    else {

                        // For incomplete microtiles
                        const int i_limit = std::min(i + 8, i_end);
                        const int j_limit = std::min(j + 16, j_end);

                        for (int r = i; r < i_limit; ++r) {

                            for (int c = j; c < j_limit; ++c) {

                                double sum = 0.0;

                                for (int k = 0; k < K; ++k) {
                                    sum += Adata[r * K + k] *
                                           Bdata[k * N + c];
                                }

                                Cdata[r * N + c] = sum;
                            }
                        }
                    }
                }
            }
        }
    }

    return C;
}



//Packing functions
void packA(const Matrix& A,double* packedA,int iStart,int kStart,int BM,int BK,int validM,int validK){
    std::fill(packedA, packedA + static_cast<std::size_t>(BM)*BK, 0.0);

    const double* Adata = A.data();
    const int K = A.colsMatrix();

    //Chooses the 8 block pack
    for(int iBlock = 0; iBlock < BM; iBlock += 8){
        //Chooses the col of A that matches the chosen dimension 
        for(int k = 0; k<validK; k++){
            //Takes the 8 elements of this column
            for(int i = 0; i<8; i++){
                const int globalRow = iStart + iBlock + i;

                if(iBlock + i < validM){
                    const std::size_t src = static_cast<std::size_t>(globalRow) * K + kStart + k;
                    const std::size_t dst = (static_cast<std::size_t>(iBlock/8) * BK + k) * 8 + i;

                    packedA[dst] = Adata[src];
                    
                }
            }
        }
    }
};


void packB(const Matrix& B,double* packedB,int kStart,int jStart,int BK,int BN,int validK,int validN){
    std::fill(packedB, packedB + static_cast<std::size_t>(BK)*BN, 0.0);

    const double* Bdata = B.data();
    const int N = B.colsMatrix();

    //Chooses the 16 block pack
    for(int jBlock = 0; jBlock < BN; jBlock += 16){
        //Chooses the  of B that matches the chosen dimension 
        for(int k = 0; k<validK; k++){
            //Takes the 8 elements of this column
            for(int j = 0; j<16; j++){

                if(jBlock + j < validN){
                    const std::size_t src = static_cast<std::size_t>(kStart + k) * N + jStart + jBlock + j;
                    const std::size_t dst = (static_cast<std::size_t>(jBlock/16) * BK + k) * 16 + j;

                    packedB[dst] = Bdata[src];
                    
                }
            }
        }
    }
};


Matrix multiplicationPacked(const Matrix& A,const Matrix& B,int BM,int BK,int BN){

    if (A.colsMatrix() != B.rowsMatrix()) {
        throw std::invalid_argument("Incompatible matrix dimensions");
    }

    if (BM <= 0 || BK <= 0 || BN <= 0 ||
        BM % 8 != 0 || BN % 16 != 0) {
        throw std::invalid_argument("Invalid block dimensions");
    }

    const int M = A.rowsMatrix();
    const int K = A.colsMatrix();
    const int N = B.colsMatrix();

    Matrix C(M, N);

    // Allocate packed panels.
    std::vector<double> packedA(static_cast<std::size_t>(BM) * BK);
    std::vector<double> packedB(static_cast<std::size_t>(BK) * BN);

    double* Cdata = C.data();

    // Cache blocking: jj -> kk -> ii
    for (int jj = 0; jj < N; jj += BN) {

        const int validN = std::min(BN, N - jj);

        for (int kk = 0; kk < K; kk += BK) {

            const int validK = std::min(BK, K - kk);

            //We pack B once for this (jj, kk)
            packB(B,packedB.data(),kk,jj,BK,BN,validK,validN);

            for (int ii = 0; ii < M; ii += BM) {

                const int validM = std::min(BM, M - ii);

                //We pack A for this (ii, kk)
                packA(A,packedA.data(),ii,kk,BM,BK,validM,validK);

                //Micro panels of A -> 8 rows
                for (int iBlock = 0; iBlock < BM; iBlock += 8) {

                    //Micro panels of B -> 16 columns
                    for (int jBlock = 0; jBlock < BN; jBlock += 16) {

                        const int globalI = ii + iBlock;
                        const int globalJ = jj + jBlock;

                        const int rowsLeft = M - globalI;
                        const int colsLeft = N - globalJ;

                        const double* Ap = packedA.data() + static_cast<std::size_t>(iBlock / 8) * BK * 8;
                        const double* Bp = packedB.data() + static_cast<std::size_t>(jBlock / 16) * BK * 16;

                        //Full 8x16 microtile.
                        if (rowsLeft >= 8 && colsLeft >= 16) {

                            __m512d c00 = _mm512_loadu_pd(Cdata + globalI * N + globalJ);
                            __m512d c01 = _mm512_loadu_pd(Cdata + globalI * N + globalJ + 8);

                            __m512d c10 = _mm512_loadu_pd(Cdata + (globalI + 1) * N + globalJ);
                            __m512d c11 = _mm512_loadu_pd(Cdata + (globalI + 1) * N + globalJ + 8);

                            __m512d c20 = _mm512_loadu_pd(Cdata + (globalI + 2) * N + globalJ);
                            __m512d c21 = _mm512_loadu_pd(Cdata + (globalI + 2) * N + globalJ + 8);

                            __m512d c30 = _mm512_loadu_pd(Cdata + (globalI + 3) * N + globalJ);
                            __m512d c31 = _mm512_loadu_pd(Cdata + (globalI + 3) * N + globalJ + 8);

                            __m512d c40 = _mm512_loadu_pd(Cdata + (globalI + 4) * N + globalJ);
                            __m512d c41 = _mm512_loadu_pd(Cdata + (globalI + 4) * N + globalJ + 8);

                            __m512d c50 = _mm512_loadu_pd(Cdata + (globalI + 5) * N + globalJ);
                            __m512d c51 = _mm512_loadu_pd(Cdata + (globalI + 5) * N + globalJ + 8);

                            __m512d c60 = _mm512_loadu_pd(Cdata + (globalI + 6) * N + globalJ);
                            __m512d c61 = _mm512_loadu_pd(Cdata + (globalI + 6) * N + globalJ + 8);

                            __m512d c70 = _mm512_loadu_pd(Cdata + (globalI + 7) * N + globalJ);
                            __m512d c71 = _mm512_loadu_pd(Cdata + (globalI + 7) * N + globalJ + 8);

                            for (int k = 0; k < BK; ++k) {

                                //Load B vectors
                                const __m512d b0 = _mm512_loadu_pd(Bp + k * 16);
                                const __m512d b1 = _mm512_loadu_pd(Bp + k * 16 + 8);

                                //Broadcast A values and FMA
                                c00 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8]), b0, c00);
                                c01 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8]), b1, c01);

                                c10 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 1]), b0, c10);
                                c11 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 1]), b1, c11);

                                c20 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 2]), b0, c20);
                                c21 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 2]), b1, c21);

                                c30 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 3]), b0, c30);
                                c31 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 3]), b1, c31);

                                c40 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 4]), b0, c40);
                                c41 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 4]), b1, c41);

                                c50 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 5]), b0, c50);
                                c51 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 5]), b1, c51);

                                c60 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 6]), b0, c60);
                                c61 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 6]), b1, c61);

                                c70 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 7]), b0, c70);
                                c71 = _mm512_fmadd_pd(_mm512_set1_pd(Ap[k * 8 + 7]), b1, c71);
                            }

                            //Store the updated C microtile
                            _mm512_storeu_pd(Cdata + globalI * N + globalJ, c00);
                            _mm512_storeu_pd(Cdata + globalI * N + globalJ + 8, c01);

                            _mm512_storeu_pd(Cdata + (globalI + 1) * N + globalJ, c10);
                            _mm512_storeu_pd(Cdata + (globalI + 1) * N + globalJ + 8, c11);

                            _mm512_storeu_pd(Cdata + (globalI + 2) * N + globalJ, c20);
                            _mm512_storeu_pd(Cdata + (globalI + 2) * N + globalJ + 8, c21);

                            _mm512_storeu_pd(Cdata + (globalI + 3) * N + globalJ, c30);
                            _mm512_storeu_pd(Cdata + (globalI + 3) * N + globalJ + 8, c31);

                            _mm512_storeu_pd(Cdata + (globalI + 4) * N + globalJ, c40);
                            _mm512_storeu_pd(Cdata + (globalI + 4) * N + globalJ + 8, c41);

                            _mm512_storeu_pd(Cdata + (globalI + 5) * N + globalJ, c50);
                            _mm512_storeu_pd(Cdata + (globalI + 5) * N + globalJ + 8, c51);

                            _mm512_storeu_pd(Cdata + (globalI + 6) * N + globalJ, c60);
                            _mm512_storeu_pd(Cdata + (globalI + 6) * N + globalJ + 8, c61);

                            _mm512_storeu_pd(Cdata + (globalI + 7) * N + globalJ, c70);
                            _mm512_storeu_pd(Cdata + (globalI + 7) * N + globalJ + 8, c71);
                        }
                        else {
                            //For incomplete edge microtiles
                            for (int i = 0; i < std::min(8, rowsLeft); ++i) {

                                for (int j = 0; j < std::min(16, colsLeft); ++j) {

                                    double sum = Cdata[static_cast<std::size_t>(globalI + i) * N + globalJ + j];

                                    for (int k = 0; k < BK; ++k) {
                                        sum += Ap[k * 8 + i] * Bp[k * 16 + j];
                                    }

                                    Cdata[static_cast<std::size_t>(globalI + i) * N + globalJ + j] = sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return C;
};

void randInitMatrix(Matrix& m,std::mt19937& gen){
    std::uniform_real_distribution<double> dist(-100,100);

    for(int i= 0; i< m.rowsMatrix(); i++){
        for(int j =0; j< m.colsMatrix(); j++){
            m(i,j)= dist(gen);
        }
    }

};