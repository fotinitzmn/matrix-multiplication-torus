#include "../include/multiplication.hpp"
#include <algorithm>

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
                        for(int j=jj; j<	std::min(jj + blockSize, N); j++){
                            C(i,j)+= a*B(k,j);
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