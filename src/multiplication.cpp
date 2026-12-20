#include "../include/multiplication.hpp"
#include <random>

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

void randInitMatrix(Matrix& m,std::mt19937& gen){
    std::uniform_real_distribution<double> dist(-100,100);

    for(int i= 0; i< m.rowsMatrix(); i++){
        for(int j =0; j< m.colsMatrix(); j++){
            m(i,j)= dist(gen);
        }
    }

    return;
};