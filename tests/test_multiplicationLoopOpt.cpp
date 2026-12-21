#include "multiplication.hpp"

#include <iostream>
#include <random>
#include <cmath>
#include <stdexcept>
#include <string>

bool compareMultRes(const Matrix& m1,const Matrix& m2){
    if (m1.rowsMatrix() != m2.rowsMatrix() || m1.colsMatrix() != m2.colsMatrix())
        throw std::invalid_argument("Matrices have different dimensions.");

    for(int i=0; i< m1.rowsMatrix(); i++){
        for(int j=0; j< m1.colsMatrix(); j++){
            if (std::abs(m1(i,j) - m2(i,j)) > 1e-9) 
                throw std::runtime_error("Mismatch at element (" + std::to_string(i) + ", " + std::to_string(j) +").");
        }
    }

    return true;
}

int main(){
    Matrix A1(2,2),B1(2,2);
    Matrix A2(4,6),B2(6,5);
    Matrix A3(3,10),B3(10,2);
    Matrix A4(1,5),B4(5,1);
    Matrix A5(10,1),B5(1,10);

    std::mt19937 gen(28);

    randInitMatrix(A1,gen);
    randInitMatrix(B1,gen);

    randInitMatrix(A2,gen);
    randInitMatrix(B2,gen);

    randInitMatrix(A3,gen);
    randInitMatrix(B3,gen);

    randInitMatrix(A4,gen);
    randInitMatrix(B4,gen);

    randInitMatrix(A5,gen);
    randInitMatrix(B5,gen);

    Matrix C11 = multiplication(A1,B1);
    Matrix C12 = multiplicationLoopOpt(A1,B1);

    Matrix C21 = multiplication(A2,B2);
    Matrix C22 = multiplicationLoopOpt(A2,B2);
    
    Matrix C31 = multiplication(A3,B3);
    Matrix C32 = multiplicationLoopOpt(A3,B3);

    Matrix C41 = multiplication(A4,B4);
    Matrix C42 = multiplicationLoopOpt(A4,B4);

    Matrix C51 = multiplication(A5,B5);
    Matrix C52 = multiplicationLoopOpt(A5,B5);

    if(compareMultRes(C11,C12)) std::cout << "PASS: 2x2 * 2x2\n";
    if(compareMultRes(C21,C22)) std::cout << "PASS: 4x6 * 6x5\n";
    if(compareMultRes(C31,C32)) std::cout << "PASS: 3x10 * 10x2\n";
    if(compareMultRes(C41,C42)) std::cout << "PASS: 1x5 * 5x1\n";
    if(compareMultRes(C51,C52)) std::cout << "PASS: 10x1 * 1x10\n";

    return 0;
}