#include "../include/matrix.hpp"

#include <stdexcept>
#include <cstdint> //required for the size_max

//Helper method
std::size_t Matrix::checkedElementCount(int rows, int cols){
    return (rows>0 && cols>0 && static_cast<size_t>(rows) <= SIZE_MAX / static_cast<size_t>(cols)) ? (static_cast<size_t>(rows)*cols): throw std::invalid_argument("Invalid matrix dimensions or size overflow");
}

//Constructor declaration
Matrix::Matrix(int x, int y): 
                    //Initialization List
                    rows(x), 
                    cols(y), 
                    matrixArray(checkedElementCount(x,y)){
    //In the initialization list check that the dimensions of 
    // the matrix are valid before we compute the size and the memory
    //allocation. The std::vector constructor requires size_t(64-bit int) 
    //so the static_cast<size_t>(x) converts temporary the x for int(32-bit)
    //to size_t(64-bit) before the multiplication (avoids overflow).
}

