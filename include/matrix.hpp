#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>

class Matrix{
    private:
        int rows,cols;
        static std::size_t checkedElementCount(int rows,int cols);
        //We choose row-major storage
        std::vector<double> matrixArray;
    public:
        //Constructor
        Matrix(int x,int y);

        //Getters
        int rowsMatrix() const;
        int colsMatrix() const;

        //Overload operator ()
        double operator()(int i,int j) const; 
        double& operator()(int i,int j);

        //Direct access to the row-major data
        double* data() noexcept;
        const double* data() const noexcept;


};

//Methods declaration
inline int Matrix::rowsMatrix() const{
    return rows;
}

inline int Matrix::colsMatrix() const{
    return cols;
}

//Operator overload ()  -  const (read)
inline double Matrix::operator()(int i,int j) const{
    if(i<0 || i>=rows || j<0 || j>=cols)
        throw std::out_of_range("Invalid matrix element");

    return matrixArray[static_cast<std::size_t>(i)*cols+j];
}

//Operator overload ()  -  non-const (write)
inline double& Matrix::operator()(int i,int j){
    if(i<0 || i>=rows || j<0 || j>=cols)
        throw std::out_of_range("Invalid matrix element");
    
    return matrixArray[static_cast<std::size_t>(i)*cols+j];
}

//Direct access to the row-major data
inline double* Matrix::data() noexcept{
    return matrixArray.data();
}

inline const double* Matrix::data() const noexcept{
    return matrixArray.data();
}