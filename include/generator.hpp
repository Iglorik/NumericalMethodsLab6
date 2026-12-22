#pragma once

#include <Eigen/Dense>


Eigen::MatrixXd GenerateMatrixBDD(
    int N, int l, double q, 
    double a, double b, int seed = 42
);

Eigen::VectorXd GenerateVector(
    int N, double a, double b, int seed = 42
);