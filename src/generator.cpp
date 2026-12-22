#include "generator.hpp"

#include <random>
#include <algorithm>

Eigen::MatrixXd GenerateMatrixBDD(
    int N, int l, double q, 
    double a, double b, int seed
) {
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(N, N);
    std::mt19937_64 gen(seed);    
    double b_inclusive = 
        std::nextafter(b, std::numeric_limits<double>::infinity());
    std::uniform_real_distribution<double> dist(a, b_inclusive);

    for (int i = 0; i < N; ++i) {
        int j_beg = std::max(0, i - l);
        int j_end = std::min(i + l, N);

        for (int j = j_beg; j < j_end; ++j) {
            if (i != j) {
                A(i, j) = dist(gen);
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        double sum = 0.0;

        for (int j = 0; j < N; ++j) {
            if (i != j) {
                sum += std::abs(A(i, j));
            }
        }

        A(i, i) = q * sum;
    }

    return A;
}

Eigen::VectorXd GenerateVector(
    int N, double a, double b, int seed
) {

    Eigen::VectorXd x = Eigen::VectorXd::Zero(N);
    std::mt19937_64 gen(seed);    
    double b_inclusive = 
        std::nextafter(b, std::numeric_limits<double>::infinity());
    std::uniform_real_distribution<double> dist(a, b_inclusive);

    for (int i = 0; i < N; ++i) {
        x(i) = dist(gen);
    }

    return x;
}





