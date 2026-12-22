#pragma once

#include <Eigen/Dense>

namespace iterative_solver {

enum class Method {
    Jacobi,
    SOR,
    GaussSeidel
};

struct SolverParams {
    double tol = 1e-6;
    int max_iterations = 10000;
    double tau = 1;
};

struct SolverResult {
    Eigen::VectorXd solution;
    int iterations;
    double residual_norm;
    bool converged;
};

SolverResult Solve(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0,
    const Eigen::VectorXd& x_exact,
    Method method,
    const SolverParams& params = {}
);

}

