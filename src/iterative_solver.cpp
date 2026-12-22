#include "iterative_solver.hpp"




iterative_solver::SolverResult Jacobi(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0,
    const Eigen::VectorXd& x_exact,
    int max_iterations,
    double tol
) {

    Eigen::VectorXd diag = A.diagonal();
    Eigen::VectorXd inverse_diag = diag.cwiseInverse();

    iterative_solver::SolverResult res{};
    Eigen::VectorXd x_prev = x0;
    res.residual_norm = (x_exact - x0).norm();

    for (int i = 0; i < max_iterations; ++i) {
        Eigen::VectorXd x_cur =
            x_prev + inverse_diag.asDiagonal() * (b - A * x_prev);

        Eigen::VectorXd r = x_exact - x_cur;
        double residual_norm = r.norm();
        res.iterations = i + 1;
        res.residual_norm = residual_norm;

        if (residual_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break; 
        }

        x_prev = x_cur;
    }

    if (!res.converged) {
        res.solution = x_prev;
    }

    return res;
}

iterative_solver::SolverResult SOR(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0, 
    const Eigen::VectorXd& x_exact,
    int max_iterations, 
    double tol, double w
) {

    int N = A.rows();

    iterative_solver::SolverResult res{};
    Eigen::VectorXd x_prev = x0;
    res.residual_norm = (x_exact - x0).norm();

    for (int i = 0; i < max_iterations; ++i) {
        Eigen::VectorXd x_cur(N);

        for (int j = 0; j < A.rows(); ++j) {
            double sum_lower = 0.0;
            double sum_upper = 0.0;

            for (int k = 0; k < j; ++k) {
                sum_lower += A(j, k) * x_cur(k);
            }

            for (int k = j; k < A.cols(); ++k) {
                sum_upper += A(j, k) * x_prev(k);
            }

            x_cur(j) = x_prev(j) + (w / A(j, j)) *
                (b(j) - sum_lower - sum_upper);
        }

        x_prev = x_cur;
        Eigen::VectorXd r = x_exact - x_cur;
        double residual_norm = r.norm();
        res.iterations = i + 1;
        res.residual_norm = residual_norm;

        if (residual_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break; 
        }

        x_prev = x_cur;
    }

    if (!res.converged) {
        res.solution = x_prev;
    }

    return res;
}

iterative_solver::SolverResult iterative_solver::Solve(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0,
    const Eigen::VectorXd& x_exact,
    Method method,
    const SolverParams& params
) {
    SolverResult res{};

    if (method == Method::Jacobi) {
        res = Jacobi(
            A, b, x0, x_exact,
            params.max_iterations,
            params.tol
        );
    } else if (method == Method::SOR) {
        res = SOR(
            A, b, x0, x_exact, 
            params.max_iterations,
            params.tol, params.tau
        );

    } else if (method == Method::GaussSeidel) {
        double w = 1.0;
        res = SOR(
            A, b, x0, x_exact, 
            params.max_iterations,
            params.tol, w
        );
    }

    return res;
}
