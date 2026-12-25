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

    if ((x_exact - x0).norm() <= tol) {
        res.converged = true;
        res.solution = x0;
        return res;
    }

    Eigen::VectorXd x_prev = x0;

    for (int i = 0; i < max_iterations; ++i) {
        Eigen::VectorXd x_cur =
            x_prev + inverse_diag.asDiagonal() * (b - A * x_prev);

        x_prev = x_cur;

        Eigen::VectorXd error = x_exact - x_cur;
        double error_norm = error.norm();
        res.iterations = i + 1;
        res.error_norm = error_norm;

        if (error_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break; 
        }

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

    if ((x_exact - x0).norm() <= tol) {
        res.converged = true;
        res.solution = x0;
        return res;
    }

    Eigen::VectorXd x_prev = x0;
    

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

        Eigen::VectorXd error = x_exact - x_cur;
        double error_norm = error.norm();
        res.iterations = i + 1;
        res.error_norm = error_norm;

        if (error_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break; 
        }
    }

    if (!res.converged) {
        res.solution = x_prev;
    }

    return res;
}


iterative_solver::SolverResult CGM(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0, 
    const Eigen::VectorXd& x_exact,
    int max_iterations, 
    double tol
) {

    int N = A.rows();

    iterative_solver::SolverResult res{};
    
    if ((x_exact - x0).norm() <= tol) {
        res.converged = true;
        res.solution = x0;
        return res;
    }

    Eigen::VectorXd r0 = b - A * x0;
    Eigen::VectorXd p0 = r0;

    Eigen::VectorXd x_prev = x0;
    Eigen::VectorXd r_prev = r0;
    Eigen::VectorXd p_prev = p0;

    for (int i = 0; i < max_iterations; ++i) {
        Eigen::VectorXd x_cur(N);
        Eigen::VectorXd r_cur(N);
        Eigen::VectorXd p_cur(N);
        Eigen::VectorXd Ap_prev(N);
        
        Ap_prev.noalias() = A * p_prev;
        double a_k = r_prev.squaredNorm() / ((Ap_prev).dot(p_prev));

        x_cur = x_prev + a_k * p_prev;
        r_cur = r_prev - a_k * Ap_prev;
        double b_k = r_cur.squaredNorm() / r_prev.squaredNorm();
        p_cur = r_cur + b_k * p_prev;

        x_prev = x_cur;
        r_prev = r_cur;
        p_prev = p_cur;

        Eigen::VectorXd error = x_exact - x_cur;
        double error_norm = error.norm();
        res.iterations = i + 1;
        res.error_norm = error_norm;

        if (error_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break; 
        }
    }

    if (!res.converged) {
        res.solution = x_prev;
    }

    return res;
}

iterative_solver::SolverResult PCGM(
    iterative_solver::Preconditioner preconditioner,
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0, 
    const Eigen::VectorXd& x_exact,
    int max_iterations, 
    double tol
) {

    int N = A.rows();
    Eigen::MatrixXd M;
    switch (preconditioner) {
        case iterative_solver::Preconditioner::Identity:
            M = Eigen::MatrixXd::Identity(N, N);
            break;

        case iterative_solver::Preconditioner::Jacobi:
            M = A.diagonal().asDiagonal();
            break;

        default:
            throw std::invalid_argument("Unknown preconditioner");
    }

    iterative_solver::SolverResult res{};
    
    if ((x_exact - x0).norm() <= tol) {
        res.converged = true;
        res.solution = x0;
        return res;
    }

    Eigen::MatrixXd M_inverse = M.inverse();
    Eigen::VectorXd r0 = b - A * x0;
    Eigen::VectorXd z0 = M_inverse * r0;
    Eigen::VectorXd p0 = z0;

    Eigen::VectorXd x_prev = x0;
    Eigen::VectorXd r_prev = r0;
    Eigen::VectorXd z_prev = z0;
    Eigen::VectorXd p_prev = p0;

    for (int i = 0; i < max_iterations; ++i) {
        Eigen::VectorXd x_cur(N);
        Eigen::VectorXd r_cur(N);
        Eigen::VectorXd z_cur(N);
        Eigen::VectorXd p_cur(N);
        Eigen::VectorXd Ap_prev(N);
        
        Ap_prev.noalias() = A * p_prev;
        double a_k = r_prev.dot(z_prev) / ((Ap_prev).dot(p_prev));

        x_cur = x_prev + a_k * p_prev;
        r_cur = r_prev - a_k * Ap_prev;
        z_cur = M_inverse * r_cur;

        double b_k = r_cur.dot(z_cur) / r_prev.dot(z_prev);
        p_cur = z_cur + b_k * p_prev;

        x_prev = x_cur;
        r_prev = r_cur;
        z_prev = z_cur;
        p_prev = p_cur;

        Eigen::VectorXd error = x_exact - x_cur;
        double error_norm = error.norm();
        res.iterations = i + 1;
        res.error_norm = error_norm;

        if (error_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break; 
        }
    }

    if (!res.converged) {
        res.solution = x_prev;
    }

    return res;
}

iterative_solver::SolverResult GMRES(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0,
    const Eigen::VectorXd& x_exact,
    int max_iterations,
    double tol
) {
    int N = A.rows();

    iterative_solver::SolverResult res{};

    res.solution = x0;
    res.error_norm = (x_exact - x0).norm();

    if (res.error_norm <= tol) {
        res.converged = true;
        return res;
    }

    Eigen::VectorXd r0 = b - A * x0;
    double beta = r0.norm();

    if (beta == 0.0) {
        return res;
    }

    Eigen::MatrixXd V = Eigen::MatrixXd::Zero(N, N + 1);
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(N + 1, N);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(N + 1);

    V.col(0) = r0 / beta;
    g(0) = beta;

    Eigen::VectorXd x_cur = x0;
    Eigen::VectorXd w(N);

    for (int k = 0; k < max_iterations && k < N; ++k) {

        w.noalias() = A * V.col(k);

        double w_norm = w.norm();

        for (int i = 0; i <= k; ++i) {
            H(i, k) = w.dot(V.col(i));
            w -= H(i, k) * V.col(i);
        }

        H(k + 1, k) = w.norm();

        bool breakdown = H(k + 1, k) <=
            std::numeric_limits<double>::epsilon() * w_norm; // H == 0?

        if (!breakdown) {
            V.col(k + 1) = w / H(k + 1, k);
        }


        Eigen::VectorXd y =
            H.topLeftCorner(k + 2, k + 1)
             .colPivHouseholderQr()
             .solve(g.head(k + 2));

        x_cur = x0 + V.leftCols(k + 1) * y;

        Eigen::VectorXd error = x_exact - x_cur;
        double error_norm = error.norm();

        res.iterations = k + 1;
        res.error_norm = error_norm;

        if (error_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break;
        }

        if (breakdown) {
            break;
        }
    }

    if (!res.converged) {
        res.solution = x_cur;
    }

    return res;
}

// iterative_solver::SolverResult PGMRES(
//     iterative_solver::Preconditioner preconditioner,
//     const Eigen::MatrixXd& A,
//     const Eigen::VectorXd& b,
//     const Eigen::VectorXd& x0,
//     const Eigen::VectorXd& x_exact,
//     int max_iterations,
//     double tol
// ) {
//     int N = A.rows();

//     Eigen::MatrixXd M;
//     switch (preconditioner) {
//         case iterative_solver::Preconditioner::Identity:
//             M = Eigen::MatrixXd::Identity(N, N);
//             break;

//         case iterative_solver::Preconditioner::Jacobi:
//             M = A.diagonal().asDiagonal();
//             break;

//         default:
//             throw std::invalid_argument("Unknown preconditioner");
//     }

//     iterative_solver::SolverResult res{};

//     res.solution = x0;
//     res.error_norm = (x_exact - x0).norm();

//     if (res.error_norm <= tol) {
//         res.converged = true;
//         return res;
//     }

//     Eigen::MatrixXd M_inverse = M.inverse();

//     Eigen::VectorXd r0 = b - A * x0;
//     double beta = r0.norm();

//     if (beta == 0.0) {
//         return res;
//     }

//     Eigen::MatrixXd V = Eigen::MatrixXd::Zero(N, N + 1);
//     Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(N, N);
//     Eigen::MatrixXd H = Eigen::MatrixXd::Zero(N + 1, N);
//     Eigen::VectorXd g = Eigen::VectorXd::Zero(N + 1);

//     V.col(0) = r0 / beta;
//     g(0) = beta;

//     Eigen::VectorXd x_cur = x0;
//     Eigen::VectorXd w(N);

//     for (int k = 0; k < max_iterations && k < N; ++k) {

//         Z.col(k).noalias() = M_inverse * V.col(k);

//         w.noalias() = A * Z.col(k);

//         double w_norm = w.norm();

//         for (int i = 0; i <= k; ++i) {
//             H(i, k) = w.dot(V.col(i));
//             w -= H(i, k) * V.col(i);
//         }

//         H(k + 1, k) = w.norm();

//         bool breakdown = H(k + 1, k) <=
//             std::numeric_limits<double>::epsilon() * w_norm;

//         if (!breakdown) {
//             V.col(k + 1) = w / H(k + 1, k);
//         }

//         Eigen::VectorXd y =
//             H.topLeftCorner(k + 2, k + 1)
//              .colPivHouseholderQr()
//              .solve(g.head(k + 2));

//         x_cur = x0 + Z.leftCols(k + 1) * y;

//         Eigen::VectorXd error = x_exact - x_cur;
//         double error_norm = error.norm();

//         res.iterations = k + 1;
//         res.error_norm = error_norm;

//         if (error_norm <= tol) {
//             res.converged = true;
//             res.solution = x_cur;
//             break;
//         }

//         if (breakdown) {
//             break;
//         }
//     }

//     if (!res.converged) {
//         res.solution = x_cur;
//     }

//     return res;
// }

iterative_solver::SolverResult PGMRES(
    iterative_solver::Preconditioner preconditioner,
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0,
    const Eigen::VectorXd& x_exact,
    int max_iterations,
    double tol
) {
    int N = A.rows();

    Eigen::MatrixXd M;
    switch (preconditioner) {
        case iterative_solver::Preconditioner::Identity:
            M = Eigen::MatrixXd::Identity(N, N);
            break;

        case iterative_solver::Preconditioner::Jacobi:
            M = A.diagonal().asDiagonal();
            break;

        case iterative_solver::Preconditioner::GaussSeidel:
            M = A.triangularView<Eigen::Lower>();
            break;
        default:
            throw std::invalid_argument("Unknown preconditioner");
    }

    iterative_solver::SolverResult res{};

    res.solution = x0;
    res.error_norm = (x_exact - x0).norm();

    if (res.error_norm <= tol) {
        res.converged = true;
        return res;
    }

    if ((M.diagonal().array() == 0.0).any()) {
        throw std::runtime_error("Singular preconditioner");
    }

    Eigen::MatrixXd M_inverse = M.inverse();

    Eigen::VectorXd r0 = M_inverse * (b - A * x0);
    double beta = r0.norm();

    if (beta == 0.0) {
        return res;
    }

    Eigen::MatrixXd V = Eigen::MatrixXd::Zero(N, N + 1);
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(N + 1, N);
    Eigen::VectorXd g = Eigen::VectorXd::Zero(N + 1);

    V.col(0) = r0 / beta;
    g(0) = beta;

    Eigen::VectorXd x_cur = x0;
    Eigen::VectorXd w(N);

    for (int k = 0; k < max_iterations && k < N; ++k) {

        w.noalias() = M_inverse * (A * V.col(k));

        double w_norm = w.norm();

        for (int i = 0; i <= k; ++i) {
            H(i, k) = w.dot(V.col(i));
            w -= H(i, k) * V.col(i);
        }

        H(k + 1, k) = w.norm();

        bool breakdown = H(k + 1, k) <=
            std::numeric_limits<double>::epsilon() * w_norm;

        if (!breakdown) {
            V.col(k + 1) = w / H(k + 1, k);
        }

        Eigen::VectorXd y =
            H.topLeftCorner(k + 2, k + 1)
             .colPivHouseholderQr()
             .solve(g.head(k + 2));

        x_cur = x0 + V.leftCols(k + 1) * y;

        Eigen::VectorXd error = x_exact - x_cur;
        double error_norm = error.norm();

        res.iterations = k + 1;
        res.error_norm = error_norm;

        if (error_norm <= tol) {
            res.converged = true;
            res.solution = x_cur;
            break;
        }

        if (breakdown) {
            break;
        }
    }

    if (!res.converged) {
        res.solution = x_cur;
    }

    return res;
}


iterative_solver::SolverResult iterative_solver::Solve(
    const Eigen::MatrixXd& A,
    const Eigen::VectorXd& b,
    const Eigen::VectorXd& x0,
    const Eigen::VectorXd& x_exact,
    Method method,
    const SolverParams& params,
    Preconditioner preconditioner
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
    } else if (method == Method::CGM) {
        res = CGM(
            A, b, x0, x_exact,
            params.max_iterations,
            params.tol
        );
    } else if (method == Method::PCGM) {
        res = PCGM(
            preconditioner,
            A, b, x0, x_exact,
            params.max_iterations,
            params.tol
        );
    } else if (method == Method::GMRES) {
        res = GMRES(
            A, b, x0, x_exact,
            params.max_iterations,
            params.tol
        );      
    } else if (method == Method::PGMRES) {
        res = PGMRES(
            preconditioner,
            A, b, x0, x_exact,
            params.max_iterations,
            params.tol
        );   
    }
    return res;
}
