#include "experiments.hpp"

#include "generator.hpp"

#include <Eigen/Eigenvalues>
#include <iostream>

//cond for matrix
double conditionNumberGram(const Eigen::MatrixXd& A) {
    Eigen::BDCSVD<Eigen::MatrixXd> svd(A);
    const auto& s = svd.singularValues();

    double sigma_min = s(s.size() - 1);
    if (sigma_min == 0.0) {
        return std::numeric_limits<double>::infinity();
    }

    double cond_M = s(0) / sigma_min;
    return cond_M * cond_M; 
}

experiments::ExperimentResult experiments::AnalyzeConvergenceJacobi(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
) {
    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations, {0.0, 0, false});

    for (int i = 0; i < num_equations; ++i) {
        double h = (100 - 1.1) / (num_equations - 1);
        double q = 1.1 + i * h;

        q_iters_convergency[i].q = q;
    }

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q_iters_convergency[i].q, a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        iterative_solver::SolverResult res{};
        res = iterative_solver::Solve(
            A_BSPD, b_new, x0, x_exact,
            iterative_solver::Method::Jacobi, params
        );
        q_iters_convergency[i].iter = res.iterations;
        q_iters_convergency[i].converged = res.converged;
    }
    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}

experiments::ExperimentResultSOR experiments::AnalyzeConvergenceSOR(
    int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
) {

    std::vector<double> q = {1.01, 1.1, 1.2, 1.5, 2, 3, 5, 10};
    std::vector<double> w = {
        0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 1.0,
        1.1, 1.2, 1.3, 1.4, 1.5,
        1.6, 1.7, 1.8, 1.9
    };

    int num_equations = static_cast<int>(q.size());
    int num_w = static_cast<int>(w.size());

    ExperimentResultSOR exp_res;
    std::vector<StepResultSOR> q_w_iters_convergency(
        num_equations * num_w
    );

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q[i], a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        for (int j = 0; j < num_w; ++j) {
            iterative_solver::SolverResult res{};
            iterative_solver::SolverParams sor_params = params;
            sor_params.tau = w[j];

            res = iterative_solver::Solve(
                A_BSPD, b_new, x0, x_exact,
                iterative_solver::Method::SOR, sor_params
            );
            q_w_iters_convergency[i * num_w + j] = {
                q[i], w[j], res.iterations, res.converged
            };
        }
    }
    exp_res.q_w_iters_convergency = std::move(q_w_iters_convergency);
    return exp_res;
}

experiments::ExperimentResult experiments::AnalyzeConvergenceGaussSeidel(
    int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
) {

    std::vector<double> q = {1.01, 1.1, 1.2, 1.5, 2, 3, 5, 10};

    int num_equations = static_cast<int>(q.size());

    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations);

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q[i], a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        iterative_solver::SolverResult res{};

        res = iterative_solver::Solve(
            A_BSPD, b_new, x0, x_exact,
            iterative_solver::Method::SOR,
            params
        );
        q_iters_convergency[i] = {
            q[i], res.iterations, res.converged
        };
    }

    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}

experiments::ExperimentResult experiments::AnalyzeConvergencePCGM(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params,
    iterative_solver::Preconditioner preconditioner
) {
    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations, {0.0, 0, false});

    for (int i = 0; i < num_equations; ++i) {
        double h = (100 - 1.1) / (num_equations - 1);
        double q = 1.1 + i * h;

        q_iters_convergency[i].q = q;
    }

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    std::vector<Eigen::MatrixXd> M;

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q_iters_convergency[i].q, a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        std::cout << "cond preconditioned A_BSPD = "
             << conditionNumberGram(matrices[i].colwise().normalized())
             << " for q = " << q_iters_convergency[i].q << "\n";

        iterative_solver::SolverResult res{};
        res = iterative_solver::Solve(
            A_BSPD, b_new, x0, x_exact,
            iterative_solver::Method::PCGM,
            params,
            preconditioner
        );
        q_iters_convergency[i].iter = res.iterations;
        q_iters_convergency[i].converged = res.converged;
    }
    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}

experiments::ExperimentResult experiments::AnalyzeConvergenceCGM(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
) {
    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations, {0.0, 0, false});

    for (int i = 0; i < num_equations; ++i) {
        double h = (100 - 1.1) / (num_equations - 1);
        double q = 1.1 + i * h;

        q_iters_convergency[i].q = q;
    }

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q_iters_convergency[i].q, a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        std::cout << "cond A_BSPD = "
             << conditionNumberGram(matrices[i])
             << " for q = " << q_iters_convergency[i].q << "\n";

        iterative_solver::SolverResult res{};
        res = iterative_solver::Solve(
            A_BSPD, b_new, x0, x_exact,
            iterative_solver::Method::CGM,
            params
        );

        q_iters_convergency[i].iter = res.iterations;
        q_iters_convergency[i].converged = res.converged;
    }
    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}

experiments::ExperimentResult experiments::AnalyzeConvergenceGMRESwithoutSPD(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
) {
    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations, {0.0, 0, false});

    for (int i = 0; i < num_equations; ++i) {
        double h = (100 - 1.1) / (num_equations - 1);
        double q = 1.1 + i * h;

        q_iters_convergency[i].q = q;
    }

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q_iters_convergency[i].q, a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        //Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        //Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        iterative_solver::SolverResult res{};
        res = iterative_solver::Solve(
            matrices[i], rhs[i], x0, x_exact,
            iterative_solver::Method::GMRES,
            params
        );

        q_iters_convergency[i].iter = res.iterations;
        q_iters_convergency[i].converged = res.converged;
    }
    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}

experiments::ExperimentResult experiments::AnalyzeConvergencePGMRESwithoutSPD(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params,
    iterative_solver::Preconditioner preconditioner
) {
    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations, {0.0, 0, false});

    for (int i = 0; i < num_equations; ++i) {
        double h = (100 - 1.1) / (num_equations - 1);
        double q = 1.1 + i * h;

        q_iters_convergency[i].q = q;
    }

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q_iters_convergency[i].q, a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        //Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        //Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        iterative_solver::SolverResult res{};
        res = iterative_solver::Solve(
            matrices[i], rhs[i], x0, x_exact,
            iterative_solver::Method::PGMRES,
            params,
            preconditioner
        );

        q_iters_convergency[i].iter = res.iterations;
        q_iters_convergency[i].converged = res.converged;
    }
    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}

experiments::ExperimentResult experiments::AnalyzeConvergenceGMRESwithSPD(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
) {
    ExperimentResult exp_res;
    std::vector<StepResult> q_iters_convergency(num_equations, {0.0, 0, false});

    for (int i = 0; i < num_equations; ++i) {
        double h = (100 - 1.1) / (num_equations - 1);
        double q = 1.1 + i * h;

        q_iters_convergency[i].q = q;
    }

    std::vector<Eigen::MatrixXd> matrices(num_equations);
    std::vector<Eigen::VectorXd> exact_solutions(num_equations);
    std::vector<Eigen::VectorXd> rhs(num_equations);

    for (int i = 0; i < num_equations; ++i) {
        matrices[i] = GenerateMatrixBDD(
            N, l, q_iters_convergency[i].q, a, b, 42
        ); // seed = 42
        exact_solutions[i] = GenerateVector(N, a, b, 42);

        rhs[i] = matrices[i] * exact_solutions[i];
    }


    for (int i = 0; i < num_equations; ++i) {
        Eigen::MatrixXd A_BSPD = matrices[i].transpose() * matrices[i];
        Eigen::VectorXd b_new = matrices[i].transpose() * rhs[i];
        Eigen::VectorXd x_exact = exact_solutions[i];
        Eigen::VectorXd x0 = GenerateVector(N, a, b, 15);

        iterative_solver::SolverResult res{};
        res = iterative_solver::Solve(
            A_BSPD, b_new, x0, x_exact,
            iterative_solver::Method::GMRES,
            params
        );

        q_iters_convergency[i].iter = res.iterations;
        q_iters_convergency[i].converged = res.converged;
    }
    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}