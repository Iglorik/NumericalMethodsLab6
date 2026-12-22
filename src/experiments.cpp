#include "experiments.hpp"


#include "generator.hpp"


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
            iterative_solver::Method::SOR
        );
        q_iters_convergency[i] = {
            q[i], res.iterations, res.converged
        };
    }

    exp_res.q_iters_convergency = std::move(q_iters_convergency);
    return exp_res;
}