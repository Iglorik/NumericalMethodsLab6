#pragma once

#include "iterative_solver.hpp"

#include <vector>
#include <Eigen/Dense>

namespace experiments {
    
struct StepResult {
    double q = 0.0;
    int iter = 0;
    bool converged = false;
};

struct StepResultSOR{
    double q = 0.0;
    double w = 1;
    int iterations = 0;
    bool converged = false;
};

struct ExperimentResult {
    std::vector<StepResult> q_iters_convergency;
};

struct ExperimentResultSOR {
    std::vector<StepResultSOR> q_w_iters_convergency;
};

ExperimentResult AnalyzeConvergenceJacobi(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params = {}
);

ExperimentResultSOR AnalyzeConvergenceSOR(
    int N, int l, double a, double b,
    const iterative_solver::SolverParams& params = {}
);

ExperimentResult AnalyzeConvergenceGaussSeidel(
    int N, int l, double a, double b,
    const iterative_solver::SolverParams& params = {}
);

ExperimentResult AnalyzeConvergencePCGM(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params = {},
    iterative_solver::Preconditioner preconditioner
        = iterative_solver::Preconditioner::Identity
);

ExperimentResult AnalyzeConvergenceCGM(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params = {}
);

ExperimentResult AnalyzeConvergenceGMRESwithoutSPD(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
);

ExperimentResult AnalyzeConvergencePGMRESwithoutSPD(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params,
    iterative_solver::Preconditioner preconditioner
        = iterative_solver::Preconditioner::Identity
);

ExperimentResult AnalyzeConvergenceGMRESwithSPD(
    int num_equations, int N, int l, double a, double b,
    const iterative_solver::SolverParams& params
);

}
