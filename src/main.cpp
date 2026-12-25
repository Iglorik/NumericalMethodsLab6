#include "generator.hpp"
#include "iterative_solver.hpp"
#include "experiments.hpp"
#include "io.hpp"

#include <vector>
#include <iostream>
#include <filesystem>


int main() {
    int N = 850;
    int l = 12;
    double tol = 1e-6;
    iterative_solver::SolverParams params;
    params.tol = tol;

    const std::filesystem::path data_dir = LAB6_DATA_DIR;

    std::vector<double> q{1.1, 2, 10};

    Eigen::MatrixXd A1 = GenerateMatrixBDD(N, l, q[0], -1, 1, 42);
    Eigen::VectorXd x1 = GenerateVector(N, -1, 1, 42);
    Eigen::VectorXd b1 = A1 * x1;

    Eigen::MatrixXd A1_BSPD = A1.transpose() * A1;
    Eigen::VectorXd b1_new = A1.transpose() * b1;

    Eigen::MatrixXd A2 = GenerateMatrixBDD(N, l, q[1], -1, 1, 42);
    Eigen::VectorXd x2 = GenerateVector(N, -1, 1, 42);
    Eigen::VectorXd b2 = A2 * x2;

    Eigen::MatrixXd A2_BSPD = A2.transpose() * A2;
    Eigen::VectorXd b2_new = A2.transpose() * b2;

    Eigen::MatrixXd A3 = GenerateMatrixBDD(N, l, q[2], -1, 1, 42);
    Eigen::VectorXd x3 = GenerateVector(N, -1, 1, 42);
    Eigen::VectorXd b3 = A3 * x3;

    Eigen::MatrixXd A3_BSPD = A3.transpose() * A3;
    Eigen::VectorXd b3_new = A3.transpose() * b3;
//Jacobi
    Eigen::VectorXd x0 = GenerateVector(N, -1, 1, 15);

    iterative_solver::SolverResult res1 = iterative_solver::Solve(
        A1_BSPD, b1_new, x0, x1, iterative_solver::Method::Jacobi
    );

    iterative_solver::SolverResult res2 = iterative_solver::Solve(
        A2_BSPD, b2_new, x0, x2, iterative_solver::Method::Jacobi
    );

    iterative_solver::SolverResult res3 = iterative_solver::Solve(
        A3_BSPD, b3_new, x0, x3, iterative_solver::Method::Jacobi
    );

    std::vector<std::pair<double, double>> convergence_jacobi{
        {q[0], res1.iterations}, {q[1], res2.iterations}, {q[2], res3.iterations}, 
    };

    std::cout << "For A1 method Jacobi converged: " << bool(res1.converged) << "\n";
    std::cout << "For q = " << q[0] << ", count of iterations = " << res1.iterations << "\n";

    std::cout << "For A2 method Jacobi converged: " << bool(res2.converged) << "\n";
    std::cout << "For q = " << q[1] << ", count of iterations = " << res2.iterations << "\n";

    std::cout << "For A3 method Jacobi converged: " << bool(res3.converged) << "\n";
    std::cout << "For q = " << q[2] << ", count of iterations = " << res3.iterations << "\n";

//Analyze convergency Jacobi

    experiments::ExperimentResult exp_res_jacobi = experiments::AnalyzeConvergenceJacobi(
        100, N, l, -1, 1, params
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "jacobi.txt", exp_res_jacobi);

//Analyze convergency SOR

    experiments::ExperimentResultSOR exp_res_sor = experiments::AnalyzeConvergenceSOR(
        N, l, -1, 1, params
    );
    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "sor.txt", exp_res_sor);

//Analyze convergency GaussSeidel

    experiments::ExperimentResult exp_res_gauss_seidel = experiments::AnalyzeConvergenceGaussSeidel(
        N, l, -1, 1, params
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "gauss_seidel.txt", exp_res_gauss_seidel);

//Analyze convergency CGM

    experiments::ExperimentResult exp_res_cgm = experiments::AnalyzeConvergenceCGM(
        100, N, l, -1, 1, params
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "cgm.txt", exp_res_cgm);

//Analyze convergency PCGM

    experiments::ExperimentResult exp_res_pcgm = experiments::AnalyzeConvergencePCGM(
        100, N, l, -1, 1, params, iterative_solver::Preconditioner::Jacobi
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "pcgm.txt", exp_res_pcgm);

//Analyze convergency GMRES without SPD

    experiments::ExperimentResult exp_res_gmres_without_spd = experiments::AnalyzeConvergenceGMRESwithoutSPD(
        100, N, l, -1, 1, params
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "gmres_without_spd.txt", exp_res_gmres_without_spd);

//Analyze convergency PGMRES with left Jacobi without SPD

    experiments::ExperimentResult exp_res_pgmres_without_spd = experiments::AnalyzeConvergencePGMRESwithoutSPD(
        100, N, l, -1, 1, params, iterative_solver::Preconditioner::Jacobi
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "pgmres_left_precond_without_spd.txt", exp_res_pgmres_without_spd);

//Analyze convergency PGMRES with Gauss-Seidel preconditioner without SPD

    experiments::ExperimentResult exp_res_pgmres_gauss_seidel_without_spd =
        experiments::AnalyzeConvergencePGMRESwithoutSPD(
            100, N, l, -1, 1, params, iterative_solver::Preconditioner::GaussSeidel
        );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(
        data_dir / "pgmres_gauss_seidel_without_spd.txt", exp_res_pgmres_gauss_seidel_without_spd
    );


//Analyze convergency GMRES with SPD

    experiments::ExperimentResult exp_res_gmres_with_spd = experiments::AnalyzeConvergenceGMRESwithSPD(
        100, N, l, -1, 1, params
    );

    std::filesystem::create_directories(data_dir);
    WriteExperimentResultsToFile(data_dir / "gmres_with_spd.txt", exp_res_gmres_with_spd);


    return 0;
}
