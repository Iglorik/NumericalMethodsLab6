#include "io.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>

void WriteExperimentResultsToFile(
    const std::filesystem::path& path,
    const experiments::ExperimentResult& results) {

    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Cannot open output file: " + path.string());
    }

    output << "q" << '\t' << "iter" << '\t' << "converged" << '\n';
    for (const auto& [q, iter, converged] : results.q_iters_convergency) {
        output << q << '\t' << iter << '\t' << converged << '\n';
    }

    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write output file: " + path.string());
    }
}

void WriteExperimentResultsToFile(
    const std::filesystem::path& path,
    const experiments::ExperimentResultSOR& results) {

    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("Cannot open output file: " + path.string());
    }

    output << "q" << '\t' << "w" << '\t' << "iter" << '\t' << "converged" << '\n';
    for (const auto& [q, w, iter, converged] : results.q_w_iters_convergency) {
        output << q << '\t' << w << '\t' << iter << '\t' << converged << '\n';
    }

    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write output file: " + path.string());
    }
}