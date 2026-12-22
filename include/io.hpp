#pragma once

#include "experiments.hpp"

#include <filesystem>

void WriteExperimentResultsToFile(
    const std::filesystem::path& path,
    const experiments::ExperimentResult& results);

void WriteExperimentResultsToFile(
    const std::filesystem::path& path,
    const experiments::ExperimentResultSOR& results);