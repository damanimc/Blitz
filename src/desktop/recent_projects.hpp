#pragma once

#include <filesystem>
#include <vector>

namespace blitz::desktop {
using ProjectHistory = std::vector<std::filesystem::path>;
ProjectHistory load_recent_projects();
void remember_project(ProjectHistory& history, const std::filesystem::path& project);
}
