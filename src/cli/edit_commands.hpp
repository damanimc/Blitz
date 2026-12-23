#pragma once

#include <filesystem>
#include <iosfwd>
#include <vector>

namespace blitz::cli {

void print_edit_usage(std::ostream& stream);
bool is_edit_command(const std::filesystem::path& cmd);
int run_edit_command(const std::vector<std::filesystem::path>& args,
                     const std::filesystem::path& binary);

} // namespace blitz::cli
