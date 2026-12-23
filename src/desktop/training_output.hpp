#pragma once

#include <filesystem>
#include <string>

namespace blitz::desktop {
// Reserves a unique temporary pathname; the trainer creates the directory itself.
bool reserve_training_output(std::filesystem::path& path, std::string& error);
bool publish_training_output(const std::filesystem::path& staging,
                             const std::filesystem::path& destination, std::string& error);
// Removes only files created by the trainer, and only empty directories.
void clean_training_output(const std::filesystem::path& staging);
}
