#pragma once
#include <filesystem>
#include <vector>

namespace blitz {

struct PartitionOptions {
    int parts = 2;
    float ring_fraction = .1f;
    float outside_fraction = .2f;
    bool region_masks = false;
    std::filesystem::path mask_edits;
};

// Writes partitions.json and numbered prepared datasets in a new folder.
void partition_scene(const std::filesystem::path& dataset, const std::filesystem::path& folder,
                     PartitionOptions options = {});
void merge_partitions(const std::filesystem::path& plan, const std::filesystem::path& output,
                      const std::vector<std::filesystem::path>& models);

}
