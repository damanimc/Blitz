#pragma once

#include "inference/ort_session.hpp"
#include "inference/pt_reader.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace blitz::inference {

// Hydrate a weight-free ONNX graph skeleton (.skel.onnx) with raw tensor weights read directly
// from a PyTorch .pt archive (zero Python, zero PyTorch), returning a complete ONNX model in memory.
std::vector<std::uint8_t> hydrate_onnx_from_pt(const std::filesystem::path& skeleton_onnx_path,
                                               const PtArchive& pt_archive);

// Load an OrtSession directly from a weight-free ONNX skeleton + a PyTorch .pt checkpoint.
bool load_session_from_pt(OrtSession& session,
                          const std::filesystem::path& skeleton_onnx_path,
                          const PtArchive& pt_archive,
                          const SessionOptions& opts = {});

} // namespace blitz::inference
