#pragma once
#include <filesystem>
#include <string>
#include <vector>

namespace blitz {
enum class PoseFeatures { sift, loma_b128 };

inline std::vector<std::wstring> pose_feature_args(const std::filesystem::path& database,
                                                   const std::filesystem::path& images,
                                                   const std::wstring& camera_model,
                                                   PoseFeatures type, int count,
                                                   const std::filesystem::path& models = {}) {
    std::vector<std::wstring> args{L"feature_extractor", L"--database_path", database.wstring(),
                                   L"--image_path", images.wstring(), L"--ImageReader.camera_model", camera_model};
    if (type == PoseFeatures::loma_b128)
        args.insert(args.end(), {L"--FeatureExtraction.type", L"LOMA_B128", L"--LomaExtraction.max_num_features"});
    else
        args.push_back(L"--SiftExtraction.max_num_features");
    args.push_back(std::to_wstring(count));
    if (type == PoseFeatures::loma_b128 && !models.empty())
        args.insert(args.end(), {L"--LomaExtraction.detector_model_path", (models/"loma_detector.onnx").wstring(),
                                 L"--LomaExtraction.descriptor_b128_model_path", (models/"loma_descriptor_dedode_b.onnx").wstring()});
    return args;
}

inline std::vector<std::wstring> pose_match_args(const std::filesystem::path& database,
                                                 PoseFeatures type, bool sequential,
                                                 const std::filesystem::path& models = {}) {
    std::vector<std::wstring> args{sequential ? L"sequential_matcher" : L"exhaustive_matcher",
                                   L"--database_path", database.wstring()};
    if (type == PoseFeatures::loma_b128)
        args.insert(args.end(), {L"--FeatureMatching.type", L"LOMA_B128"});
    if (type == PoseFeatures::loma_b128 && !models.empty())
        args.insert(args.end(), {L"--LomaMatching.b128_model_path", (models/"loma_matcher_B128.onnx").wstring()});
    return args;
}
}
