#pragma once

#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace blitz {

struct ClipSpan {
    double start;
    double end;
};

// Parse HH:MM:SS:FF or SMPTE drop-frame HH:MM:SS;FF.
double timecode_seconds(std::string_view timecode, int rate_numerator, int rate_denominator);

// Return the common interval on the reference clock. Each source starts at its offset.
ClipSpan aligned_span(const std::vector<double>& offsets, const std::vector<double>& durations,
                      std::optional<ClipSpan> trim = {});

// The candidate's start relative to the reference start on the common clock.
// Audio buffers must use the same sample rate and contain finite mono PCM.
std::optional<double> audio_offset(const std::vector<float>& reference,
                                   const std::vector<float>& candidate,
                                   int sample_rate, double max_shift_seconds);

// Lower-rate, full-clip fallback for cameras that start beyond the short
// audio window. Accepts up to 15 minutes per source and searches 10 minutes.
std::optional<double> wide_audio_offset(const std::vector<float>& reference,
                                        const std::vector<float>& candidate,
                                        int sample_rate);

// Correlate per-frame visual motion at the same sample rate. Returns the
// candidate's start on the reference clock and a normalized confidence.
std::optional<std::pair<double,double>> motion_offset(const std::vector<float>& reference,
    const std::vector<float>& candidate, int sample_rate, double max_shift_seconds);

} // namespace blitz
