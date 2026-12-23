#include "capture/timeline.hpp"
#include "core/vendor/pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <complex>
#include <numeric>
#include <limits>
#include <stdexcept>

namespace blitz {
namespace {

int pair(std::string_view code, std::size_t index) {
    if (code[index] < '0' || code[index] > '9' || code[index+1] < '0' || code[index+1] > '9')
        throw std::invalid_argument("Invalid timecode component");
    int number = 0;
    const auto end = code.data()+index+2;
    const auto result = std::from_chars(code.data()+index, end, number);
    if (result.ec != std::errc{} || result.ptr != end || number < 0)
        throw std::invalid_argument("Invalid timecode component");
    return number;
}

std::optional<double> fft_audio_offset(const std::vector<float>& reference,
                                       const std::vector<float>& candidate, int rate, int window) {
    if (std::min(reference.size(),candidate.size()) < std::size_t(rate)/4)
        return {};
    std::size_t size = 1;
    while (size < reference.size()+candidate.size()-1)
        size *= 2;
    if (size > (1u<<23))
        return {};

    const pocketfft::shape_t shape{size}, axes{0};
    const pocketfft::stride_t real_stride{sizeof(float)}, complex_stride{sizeof(std::complex<float>)};
    std::vector<float> signal(size);
    std::vector<std::complex<float>> first(size/2+1), second(first.size());
    const auto transform = [&](const std::vector<float>& input, auto& spectrum) {
        const double samples = double(input.size());
        const double mean = std::accumulate(input.begin(),input.end(),0.)/samples;
        double variance = 0.;
        for (std::size_t i = 0; i < input.size(); ++i) {
            if (!std::isfinite(input[i]))
                throw std::invalid_argument("Invalid PCM sample");
            const double centered = input[i]-mean;
            signal[i] = float(centered);
            variance += centered*centered;
        }
        if (variance <= 1.e-24*samples)
            return false;
        const float scale = float(std::sqrt(samples/variance));
        std::fill(signal.begin()+input.size(),signal.end(),0.f);
        pocketfft::r2c(shape,real_stride,complex_stride,axes,true,signal.data(),spectrum.data(),scale);
        return true;
    };
    if (!transform(reference,first) || !transform(candidate,second))
        return {};
    for (std::size_t i = 0; i < first.size(); ++i)
        first[i] *= std::conj(second[i]);
    pocketfft::c2r(shape,complex_stride,real_stride,axes,false,first.data(),signal.data(),1.f/float(size));
    const int lower = -std::min(window,int(candidate.size()-1));
    const int upper = std::min(window,int(reference.size()-1));
    double best = 0.;
    int offset = 0;
    for (int shift = lower; shift <= upper; ++shift) {
        const auto index = shift < 0 ? size-std::size_t(-shift) : std::size_t(shift);
        const double score = std::abs(signal[index]);
        if (score > best) {
            best = score;
            offset = shift;
        }
    }
    if (best < .12*std::max(reference.size(),candidate.size()))
        return {};
    return double(offset)/rate;
}

std::vector<float> envelope(const std::vector<float>& pcm, int block) {
    std::vector<float> result(pcm.size()/block);
    for (std::size_t bin = 0; bin < result.size(); ++bin) {
        const auto first = bin*block;
        double sum = 0;
        double energy = 0;
        for (int i = 0; i < block; ++i) {
            const float sample = pcm[first+i];
            if (!std::isfinite(sample))
                throw std::invalid_argument("Invalid PCM sample");
            sum += sample;
            energy += double(sample)*sample;
        }
        result[bin] = float(std::sqrt(std::max(0., energy/block-(sum/block)*(sum/block))));
    }
    return result;
}

double correlation(const std::vector<float>& reference, const std::vector<float>& candidate,
                   int shift, int stride, int minimum_overlap) {
    const int first = std::max(0, shift);
    const int last = std::min(int(reference.size()), int(candidate.size())+shift);
    if (last-first < minimum_overlap)
        return -1.;
    double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
    int count = 0;
    for (int i = first; i < last; i += stride) {
        const double x = reference[i];
        const double y = candidate[i-shift];
        a += x;
        b += y;
        aa += x*x;
        bb += y*y;
        ab += x*y;
        ++count;
    }
    const double denominator = (aa-a*a/count)*(bb-b*b/count);
    return denominator > 1e-18 ? (ab-a*b/count)/std::sqrt(denominator) : -1.;
}

} // namespace

double timecode_seconds(std::string_view code, int numerator, int denominator) {
    if (code.size() != 11 || code[2] != ':' || code[5] != ':' ||
        (code[8] != ':' && code[8] != ';') || numerator <= 0 || denominator <= 0)
        throw std::invalid_argument("Expected HH:MM:SS:FF or HH:MM:SS;FF and a positive frame rate");
    const int hours = pair(code, 0);
    const int minutes = pair(code, 3);
    const int seconds = pair(code, 6);
    const int frame = pair(code, 9);
    const int nominal = int(std::lround(double(numerator)/denominator));
    if (nominal > 100 || hours >= 24 || minutes >= 60 || seconds >= 60 || frame >= nominal)
        throw std::invalid_argument("Timecode components outside frame-rate limits");
    const int all_minutes = hours*60+minutes;
    int index = (all_minutes*60+seconds)*nominal+frame;
    if (code[8] == ';') {
        if (denominator != 1001 || (numerator != 30000 && numerator != 60000))
            throw std::invalid_argument("Drop-frame timecode requires 30000/1001 or 60000/1001 fps");
        const int dropped = nominal/15;
        if (minutes % 10 && seconds == 0 && frame < dropped)
            throw std::invalid_argument("Timecode labels a dropped frame");
        index -= dropped*(all_minutes-all_minutes/10);
    }
    return double(index)*denominator/numerator;
}

ClipSpan aligned_span(const std::vector<double>& offsets, const std::vector<double>& durations,
                      std::optional<ClipSpan> trim) {
    if (offsets.empty() || offsets.size() != durations.size())
        throw std::invalid_argument("One duration per clip is required");
    auto start = -std::numeric_limits<double>::infinity();
    auto end = -start;
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        if (!std::isfinite(offsets[i]) || !std::isfinite(durations[i]) || durations[i] <= 0)
            throw std::invalid_argument("Invalid source offset or duration");
        start = std::max(start, offsets[i]);
        end = std::min(end, offsets[i]+durations[i]);
    }
    if (trim) {
        if (!std::isfinite(trim->start) || !std::isfinite(trim->end))
            throw std::invalid_argument("Invalid trim bounds");
        start = std::max(start, trim->start);
        end = std::min(end, trim->end);
    }
    if (end <= start || !std::isfinite(end))
        throw std::invalid_argument("Clips have no shared interval inside the trim");
    return {start, end};
}

std::optional<double> audio_offset(const std::vector<float>& reference,
                                   const std::vector<float>& candidate,
                                   int sample_rate, double max_shift_seconds) {
    if (sample_rate < 1000 || sample_rate > 192000 ||
        !std::isfinite(max_shift_seconds) || max_shift_seconds < 0 || max_shift_seconds > 60)
        throw std::invalid_argument("Invalid audio sample rate or search window");
    if (std::max(reference.size(), candidate.size()) > std::size_t(sample_rate)*120)
        throw std::invalid_argument("Audio synchronization accepts up to two minutes per source");

    const int window = int(max_shift_seconds*sample_rate);
    if (const auto offset = fft_audio_offset(reference,candidate,sample_rate,window))
        return offset;
    const int block = sample_rate/100;
    const auto first = envelope(reference, block);
    const auto second = envelope(candidate, block);
    const int coarse_window = (window+block-1)/block;
    int best = 0;
    double confidence = -.5;
    for (int shift = -coarse_window; shift <= coarse_window; ++shift) {
        const double score = correlation(first, second, shift, 1, 25);
        if (score > confidence) {
            confidence = score;
            best = shift;
        }
    }
    if (confidence < .15)
        return {};
    const int lo = std::max(-window, best*block-block);
    const int hi = std::min(window, best*block+block);
    const int stride = std::max(1, sample_rate/4000);
    confidence = -.5;
    for (int shift = lo; shift <= hi; ++shift) {
        const double score = correlation(reference, candidate, shift, stride, sample_rate/4);
        if (score > confidence) {
            confidence = score;
            best = shift;
        }
    }
    if (confidence < .25)
        return {};
    return double(best)/sample_rate;
}

std::optional<std::pair<double,double>> motion_offset(const std::vector<float>& reference,
    const std::vector<float>& candidate, int sample_rate, double max_shift_seconds) {
    if (sample_rate < 1 || sample_rate > 240 || !std::isfinite(max_shift_seconds) ||
        max_shift_seconds < 0 || max_shift_seconds > 60)
        throw std::invalid_argument("Invalid visual motion sample rate or search window");
    if (std::min(reference.size(),candidate.size()) < std::size_t(3*sample_rate) ||
        std::max(reference.size(),candidate.size()) > std::size_t(120*sample_rate))
        return {};
    for (const auto& values : {&reference,&candidate}) {
        if (!std::all_of(values->begin(),values->end(),[](float value) { return std::isfinite(value); }))
            throw std::invalid_argument("Invalid visual motion sample");
    }
    const int limit = int(max_shift_seconds*sample_rate);
    const int longest = int(std::max(reference.size(),candidate.size()));
    double best = 0.;
    int best_shift = 0;
    for (int shift = -limit; shift <= limit; ++shift) {
        const int overlap = std::min(int(reference.size()),int(candidate.size())+shift) - std::max(0,shift);
        if (overlap < 3*sample_rate) continue;
        const double score = std::max(0.,correlation(reference,candidate,shift,1,3*sample_rate))
                             *overlap/longest;
        if (score > best) {
            best = score;
            best_shift = shift;
        }
    }
    if (best < .18) return {};
    return std::pair{double(best_shift)/sample_rate,best};
}

std::optional<double> wide_audio_offset(const std::vector<float>& reference,
                                        const std::vector<float>& candidate, int sample_rate) {
    if (sample_rate < 1000 || sample_rate > 8000 ||
        std::max(reference.size(),candidate.size()) > std::size_t(sample_rate)*900)
        throw std::invalid_argument("Wide audio synchronization accepts up to 15 minutes per source");
    if (std::min(reference.size(),candidate.size()) < std::size_t(3*sample_rate))
        return {};
    std::size_t size = 1;
    while (size < reference.size()+candidate.size()-1) size *= 2;
    if (size > (1u<<23)) return {};
    const pocketfft::shape_t shape{size}, axes{0};
    const pocketfft::stride_t real_stride{sizeof(float)}, complex_stride{sizeof(std::complex<float>)};
    std::vector<float> signal(size);
    std::vector<std::complex<float>> first(size/2+1), second(first.size());
    std::vector<double> sum_a(reference.size()+1), sum_b(candidate.size()+1);
    std::vector<double> square_a(sum_a.size()), square_b(sum_b.size());
    const auto transform = [&](const std::vector<float>& input, auto& spectrum,
                               std::vector<double>& sums, std::vector<double>& squares) {
        for (std::size_t i = 0; i < input.size(); ++i) {
            if (!std::isfinite(input[i])) throw std::invalid_argument("Invalid PCM sample");
            signal[i] = input[i];
            sums[i+1] = sums[i]+input[i];
            squares[i+1] = squares[i]+double(input[i])*input[i];
        }
        std::fill(signal.begin()+input.size(),signal.end(),0.f);
        pocketfft::r2c(shape,real_stride,complex_stride,axes,true,signal.data(),spectrum.data(),1.f);
    };
    transform(reference,first,sum_a,square_a);
    transform(candidate,second,sum_b,square_b);
    for (std::size_t i = 0; i < first.size(); ++i)
        first[i] *= std::conj(second[i]);
    pocketfft::c2r(shape,complex_stride,real_stride,axes,false,first.data(),signal.data(),1.f/float(size));
    const int minimum = std::min(20*sample_rate,int(.8*std::min(reference.size(),candidate.size())));
    const int lower = -std::min(600*sample_rate,int(candidate.size()-1));
    const int upper = std::min(600*sample_rate,int(reference.size()-1));
    double best = 0.;
    int best_shift = 0;
    for (int shift = lower; shift <= upper; ++shift) {
        const int a0 = std::max(0,shift);
        const int a1 = std::min(int(reference.size()),int(candidate.size())+shift);
        const int count = a1-a0;
        if (count < minimum) continue;
        const int b0 = a0-shift, b1 = b0+count;
        const double sa = sum_a[a1]-sum_a[a0], sb = sum_b[b1]-sum_b[b0];
        const double va = square_a[a1]-square_a[a0]-sa*sa/count;
        const double vb = square_b[b1]-square_b[b0]-sb*sb/count;
        if (va <= 1e-15 || vb <= 1e-15) continue;
        const auto index = shift < 0 ? size-std::size_t(-shift) : std::size_t(shift);
        const double score = std::abs((signal[index]-sa*sb/count)/std::sqrt(va*vb));
        if (score > best) { best = score; best_shift = shift; }
    }
    return best >= .12 ? std::optional<double>{double(best_shift)/sample_rate} : std::nullopt;
}

} // namespace blitz
