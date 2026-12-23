#include "training/schedule.hpp"
#include "capture/dataset.hpp"
#include "core/vendor/pocketfft/pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <random>
#include <thread>

namespace blitz {
namespace {

// Studio shuffles its training cameras with Python's seed-zero MT19937
// before choosing spectrum samples. Python initializes from a one-word key.
struct GrowthRandomSeed {
    using result_type = std::uint32_t;

    template<class Iterator>
    void generate(Iterator first, Iterator last) const {
        std::array<result_type,std::mt19937::state_size> state{};
        state[0] = 19650218u;
        for (std::size_t i = 1; i < state.size(); ++i)
            state[i] = 1812433253u*(state[i-1]^(state[i-1]>>30))+result_type(i);
        std::size_t i = 1;
        const auto advance = [&] {
            if (++i == state.size()) {
                state[0] = state.back();
                i = 1;
            }
        };
        for (std::size_t n = 0; n < state.size(); ++n, advance())
            state[i] ^= 1664525u*(state[i-1]^(state[i-1]>>30));
        for (std::size_t n = 1; n < state.size(); ++n, advance())
            state[i] = (state[i]^(1566083941u*(state[i-1]^(state[i-1]>>30))))-result_type(i);
        state[0] = 0x80000000u;
        std::copy_n(state.begin(),last-first,first);
    }
};

void shuffle_training_samples(std::vector<const View*>& views) {
    GrowthRandomSeed seed;
    std::mt19937 random(seed);
    for (std::size_t bound = views.size(); bound > 1; --bound) {
        int bits = 0;
        for (auto value = bound; value != 0; value >>= 1)
            ++bits;
        std::uint64_t sample;
        do {
            if (bits <= 32) {
                sample = random()>>(32-bits);
            } else {
                sample = random();
                sample |= std::uint64_t(random()>>(64-bits))<<32;
            }
        } while (sample >= bound);
        std::swap(views[bound-1],views[std::size_t(sample)]);
    }
}

class CenteredSpectrum {
public:
    CenteredSpectrum(int width, int height)
        : width_(width), height_(height), sums_(std::size_t(width+1)*(height+1)) {}

    void accumulate(const CenteredSpectrum& other) {
        std::transform(sums_.begin(),sums_.end(),other.sums_.begin(),sums_.begin(),std::plus<>{});
    }

    void average(std::size_t count) {
        for (auto& value : sums_)
            value /= double(count);
    }

    double window(double scale) const {
        if (scale <= 1.)
            return sums_.back();
        const auto width = std::max(1,int(width_/scale)), height = std::max(1,int(height_/scale));
        const auto x = width_/2-width/2, y = height_/2-height/2;
        return at(x+width,y+height)-at(x,y+height)-at(x+width,y)+at(x,y);
    }

    double scale_for(double energy, double largest = 8.) const {
        if (energy >= window(1.))
            return 1.;
        double low = 0., high = 1.;
        for (int i = 0; i < 48; ++i) {
            const auto middle = (low+high)*.5;
            if (window(1./std::max(middle,1.e-7)) < energy)
                low = middle;
            else
                high = middle;
        }
        return std::clamp(1./std::max(high,1.e-7),1.,largest);
    }

    void load(const View& view, std::vector<float>& signal, std::vector<float>& magnitude,
              std::vector<std::complex<float>>& spectrum, unsigned threads) {
        const auto rgb = read_rgb(view);
        const auto half = width_/2+1;
        const pocketfft::shape_t shape{std::size_t(height_),std::size_t(width_)}, axes{0,1};
        const pocketfft::stride_t source{std::ptrdiff_t(width_*sizeof(float)),sizeof(float)};
        const pocketfft::stride_t destination{std::ptrdiff_t(half*sizeof(std::complex<float>)),
                                            sizeof(std::complex<float>)};
        std::fill(magnitude.begin(),magnitude.end(),0.f);
        for (int channel = 0; channel < 3; ++channel) {
            for (std::size_t i = 0; i < signal.size(); ++i)
                signal[i] = rgb[i*3+channel]/255.f;
            pocketfft::r2c(shape,source,destination,axes,true,signal.data(),spectrum.data(),1.f,threads);
            for (std::size_t i = 0; i < magnitude.size(); ++i)
                magnitude[i] += std::abs(spectrum[i]);
        }
        for (int y = 0; y < height_; ++y) {
            const int v = (y+(height_+1)/2)%height_;
            double row = 0.;
            for (int x = 0; x < width_; ++x) {
                const int u = (x+(width_+1)/2)%width_;
                const auto index = u < half ? std::size_t(v)*half+u
                    : std::size_t((height_-v)%height_)*half+width_-u;
                row += magnitude[index];
                sums_[offset(x+1,y+1)] = row+at(x+1,y);
            }
        }
    }

private:
    std::size_t offset(int x, int y) const { return std::size_t(y)*(width_+1)+x; }
    double at(int x, int y) const { return sums_[offset(x,y)]; }

    int width_, height_;
    std::vector<double> sums_;
};

} // namespace

Schedule Schedule::spectral(int steps, std::vector<const View*> views, bool old_order, double cutoff_fraction,
                            int start_divisor) {
    if (!old_order)
        shuffle_training_samples(views);
    Schedule schedule(steps, cutoff_fraction);
    if (std::abs(cutoff_fraction - .75) < 1e-6)
        schedule.cutoff_ = std::max(1,round_divide(3LL*steps,4));
    schedule.decay_start_ = schedule.cutoff_+1;
    const auto& camera = views.front()->camera;
    const auto count = std::size_t(camera.width)*camera.height;
    const auto complex_count = std::size_t(camera.width/2+1)*camera.height;
    CenteredSpectrum frame(camera.width,camera.height), combined(camera.width,camera.height);
    std::vector<float> signal(count), magnitude(complex_count);
    std::vector<std::complex<float>> frequencies(complex_count);
    const auto sample_count = std::min<std::size_t>(24,views.size());
    const auto threads = std::clamp(std::thread::hardware_concurrency()/3,1u,16u);
    double start = start_divisor > 1 ? double(start_divisor) : 8.;
    for (std::size_t sample = 0; sample < sample_count; ++sample) {
        const auto index = views.size() <= sample_count ? sample
            : std::size_t(std::llround(double(sample)*(views.size()-1)/(sample_count-1)));
        frame.load(*views[index],signal,magnitude,frequencies,threads);
        if (start_divisor <= 1)
            start = std::min(start,frame.scale_for(frame.window(1.)/4.));
        combined.accumulate(frame);
    }
    if (!old_order)
        combined.average(sample_count);
    const double baseline = old_order ? combined.window(start) : std::max(1.e-12,combined.window(start));
    const double total = old_order ? combined.window(1.) : std::max(baseline*(1.+1.e-9),combined.window(1.));
    if (old_order && (baseline <= 0. || baseline >= total))
        return schedule;

    constexpr int levels = 32;
    const double span = std::log(total/baseline);
    double scale = start;
    for (int level = 0; level < levels; ++level) {
        const double energy = baseline+(old_order ? (total-baseline)*level/(levels-1)
                                                  : (total-baseline)*(double(level)/(levels-1)));
        if (level == levels-1)
            scale = 1.;
        else if (level > 0)
            scale = std::min(scale,combined.scale_for(energy,start));
        schedule.boundaries_.push_back(!old_order && level == levels-1 ? double(schedule.cutoff_)
            : schedule.cutoff_*std::log(std::max(1.,energy/baseline))/span);
        schedule.areas_.push_back(1./(scale*scale));
    }
    return schedule;
}

int round_divide(long long numerator, int denominator) {
    const auto whole = numerator/denominator, twice_remainder = 2*(numerator%denominator);
    return int(whole+(twice_remainder > denominator || (twice_remainder == denominator && whole%2)));
}

} // namespace blitz
