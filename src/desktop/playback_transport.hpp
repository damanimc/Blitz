#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace blitz::desktop {
// Subdivide each captured interval independently so irregular camera timestamps are preserved.
struct SubframeTimeline {
    int frames, divisions;
    const std::vector<float>& times;

    int last() const { return std::max(0,frames-1) * divisions; }

    float at(int sample) const {
        if (times.empty() || int(times.size()) != frames)
            return float(sample) / std::max(1,last());
        const int i = sample / divisions;
        if (i >= frames-1) return times.back();
        return times[i] + (times[i+1]-times[i]) * ((sample % divisions) / float(divisions));
    }

    int nearest(float time) const {
        if (!last()) return 0;
        if (int(times.size()) != frames)
            return std::clamp(int(std::round(time*last())),0,last());
        const auto next = std::upper_bound(times.begin(),times.end(),time);
        if (next == times.begin()) return 0;
        if (next == times.end()) return last();
        const int i = int(next-times.begin())-1;
        return i*divisions + int(std::round(divisions*(time-times[i]) / (*next-times[i])));
    }
};

class PlaybackTransport {
public:
    float time = 0.f, rate = 1.f;
    double duration = 5.;
    bool playing = false;
    bool loop = false;

    void set_playing(bool play, double now) {
        playing = play;
        clock_ = now;
        if (play && time >= 1.f) time = 0.f;
    }

    bool advance(double now) {
        if (!playing) return false;
        const double next = time + std::max(0.,now-clock_)*rate/std::max(.1,duration);
        time = float(loop ? std::fmod(next,1.) : std::min(next,1.));
        clock_ = now;
        if (!loop && time >= 1.f) playing = false;
        return true;
    }

private:
    double clock_ = 0.;
};
}
