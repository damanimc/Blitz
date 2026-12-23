#include "reconstruction/initialize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace blitz {
namespace {

using Vector = std::array<float, 3>;

float dot(const Vector& a, const Vector& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

Vector world_direction(const Camera& camera, const Vector& local) {
    const auto& r = camera.world_to_camera;
    return {r[0]*local[0] + r[4]*local[1] + r[8]*local[2],
            r[1]*local[0] + r[5]*local[1] + r[9]*local[2],
            r[2]*local[0] + r[6]*local[1] + r[10]*local[2]};
}

} // namespace

float reprojection_error(const Camera& camera, const Vector& point, float x, float y) {
    const auto& p = camera.world_to_camera;
    const float depth = p[8]*point[0] + p[9]*point[1] + p[10]*point[2] + p[11];
    if (depth <= .001f)
        return std::numeric_limits<float>::infinity();
    const float px = camera.fx*(p[0]*point[0] + p[1]*point[1] + p[2]*point[2] + p[3])/depth + camera.cx;
    const float py = camera.fy*(p[4]*point[0] + p[5]*point[1] + p[6]*point[2] + p[7])/depth + camera.cy;
    return std::hypot(x-px, y-py);
}

std::optional<Vector> triangulate(const Camera& first, float x1, float y1,
                                  const Camera& second, float x2, float y2) {
    const auto& a = first.world_to_camera;
    const auto& b = second.world_to_camera;
    const auto origin1 = world_direction(first, {-a[3], -a[7], -a[11]});
    const auto origin2 = world_direction(second, {-b[3], -b[7], -b[11]});
    const auto ray1 = world_direction(first, {(x1-first.cx)/first.fx, (y1-first.cy)/first.fy, 1});
    const auto ray2 = world_direction(second, {(x2-second.cx)/second.fx, (y2-second.cy)/second.fy, 1});
    const Vector separation{origin1[0]-origin2[0], origin1[1]-origin2[1], origin1[2]-origin2[2]};
    const float aa = dot(ray1, ray1);
    const float bb = dot(ray2, ray2);
    const float ab = dot(ray1, ray2);
    const float ar = dot(ray1, separation);
    const float br = dot(ray2, separation);
    const float determinant = aa*bb-ab*ab;
    if (determinant < .0003f*aa*bb)
        return {};
    const float t1 = (ab*br-bb*ar)/determinant;
    const float t2 = (aa*br-ab*ar)/determinant;
    if (t1 <= 0 || t2 <= 0)
        return {};
    Vector point;
    for (int i = 0; i < 3; ++i)
        point[i] = (origin1[i]+t1*ray1[i]+origin2[i]+t2*ray2[i])*.5f;
    if (!(reprojection_error(first,point,x1,y1) <= 2.f && reprojection_error(second,point,x2,y2) <= 2.f))
        return {};
    return point;
}

namespace {
constexpr float fusion_error = .8f;

std::optional<LinearTrack> fit_projective(const TimedPixel* observations, int count, float reference, bool moving) {
    const int columns = moving ? 6 : 3;
    const int rows = 2*count;
    if (rows < columns || count > 128)
        return {};
    double span = 1.;
    if (moving) {
        auto limits = std::minmax_element(observations,observations+count,
            [](const TimedPixel& a,const TimedPixel& b) { return a.time < b.time; });
        span = double(limits.second->time)-limits.first->time;
        if (!(span > 1e-5))
            return {};
    }
    double a[256][7];
    for (int i = 0; i < count; ++i) {
        const auto& observation = observations[i];
        const auto& camera = *observation.camera;
        const auto pose = camera.world_to_camera;
        const double image[2] = {(double(observation.x)-camera.cx)/camera.fx,
                                 (double(observation.y)-camera.cy)/camera.fy};
        const auto dt = (double(observation.time)-reference)/span;
        for (int axis = 0; axis < 2; ++axis) {
            auto& row = a[2*i+axis];
            for (int k = 0; k < 3; ++k) {
                row[k] = pose[axis*4+k]-image[axis]*pose[8+k];
                if (moving)
                    row[k+3] = row[k]*dt;
            }
            row[columns] = image[axis]*pose[11]-pose[axis*4+3];
        }
    }

    // Givens QR avoids squaring the condition number for narrow baselines.
    double largest = 0.;
    for (int column = 0; column < columns; ++column) {
        for (int row = rows-1; row > column; --row) {
            const auto top = a[row-1][column], bottom = a[row][column];
            if (bottom == 0.)
                continue;
            const auto pivot = std::hypot(top,bottom);
            const auto cosine = top/pivot, sine = bottom/pivot;
            for (int k = column; k <= columns; ++k) {
                const auto upper = a[row-1][k], lower = a[row][k];
                a[row-1][k] = cosine*upper+sine*lower;
                a[row][k] = cosine*lower-sine*upper;
            }
        }
        largest = std::max(largest,std::abs(a[column][column]));
    }
    double solution[6]{};
    for (int row = columns-1; row >= 0; --row) {
        if (!(std::abs(a[row][row]) > 1e-5*largest))
            return {};
        double rhs = a[row][columns];
        for (int column = row+1; column < columns; ++column)
            rhs -= a[row][column]*solution[column];
        solution[row] = rhs/a[row][row];
    }
    LinearTrack result;
    for (int k = 0; k < 3; ++k) {
        result.point[k] = float(solution[k]);
        result.velocity[k] = float(solution[k+3]/span);
        if (!std::isfinite(result.point[k]) || !(std::abs(result.velocity[k]) <= 65504.f))
            return {};
    }
    return result;
}

float track_error(const LinearTrack& track, const TimedPixel& observation, float reference) {
    auto point = track.point;
    for (int k = 0; k < 3; ++k)
        point[k] += track.velocity[k]*(observation.time-reference);
    return reprojection_error(*observation.camera,point,observation.x,observation.y);
}

struct Consensus {
    LinearTrack model{};
    std::uint64_t primary{}, secondary{};
    int primary_count{}, secondary_count{};
    double squared_error{};
};

Consensus score(const LinearTrack& model, const std::vector<FusionObservation>& observations,
                float reference, bool moving) {
    Consensus result;
    result.model = model;
    for (size_t i = 0; i < observations.size(); ++i) {
        const auto& item = observations[i];
        const auto error = track_error(model,item.primary,reference);
        if (error <= fusion_error) {
            result.primary |= std::uint64_t(1)<<i;
            ++result.primary_count;
            result.squared_error += double(error)*error;
            if (moving && item.secondary) {
                const auto next_error = track_error(model,*item.secondary,reference);
                if (next_error <= fusion_error) {
                    result.secondary |= std::uint64_t(1)<<i;
                    ++result.secondary_count;
                    result.squared_error += double(next_error)*next_error;
                }
            }
        }
    }
    return result;
}

bool better(const Consensus& candidate, const Consensus& best) {
    if (candidate.primary_count != best.primary_count)
        return candidate.primary_count > best.primary_count;
    if (candidate.secondary_count != best.secondary_count)
        return candidate.secondary_count > best.secondary_count;
    return candidate.squared_error < best.squared_error;
}
}

std::optional<LinearTrack> triangulate_motion(const std::array<TimedPixel,4>& observations, float reference) {
    const auto fit = fit_projective(observations.data(),int(observations.size()),reference,true);
    if (!fit || !std::all_of(observations.begin(),observations.end(),[&](const TimedPixel& pixel) {
        return track_error(*fit,pixel,reference) <= fusion_error;
    }))
        return {};
    return fit;
}

std::optional<FusedTrack> fuse_observations(const std::vector<FusionObservation>& observations, float reference) {
    if (observations.size() < 3 || observations.size() > 64)
        return {};
    Consensus stationary, moving;
    const auto& anchor = observations.front();
    for (size_t j = 1; j < observations.size(); ++j) {
        const auto& other = observations[j];
        const auto& a = anchor.primary;
        const auto& b = other.primary;
        if (const auto point = triangulate(*a.camera,a.x,a.y,*b.camera,b.x,b.y)) {
            const auto candidate = score({*point,{}},observations,reference,false);
            if ((candidate.primary & 1) && better(candidate,stationary))
                stationary = candidate;
        }
        if (anchor.secondary && other.secondary) {
            const auto hypothesis = triangulate_motion({a,b,*anchor.secondary,*other.secondary},reference);
            if (hypothesis) {
                const auto candidate = score(*hypothesis,observations,reference,true);
                if ((candidate.primary & 1) && candidate.secondary_count >= 2 && better(candidate,moving))
                    moving = candidate;
            }
        }
    }

    const bool use_motion = moving.primary_count >= 2 && moving.primary_count >= stationary.primary_count;
    auto best = use_motion ? moving : stationary;
    if (best.primary_count < 2)
        return {};
    if (best.primary_count >= 3) {
        std::vector<TimedPixel> inliers;
        inliers.reserve(best.primary_count+best.secondary_count);
        for (size_t i = 0; i < observations.size(); ++i) {
            if (best.primary & (std::uint64_t(1)<<i))
                inliers.push_back(observations[i].primary);
            if (best.secondary & (std::uint64_t(1)<<i))
                inliers.push_back(*observations[i].secondary);
        }
        if (const auto fit = fit_projective(inliers.data(),int(inliers.size()),reference,use_motion)) {
            const auto candidate = score(*fit,observations,reference,use_motion);
            if ((candidate.primary & 1) && (!use_motion || candidate.secondary_count >= 2) && better(candidate,best))
                best = candidate;
        }
    }
    return FusedTrack{best.model,best.primary,best.primary_count,use_motion};
}

} // namespace blitz
