// Native GPU lens integration and finishing pipeline.

#include "effects/optics_cuda.hpp"
#include "cuda/buffer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace blitz::effects {
namespace {

constexpr float kPi = 3.14159265359f;
constexpr float kRad = 0.01745329252f;

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
}

template <typename T>
struct ScratchBuf {
    T* ptr = nullptr;
    std::size_t cap = 0;

    ~ScratchBuf() {
        if (ptr) cudaFree(ptr);
    }

    T* ensure(std::size_t count) {
        if (count > cap) {
            if (ptr) cudaFree(ptr);
            ptr = nullptr;
            cap = std::max(count, cap + cap / 2);
            check_cuda(cudaMalloc(&ptr, cap * sizeof(T)), "Allocate optics GPU scratch");
        }
        return ptr;
    }
};

// 6D Joe-Kuo Sobol direction numbers (dimensions 1..6) with fixed random-digit scramble (seed 29).
std::vector<std::array<double, 6>> scrambled_sobol_6d(int count) {
    static constexpr std::uint32_t kScramble[6] = {
        0x6c8e9cf5u, 0xb5297a4du, 0x1b56c4e9u,
        0x9e3779b9u, 0x7f4a7c15u, 0x2c1b3c6du
    };
    // Polynomials (s, a, initial m_i) from Joe & Kuo (2008) for dims 2..6:
    // dim 2: s=1, a=0, m={1}
    // dim 3: s=2, a=1, m={1,3}
    // dim 4: s=3, a=1, m={1,3,1}
    // dim 5: s=3, a=2, m={1,1,1}
    // dim 6: s=4, a=1, m={1,1,3,3}
    std::uint32_t V[6][32]{};
    for (int i = 0; i < 32; ++i)
        V[0][i] = 1u << (31 - i);

    auto init_dim = [&](int dim, int s, std::uint32_t a, const int* m_init) {
        std::uint32_t m[32]{};
        for (int i = 0; i < s; ++i) {
            m[i] = std::uint32_t(m_init[i]);
            V[dim][i] = m[i] << (31 - i);
        }
        for (int i = s; i < 32; ++i) {
            std::uint32_t val = m[i - s] ^ (m[i - s] << s);
            for (int k = 1; k < s; ++k) {
                if ((a >> (s - 1 - k)) & 1u)
                    val ^= (m[i - k] << k);
            }
            m[i] = val;
            V[dim][i] = (i < 31) ? (val << (31 - i)) : val;
        }
    };
    const int m2[] = {1};          init_dim(1, 1, 0, m2);
    const int m3[] = {1, 3};       init_dim(2, 2, 1, m3);
    const int m4[] = {1, 3, 1};    init_dim(3, 3, 1, m4);
    const int m5[] = {1, 1, 1};    init_dim(4, 3, 2, m5);
    const int m6[] = {1, 1, 3, 3}; init_dim(5, 4, 1, m6);

    std::vector<std::array<double, 6>> out(std::max(1, count));
    std::uint32_t x[6]{};
    for (int n = 0; n < static_cast<int>(out.size()); ++n) {
        if (n > 0) {
            int c = 0;
            unsigned value = unsigned(n - 1);
            while ((value & 1u) != 0u) {
                value >>= 1u;
                ++c;
            }
            for (int d = 0; d < 6; ++d)
                x[d] ^= V[d][std::min(c, 31)];
        }
        for (int d = 0; d < 6; ++d)
            out[n][d] = double(x[d] ^ kScramble[d]) * (1.0 / 4294967296.0);
    }
    return out;
}

struct Mat2 {
    double a = 1.0, b = 0.0, c = 0.0, d = 1.0;

    Mat2 operator*(double s) const { return {a * s, b * s, c * s, d * s}; }
    Mat2 operator*(const Mat2& r) const {
        return {
            a * r.a + b * r.c, a * r.b + b * r.d,
            c * r.a + d * r.c, c * r.b + d * r.d
        };
    }
    std::array<double, 2> apply(double x, double y) const {
        return {a * x + b * y, c * x + d * y};
    }
    double det() const { return a * d - b * c; }
    std::array<double, 2> solve(double x, double y) const {
        const double dt = det();
        if (std::abs(dt) < 1e-18)
            return {1e9, 1e9};
        return {(d * x - b * y) / dt, (-c * x + a * y) / dt};
    }
    double max_singular_value() const {
        const double e = 0.5 * (a * a + b * b + c * c + d * d);
        const double diff = 0.5 * (a * a + b * b - c * c - d * d);
        const double cross = a * c + b * d;
        const double f = std::sqrt(diff * diff + cross * cross);
        return std::sqrt(std::max(0.0, e + f));
    }
};

Mat2 rot2(double angle) {
    const double cs = std::cos(angle), sn = std::sin(angle);
    return {cs, -sn, sn, cs};
}

Mat2 diag2(double sx, double sy) {
    return {sx, 0.0, 0.0, sy};
}

double smooth_host(double a, double b, double x) {
    const double t = std::clamp((x - a) / std::max(b - a, 1e-8), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Parameter indices match schema.json & optical_fields exact order (0..57):
enum OptIdx : int {
    P_FOCAL_MM = 0, P_F_NUMBER = 1, P_SCENE_UNIT_SCALE = 2, P_FOCUS_M = 3,
    P_CHARACTER = 4, P_SWIRL = 5, P_SWIRL_TWIST = 6, P_CENTER_PROTECTION = 7,
    P_SWIRL_START = 8, P_VINTAGE_RESPONSE = 9, P_OVAL_DRIFT = 10, P_BOKEH_RIM = 11,
    P_BOKEH_SPREAD = 12, P_OVAL_EDGE = 13, P_ANAMORPHIC_STRENGTH = 14, P_OVAL = 15,
    P_FALLOFF = 16, P_DISTORTION = 17, P_SOFTNESS = 18, P_SPHERICAL = 19,
    P_FISHEYE = 20, P_FISHEYE_FOV = 21, P_FISHEYE_ZOOM = 22, P_FILTER_DUST = 23,
    P_FILTER_SMUDGE = 24, P_CIRCLE_SIZE = 25, P_EDGE_SOFTNESS = 26, P_RIM_FALLOFF = 27,
    P_FRINGE = 28, P_FIELD_CURVATURE = 29, P_OVAL_ROTATION = 30, P_APERTURE_ROUNDNESS = 31,
    P_APODIZATION = 32, P_BLADES = 33, P_APERTURE_ROTATION = 34, P_OBSTRUCTION = 35,
    P_PRESERVE_FOCUS = 36, P_PRISM_MODE = 37, P_PRISM_WIDTH = 38, P_PRISM_STRENGTH = 39,
    P_PRISM_SEPARATION = 40, P_PRISM_ROTATION = 41, P_PRISM_CLEAR = 42, P_PRISM_X = 43,
    P_PRISM_Y = 44, P_PRISM_FEATHER = 45, P_CREATIVE_MODE = 46, P_CREATIVE_BLUR = 47,
    P_CREATIVE_SIZE = 48, P_CREATIVE_X = 49, P_CREATIVE_Y = 50, P_CREATIVE_ANGLE = 51,
    P_SPLIT_FOCUS = 52, P_SPLIT_DISTANCE = 53, P_SPLIT_POSITION = 54, P_SPLIT_ANGLE = 55,
    P_SPLIT_FEATHER = 56, P_NEUTRAL = 57
};

Mat2 pupil_matrix(const std::array<float, 58>& lens, double nx, double ny) {
    const double amount = double(lens[P_CHARACTER]) * (1.0 - double(lens[P_NEUTRAL]));
    const double field = std::hypot(nx, ny);
    const double cp = lens[P_CENTER_PROTECTION];
    const double local = amount * (cp > 0.0 ? smooth_host(cp, std::min(1.2, cp + 0.25), field / 1.5) : 1.0);
    const double rel_ap = 1.8 / std::max(double(lens[P_F_NUMBER]), 0.15);
    const double stop_mech = std::min(1.35, std::pow(rel_ap, 1.25));
    const double theta = std::atan2(ny, nx);
    const double stretch = 1.0 + std::max(0.0, double(lens[P_SWIRL]) - 1.5) * local * stop_mech * 0.65 *
                                 smooth_host(lens[P_SWIRL_START], 0.95, field);
    const double twist = (double(lens[P_SWIRL_TWIST]) * double(kPi) / 180.0) * local *
                         smooth_host(lens[P_SWIRL_START], 0.95, field);
    const double squeeze = std::max(0.05,
        1.0 + (double(lens[P_OVAL]) - 1.0 + double(lens[P_OVAL_EDGE]) * smooth_host(0.12, 1.0, field)) *
              amount * double(lens[P_ANAMORPHIC_STRENGTH]));
    const double angle = ((double(lens[P_OVAL_ROTATION]) +
                           double(lens[P_OVAL_DRIFT]) * smooth_host(0.1, 1.0, field) * nx / std::max(field, 1e-5)) *
                          double(kPi) / 180.0) * amount;
    const double spread = 1.0 + (double(lens[P_BOKEH_SPREAD]) - 1.0) * amount;
    return (rot2(angle) * (diag2(1.0 / squeeze, 1.0) * spread)) *
           (rot2(theta + twist) * diag2(1.0 / std::sqrt(stretch), stretch) * rot2(-theta));
}

std::vector<Mat2> build_proposals(const std::array<float, 58>& lens, double physical) {
    const double shape = std::abs(double(lens[P_SPHERICAL]) * double(lens[P_CHARACTER]) *
                                  (1.0 - double(lens[P_NEUTRAL]))) * 0.9;
    std::vector<Mat2> base;
    base.reserve(9);
    base.push_back(pupil_matrix(lens, 0.0, 0.0));
    for (int k = 0; k < 8; ++k) {
        const double a = k * double(kPi) / 4.0;
        base.push_back(pupil_matrix(lens, 1.5 * std::cos(a), 1.5 * std::sin(a)));
    }
    double bound = 1e-8;
    for (const auto& m : base)
        bound = std::max(bound, m.max_singular_value());
    bound *= (1.0 + shape) * 1.1;

    std::vector<Mat2> out;
    out.reserve(10);
    out.push_back(diag2(bound * physical, bound * physical));
    for (const auto& m : base)
        out.push_back(m * ((1.0 + shape * 0.5) * physical));
    return out;
}

std::pair<std::array<double, 2>, double> importance_sample(const std::array<double, 6>& row,
                                                           const std::vector<Mat2>& matrices) {
    const int idx = std::min(static_cast<int>(row[2] * matrices.size()),
                             static_cast<int>(matrices.size()) - 1);
    const double radius = std::sqrt(row[0]);
    const double angle = row[1] * 2.0 * double(kPi);
    const auto origin = matrices[idx].apply(radius * std::cos(angle), radius * std::sin(angle));
    double q = 0.0;
    for (const auto& m : matrices) {
        const auto u = m.solve(origin[0], origin[1]);
        if (u[0] * u[0] + u[1] * u[1] <= 1.0 + 1e-7) {
            const double det = std::abs(m.det());
            if (det > 1e-24)
                q += 1.0 / (double(matrices.size()) * double(kPi) * det);
        }
    }
    return {origin, std::max(q, 1e-12)};
}

// 6 cubemap face rotations matching camera.py FACES (row-major 3x3)
constexpr double kFaces[6][9] = {
    { 1, 0, 0,  0, 1, 0,  0, 0, 1}, // 0: +Z front
    { 0, 0, 1,  0, 1, 0, -1, 0, 0}, // 1: +X right
    { 0, 0,-1,  0, 1, 0,  1, 0, 0}, // 2: -X left
    { 1, 0, 0,  0, 0,-1,  0, 1, 0}, // 3: -Y up
    { 1, 0, 0,  0, 0, 1,  0,-1, 0}, // 4: +Y down
    {-1, 0, 0,  0, 1, 0,  0, 0,-1}  // 5: -Z back
};

__device__ __forceinline__ float d_clamp(float x, float a, float b) {
    return fminf(b, fmaxf(a, x));
}

__device__ __forceinline__ float d_ss(float a, float b, float x) {
    const float t = d_clamp((x - a) / fmaxf(b - a, 1e-7f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ void synth_lens_map_device(float ix, float iy, const float* __restrict__ p,
                                      float ox, float oy, float branch_pick, float spectral,
                                      float proposal_pdf, float root_pick,
                                      float& dx, float& dy, float& dz,
                                      float& density, float& transmission) {
    const float focal_mm = p[0], f_number = p[1], character = p[4];
    const float swirl = p[5], swirl_twist = p[6], center_protection = p[7];
    const float swirl_start = p[8], vintage_response = p[9], oval_drift = p[10];
    const float bokeh_rim = p[11], bokeh_spread = p[12], oval_edge = p[13];
    const float anamorphic_strength = p[14], oval = p[15], falloff = p[16];
    const float distortion = p[17], softness = p[18], spherical = p[19];
    const float fisheye = p[20], fisheye_fov = p[21], fisheye_zoom = p[22];
    const float filter_dust = p[23], filter_smudge = p[24], circle_size = p[25];
    const float edge_softness = p[26], rim_falloff = p[27], fringe = p[28];
    const float field_curvature = p[29], oval_rotation = p[30], aperture_roundness = p[31];
    const float apodization = p[32], blades = p[33], aperture_rotation = p[34];
    const float obstruction = p[35], preserve_focus = p[36], prism_mode = p[37];
    const float prism_width = p[38], prism_strength = p[39], prism_separation = p[40];
    const float prism_rotation = p[41], prism_clear = p[42], prism_x = p[43];
    const float prism_y = p[44], prism_feather = p[45], creative_mode = p[46];
    const float creative_blur = p[47], creative_size = p[48], creative_x = p[49];
    const float creative_y = p[50], creative_angle = p[51], split_focus = p[52];
    const float split_distance = p[53], split_position = p[54], split_angle = p[55];
    const float split_feather = p[56], neutral = p[57];

    const float width = p[58], height = p[59], fx = p[60], fy = p[61], cx = p[62], cy = p[63];
    const float sensor = p[64];
    float focus = p[65];
    const float physical = p[66];

    float sx = (ix - cx) / width * sensor;
    float sy = -(iy - cy) / width * sensor * fx / fy;
    const float clear_x = 2.0f * sx / sensor - creative_x;
    const float clear_y = 2.0f * sy / sensor - creative_y;
    const float amount = d_clamp(character, 0.0f, 1.0f) * (1.0f - neutral);
    float focal = focal_mm;
    if (fisheye != 0.0f && neutral == 0.0f)
        focal = fminf(sensor, sensor * height / width) * 0.5f * circle_size / (fisheye_fov * kPi / 360.0f);
    if (split_focus != 0.0f && amount > 0.0f) {
        const float side = 2.0f * (sx * cosf(split_angle * kRad) + sy * sinf(split_angle * kRad)) / sensor - split_position;
        const float blend = amount * d_ss(-split_feather, split_feather, side);
        focus = 1.0f / ((1.0f - blend) / focus + blend / fmaxf(split_distance, 1e-6f));
    }

    float pick = branch_pick;
    const int pmode = int(prism_mode + 0.5f);
    if (pmode > 0 && prism_strength * amount > 1e-5f) {
        const float ux = 2.0f * sx / sensor - prism_x;
        const float uy = 2.0f * sy / sensor - prism_y;
        const float field = sqrtf(ux * ux + uy * uy) / sqrtf(1.0f + (height / width) * (height / width));
        const float rotation = prism_rotation * kRad;
        const float along = ux * cosf(rotation) + uy * sinf(rotation);
        const float across = -ux * sinf(rotation) + uy * cosf(rotation);
        float region = 1.0f;
        if (pmode == 6 || pmode == 12) region = d_ss(-prism_feather, prism_feather, along);
        if (pmode == 8) region = 1.0f - d_ss(0.12f, 0.12f + prism_feather, fabsf(across));
        if (pmode == 10) {
            const float boundary = 1.0f - prism_width - 0.45f * across * across;
            region = d_ss(boundary - prism_feather, boundary + prism_feather, along);
        }
        if (pmode == 13)
            region = d_ss(0.05f, 0.05f + prism_feather, along) *
                     (1.0f - d_ss(prism_width, prism_width + prism_feather, fabsf(across) / fmaxf(along, 0.05f)));
        const float chance = prism_strength * amount * d_ss(prism_clear, prism_clear + prism_feather, field) * region;
        if (pick < chance) {
            const int copies = (pmode == 1 || pmode == 12) ? 2 : (pmode == 2 ? 3 : (pmode == 3 ? 6 : 1));
            const float sample = pick / fmaxf(chance, 1e-6f) * float(copies);
            const int branch = int(sample);
            pick = sample - float(branch);
            const float angle = rotation + float(branch) * 2.0f * kPi / float(copies);
            if (pmode == 14) {
                const float b = pick < 0.57f ? 0.0f : (pick < 0.86f ? 1.0f : 2.0f);
                const float step = prism_separation * sensor * (b + 1.0f);
                sx += cosf(rotation) * step;
                sy += sinf(rotation) * step;
            } else if (pmode == 12) {
                const float fan = rotation + (branch == 0 ? -0.45f : 0.45f);
                sx += cosf(fan) * prism_separation * sensor;
                sy += sinf(fan) * prism_separation * sensor;
            } else if (pmode == 11) {
                const float x = sx, y = sy;
                sx = x * cosf(rotation) - y * sinf(rotation) + prism_separation * sensor;
                sy = x * sinf(rotation) + y * cosf(rotation);
            } else if (pmode == 7) {
                const float a = prism_separation * 2.8f + rotation, x = sx, y = sy;
                sx = x * cosf(a) - y * sinf(a);
                sy = x * sinf(a) + y * cosf(a);
            } else if (pmode == 9) {
                const float r = sqrtf(sx * sx + sy * sy);
                float a = atan2f(sy, sx) - rotation;
                const float sector = kPi / 3.0f;
                a = fabsf(a - sector * floorf(a / sector) - sector * 0.5f) + rotation;
                sx = r * cosf(a) + prism_separation * sensor;
                sy = r * sinf(a);
            } else if (pmode == 5) {
                const float scale = 1.0f + prism_separation * 3.0f, x = sx, y = sy;
                sx = (x * cosf(angle) - y * sinf(angle)) / scale;
                sy = (x * sinf(angle) + y * cosf(angle)) / scale;
            } else {
                sx += cosf(angle) * prism_separation * sensor;
                sy += sinf(angle) * prism_separation * sensor;
            }
        }
    }

    const float nx = 2.0f * sx / sensor, ny = 2.0f * sy / sensor;
    const float field2 = nx * nx + ny * ny;
    const float diagonal2 = field2 / (1.0f + (height / width) * (height / width));
    const float protected_edge = center_protection > 0.0f
        ? d_ss(center_protection, fminf(1.2f, center_protection + 0.25f), sqrtf(diagonal2))
        : 1.0f;
    const float local = amount * protected_edge;
    // Reference profile calibration is f/1.8: aberrations & mechanical barrel clipping clean up on stop-down.
    const float rel_ap = 1.8f / fmaxf(f_number, 0.15f);
    const float stop_mech = fminf(1.35f, powf(rel_ap, 1.25f));
    const float stop_soft = fminf(1.60f, rel_ap * rel_ap);
    const float stop_fringe = 0.35f + 0.65f * fminf(1.4f, rel_ap);
    const float stop_curv = 0.40f + 0.60f * fminf(1.3f, rel_ap);

    const float angle = atan2f(ny, nx);
    const float swirl_boost = fmaxf(0.0f, swirl - 1.5f) * local * stop_mech;
    const float stretch = 1.0f + swirl_boost * 0.65f * d_ss(swirl_start, 0.95f, sqrtf(field2));
    const float tilt = swirl_twist * kRad * local * d_ss(swirl_start, 0.95f, sqrtf(field2));
    // Front-anamorphic entrance pupil: vertical height = f/(2N), horizontal width = f/(2N * squeeze).
    const float squeeze = fmaxf(0.05f,
        1.0f + (oval - 1.0f + oval_edge * d_ss(0.12f, 1.0f, sqrtf(diagonal2))) * amount * anamorphic_strength);
    const float rotation = (oval_rotation + oval_drift * d_ss(0.1f, 1.0f, sqrtf(diagonal2)) * nx /
                            fmaxf(sqrtf(field2), 1e-5f)) * amount * kRad;
    const float spread = 1.0f + (bokeh_spread - 1.0f) * amount;
    const float ux = (ox * cosf(rotation) + oy * sinf(rotation)) / spread * squeeze;
    const float uy = (-ox * sinf(rotation) + oy * cosf(rotation)) / spread;
    const float radial = (ux * cosf(angle + tilt) + uy * sinf(angle + tilt)) * sqrtf(stretch);
    const float tangent = (-ux * sinf(angle + tilt) + uy * cosf(angle + tilt)) / stretch;
    float bx = (radial * cosf(angle) - tangent * sinf(angle)) / fmaxf(physical, 1e-8f);
    float by = (radial * sinf(angle) + tangent * cosf(angle)) / fmaxf(physical, 1e-8f);
    const float rho = sqrtf(bx * bx + by * by);

    const float shape = (fisheye != 0.0f) ? 0.0f
        : spherical * amount * 0.45f * fminf(powf(2.0f / fmaxf(f_number, 0.1f), 2.0f), 2.0f);
    float turning = shape < -0.4f ? sqrtf((0.5f * shape - 1.0f) / (3.0f * shape)) : 1.0f;
    turning = fminf(turning, 1.0f);
    const float endpoint = 1.0f + shape * 0.5f;
    const float maximum = turning * (1.0f + shape * (turning * turning - 0.5f));
    const bool two_roots = turning < 1.0f && rho >= endpoint && rho <= maximum;
    const bool upper = two_roots && root_pick >= 0.5f;
    float lo = upper ? turning : 0.0f, hi = upper ? 1.0f : turning;
    for (int k = 0; k < 18; ++k) {
        const float mid = (lo + hi) * 0.5f;
        const float val = mid * (1.0f + shape * (mid * mid - 0.5f));
        if ((val < rho) != upper) lo = mid;
        else hi = mid;
    }
    const float unit = rho <= maximum ? (lo + hi) * 0.5f : 2.0f;
    const float scale = 1.0f + shape * (unit * unit - 0.5f);
    bx /= fmaxf(scale, 0.01f);
    by /= fmaxf(scale, 0.01f);

    const float r2 = bx * bx + by * by;
    const float hole = obstruction * amount;
    float density_weight = (unit <= 1.0f && unit >= hole) ? 1.0f : 0.0f;
    const float radial_sample = (r2 - hole * hole) / fmaxf(1.0f - hole * hole, 1e-6f);
    const float rim = 0.55f * bokeh_rim * amount;
    density_weight *= ((1.0f - rim) + (radial_sample >= 0.78f ? rim / 0.22f : 0.0f)) / fmaxf(1.0f - hole * hole, 1e-6f);
    const float pupil_x = bx * cosf(angle) + by * sinf(angle);
    const float pupil_y = -bx * sinf(angle) + by * cosf(angle);
    float occlusion = fminf(0.70f, fminf(swirl, 1.5f) * local * stop_mech * 0.52f * d_ss(swirl_start, 0.98f, sqrtf(field2)));
    const float vintage = fminf(0.78f, fminf(swirl, 1.5f) * local * 0.66f *
        d_ss(fmaxf(0.0f, swirl_start - 0.02f), fmaxf(0.78f, swirl_start + 0.1f), sqrtf(field2)) *
        fminf(1.35f, powf(2.0f / fmaxf(f_number, 0.1f), 1.5f)));
    occlusion = occlusion * (1.0f - vintage_response) + vintage * vintage_response;
    const float edge = sqrtf((fabsf(pupil_x) + occlusion) * (fabsf(pupil_x) + occlusion) + pupil_y * pupil_y);
    if (occlusion > 1e-5f)
        density_weight *= 1.0f - d_ss(0.975f, 1.0f, edge);
    if (blades >= 3.0f && amount > 0.0f) {
        const float sector = 2.0f * kPi / blades;
        float theta = atan2f(by, bx) - aperture_rotation * kRad;
        theta -= sector * floorf((theta + sector * 0.5f) / sector);
        float boundary = cosf(kPi / blades) / cosf(theta);
        boundary = boundary * (1.0f - aperture_roundness) + aperture_roundness;
        density_weight *= 1.0f - amount * d_ss(boundary - 0.01f, boundary, unit);
    }
    density_weight *= expf(-apodization * amount * r2);
    const float jacobian = (spread * spread * sqrtf(stretch) * physical * physical * scale *
                            fabsf(1.0f + shape * (3.0f * r2 - 0.5f))) / squeeze;
    density = density_weight * (two_roots ? 2.0f : 1.0f) / fmaxf(kPi * jacobian * proposal_pdf, 1e-12f);

    if (preserve_focus == 0.0f) {
        focus *= 1.0f + softness * stop_soft * local * 0.30f * (r2 - 0.5f);
        focus *= fmaxf(0.2f, 1.0f + field_curvature * stop_curv * local * diagonal2 * 0.6f);
    }
    // Exact Gaussian thin-lens conjugate: 1/f = 1/z_focus + 1/v -> v = f / (1 - f / z_focus).
    // Produces true close-focus bellows extension (CoC * (1 + m)) and natural focus breathing.
    const float unit_scale = fmaxf(p[2], 1e-9f);
    const float focal_scene = focal * 0.001f / unit_scale;
    const float focus_ratio = (fisheye != 0.0f && neutral == 0.0f)
        ? 0.0f
        : d_clamp(focal_scene / fmaxf(focus, 1e-5f), 0.0f, 0.85f);
    const float image_distance_mm = focal / (1.0f - focus_ratio);

    const float mapping = 1.0f + distortion * amount * diagonal2 +
                          (spectral - 1.0f) * fringe * stop_fringe * amount * 0.018f * diagonal2;
    float tx = sx * mapping / image_distance_mm * focus;
    float ty = sy * mapping / image_distance_mm * focus;
    float circle = 1.0f;
    if (fisheye != 0.0f && neutral == 0.0f) {
        const float sensor_radius = fminf(sensor, sensor * height / width) * 0.5f * circle_size;
        const float dist = sqrtf(sx * sx + sy * sy);
        const float r = dist / fmaxf(sensor_radius, 0.001f);
        const float theta = fminf(1.5698f, r * fisheye_fov * kPi / 360.0f / fisheye_zoom);
        tx = sx / fmaxf(dist, 1e-6f) * tanf(theta) * focus;
        ty = sy / fmaxf(dist, 1e-6f) * tanf(theta) * focus;
        circle = (1.0f - d_ss(1.0f - edge_softness, 1.0f, r)) *
                 (1.0f - rim_falloff * amount * d_ss(0.65f, 1.0f, r));
    }
    const int cmode = int(creative_mode + 0.5f);
    if (cmode > 0 && creative_blur * local > 1e-5f) {
        const float a = creative_angle * kRad;
        const float distance = (cmode == 2)
            ? fabsf(-clear_x * sinf(a) + clear_y * cosf(a))
            : sqrtf(clear_x * clear_x + clear_y * clear_y);
        float mask = d_ss(creative_size, creative_size + 0.32f, distance);
        float blur = creative_blur * local * 0.035f * fminf(2.0f, 2.0f / fmaxf(f_number, 0.1f));
        if (cmode == 3) { mask = pick < 0.25f ? 1.0f : 0.0f; blur *= 2.0f; }
        if (cmode == 4) {
            mask = pick < 0.35f ? 1.0f : 0.0f;
            const float ring = pick < 0.15f ? 0.55f : 1.0f;
            tx += cosf(2.0f * kPi * pick) * blur * mask * ring * focus;
            ty += sinf(2.0f * kPi * pick) * blur * mask * ring * focus;
        } else {
            tx += bx * blur * mask * focus;
            ty += by * blur * mask * focus;
        }
    }
    float dirt = 1.0f;
    if (fisheye != 0.0f && amount > 0.0f) {
        const float gx = nx * 24.0f, gy = ny * 24.0f;
        float seed = sinf(floorf(gx) * 127.1f + floorf(gy) * 311.7f) * 43758.5453f;
        seed -= floorf(seed);
        const float x = gx - floorf(gx) - 0.5f, y = gy - floorf(gy) - 0.5f;
        const float spot = (1.0f - d_ss(0.025f, 0.15f, sqrtf(x * x + y * y))) * (seed >= 0.78f ? 1.0f : 0.0f);
        dirt = 1.0f - filter_dust * amount * spot * 0.75f;
        const float patch = d_ss(0.48f, 0.72f, 0.5f + 0.25f * sinf(nx * 9.0f + cosf(ny * 7.0f)) +
                                              0.25f * cosf(ny * 11.0f + nx * 3.0f));
        const float smear = filter_smudge * amount * patch * 0.055f * focus;
        tx += cosf(2.0f * kPi * pick) * sqrtf(fmaxf(radial_sample, 0.0f)) * smear;
        ty += sinf(2.0f * kPi * pick) * sqrtf(fmaxf(radial_sample, 0.0f)) * smear;
    }
    dx = tx - ox;
    dy = -(ty - oy);
    dz = focus;
    // Mechanical vignetting stops down with aperture; wide-angle lenses add subtle natural cos^4(theta) falloff.
    const float eff_falloff = falloff * (0.20f + 0.80f * stop_mech);
    const float tan_theta2 = (fisheye == 0.0f && falloff > 0.0f)
        ? (sx * sx + sy * sy) / fmaxf(image_distance_mm * image_distance_mm, 1.0f)
        : 0.0f;
    const float cos4_atten = (tan_theta2 > 0.0f)
        ? powf(1.0f + tan_theta2, -2.0f * d_clamp(amount * falloff, 0.0f, 1.0f))
        : 1.0f;
    transmission = expf(-eff_falloff * amount * field2) * cos4_atten * circle * dirt;
}

__device__ void atomicMinFloat(float* addr, float value) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i, assumed;
    while (__int_as_float(old) > value) {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(value));
    }
}

__device__ void atomicMaxFloat(float* addr, float value) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i, assumed;
    while (__int_as_float(old) < value) {
        assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(value));
    }
}

// FaceBounds layout: for each of 6 faces: xmin, xmax, ymin, ymax, count (5 floats * 6 = 30 floats)
// Plus front-hemisphere global bounds [30..34]: xmin, xmax, ymin, ymax, zmin
__global__ void init_ray_bounds_kernel(float* bounds) {
    const int i = threadIdx.x;
    if (i < 6) {
        bounds[i * 5 + 0] = 1e30f;
        bounds[i * 5 + 1] = -1e30f;
        bounds[i * 5 + 2] = 1e30f;
        bounds[i * 5 + 3] = -1e30f;
        bounds[i * 5 + 4] = 0.0f;
    }
    if (i == 0) {
        bounds[30] = 1e30f;
        bounds[31] = -1e30f;
        bounds[32] = 1e30f;
        bounds[33] = -1e30f;
        bounds[34] = 1e30f;
    }
}

__constant__ float c_faces[6][9] = {
    { 1, 0, 0,  0, 1, 0,  0, 0, 1},
    { 0, 0, 1,  0, 1, 0, -1, 0, 0},
    { 0, 0,-1,  0, 1, 0,  1, 0, 0},
    { 1, 0, 0,  0, 0,-1,  0, 1, 0},
    { 1, 0, 0,  0, 0, 1,  0,-1, 0},
    {-1, 0, 0,  0, 1, 0,  0, 0,-1}
};

__global__ void synth_lens_and_bounds_kernel(const float* __restrict__ params,
                                             float ox, float oy, float pick, float spectral,
                                             float pdf, float root,
                                             float* __restrict__ d_dx,
                                             float* __restrict__ d_dy,
                                             float* __restrict__ d_dz,
                                             float* __restrict__ d_density,
                                             float* __restrict__ d_trans,
                                             int* __restrict__ d_face,
                                             float* __restrict__ d_bounds,
                                             int width, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = width * height;
    float f_xmin = 1e30f, f_xmax = -1e30f, f_ymin = 1e30f, f_ymax = -1e30f, f_zmin = 1e30f;

    if (i < n) {
        float dx, dy, dz, dens, trans;
        synth_lens_map_device(float(i % width) + 0.5f, float(i / width) + 0.5f,
                              params, ox, oy, pick, spectral, pdf, root,
                              dx, dy, dz, dens, trans);
        d_dx[i] = dx;
        d_dy[i] = dy;
        d_dz[i] = dz;
        d_density[i] = dens;
        d_trans[i] = trans;

        const float zc = fmaxf(dz, 1e-8f);
        f_xmin = f_xmax = dx / zc;
        f_ymin = f_ymax = dy / zc;
        f_zmin = dz;

        const float ax = fabsf(dx), ay = fabsf(dy), az = fabsf(dz);
        int face = 0;
        if (az >= ax && az >= ay) face = (dz >= 0.0f) ? 0 : 5;
        else if (ax >= ay)        face = (dx >= 0.0f) ? 1 : 2;
        else                      face = (dy >= 0.0f) ? 4 : 3;
        d_face[i] = face;

        const float* R = c_faces[face];
        const float lx = dx * R[0] + dy * R[3] + dz * R[6];
        const float ly = dx * R[1] + dy * R[4] + dz * R[7];
        const float lz = fmaxf(dx * R[2] + dy * R[5] + dz * R[8], 1e-8f);
        const float xx = lx / lz, yy = ly / lz;
        atomicMinFloat(&d_bounds[face * 5 + 0], xx);
        atomicMaxFloat(&d_bounds[face * 5 + 1], xx);
        atomicMinFloat(&d_bounds[face * 5 + 2], yy);
        atomicMaxFloat(&d_bounds[face * 5 + 3], yy);
        atomicAdd(&d_bounds[face * 5 + 4], 1.0f);
    }

    // Block-level reduction for global front-face bounds
    __shared__ float s_vals[5][256];
    const int t = threadIdx.x;
    s_vals[0][t] = f_xmin;
    s_vals[1][t] = f_xmax;
    s_vals[2][t] = f_ymin;
    s_vals[3][t] = f_ymax;
    s_vals[4][t] = f_zmin;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) {
            s_vals[0][t] = fminf(s_vals[0][t], s_vals[0][t + stride]);
            s_vals[1][t] = fmaxf(s_vals[1][t], s_vals[1][t + stride]);
            s_vals[2][t] = fminf(s_vals[2][t], s_vals[2][t + stride]);
            s_vals[3][t] = fmaxf(s_vals[3][t], s_vals[3][t + stride]);
            s_vals[4][t] = fminf(s_vals[4][t], s_vals[4][t + stride]);
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicMinFloat(&d_bounds[30], s_vals[0][0]);
        atomicMaxFloat(&d_bounds[31], s_vals[1][0]);
        atomicMinFloat(&d_bounds[32], s_vals[2][0]);
        atomicMaxFloat(&d_bounds[33], s_vals[3][0]);
        atomicMinFloat(&d_bounds[34], s_vals[4][0]);
    }
}

__device__ __forceinline__ float lens_linear(float x) {
    return x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ float lens_srgb(float x) {
    return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(fmaxf(x, 0.0f), 1.0f / 2.4f) - 0.055f;
}

__device__ __forceinline__ void sample_interleaved(const float* __restrict__ img,
                                                   int channels,
                                                   int iw, int ih,
                                                   float x, float y,
                                                   float out_rgba[4]) {
    x = fminf(fmaxf(x, 0.0f), float(iw - 1));
    y = fminf(fmaxf(y, 0.0f), float(ih - 1));
    const int x0 = int(floorf(x)), y0 = int(floorf(y));
    const int x1 = min(x0 + 1, iw - 1), y1 = min(y0 + 1, ih - 1);
    const float u = x - float(x0), v = y - float(y0);
    const float w00 = (1.0f - u) * (1.0f - v);
    const float w10 = u * (1.0f - v);
    const float w01 = (1.0f - u) * v;
    const float w11 = u * v;

    const std::size_t i00 = (std::size_t(y0) * iw + x0) * channels;
    const std::size_t i10 = (std::size_t(y0) * iw + x1) * channels;
    const std::size_t i01 = (std::size_t(y1) * iw + x0) * channels;
    const std::size_t i11 = (std::size_t(y1) * iw + x1) * channels;
    for (int c = 0; c < 3; ++c)
        out_rgba[c] = img[i00 + c] * w00 + img[i10 + c] * w10 + img[i01 + c] * w01 + img[i11 + c] * w11;
    out_rgba[3] = (channels == 4)
        ? d_clamp(img[i00 + 3] * w00 + img[i10 + 3] * w10 + img[i01 + 3] * w01 + img[i11 + 3] * w11, 0.0f, 1.0f)
        : 1.0f;
}

__global__ void sample_cubemap_face_kernel(const float* __restrict__ d_dx,
                                           const float* __restrict__ d_dy,
                                           const float* __restrict__ d_dz,
                                           const int* __restrict__ d_face,
                                           int target_face,
                                           const float* __restrict__ tile,
                                           int tile_w, int tile_h, int tile_channels,
                                           float xmin, float ymin, float scale,
                                           float* __restrict__ cubemap_rgba,
                                           int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || d_face[i] != target_face)
        return;
    const float* R = c_faces[target_face];
    const float dx = d_dx[i], dy = d_dy[i], dz = d_dz[i];
    const float lx = dx * R[0] + dy * R[3] + dz * R[6];
    const float ly = dx * R[1] + dy * R[4] + dz * R[7];
    const float lz = fmaxf(dx * R[2] + dy * R[5] + dz * R[8], 1e-8f);
    const float x = (lx / lz - xmin) * scale - 0.5f;
    const float y = (ly / lz - ymin) * scale - 0.5f;
    float rgba[4];
    sample_interleaved(tile, tile_channels, tile_w, tile_h, x, y, rgba);
    for (int c = 0; c < 4; ++c)
        cubemap_rgba[std::size_t(i) * 4 + c] = rgba[c];
}

__global__ void clean_thin_lens_accum_kernel(const float* __restrict__ tile,
                                             int tile_channels,
                                             float weight,
                                             float* __restrict__ accum_rgb,
                                             int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const std::size_t ti = std::size_t(i) * tile_channels;
    const std::size_t oi = std::size_t(i) * 3;
    const float alpha = (tile_channels == 4) ? d_clamp(tile[ti + 3], 0.0f, 1.0f) : 1.0f;
    const float inv_a = 1.0f / fmaxf(alpha, 1e-8f);
    for (int c = 0; c < 3; ++c) {
        const float unpremult = d_clamp(tile[ti + c] * inv_a, 0.0f, 1.0f);
        accum_rgb[oi + c] += lens_linear(unpremult) * alpha * weight;
    }
}

__global__ void clean_thin_lens_finalize_kernel(float* __restrict__ accum_rgb,
                                                float inv_total_weight,
                                                int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const std::size_t oi = std::size_t(i) * 3;
    for (int c = 0; c < 3; ++c)
        accum_rgb[oi + c] = d_clamp(lens_srgb(accum_rgb[oi + c] * inv_total_weight), 0.0f, 1.0f);
}

// Storage layout: 15 floats per pixel:
// [0..2]: accum_rgb, [3..5]: weight_rgb, [6..8]: alpha_accum, [9..11]: fallback_rgb, [12..14]: fallback_alpha
__global__ void lens_accumulate_tile_kernel(const float* __restrict__ d_dx,
                                            const float* __restrict__ d_dy,
                                            const float* __restrict__ d_dz,
                                            const float* __restrict__ d_density,
                                            const float* __restrict__ d_trans,
                                            const float* __restrict__ tile,
                                            int tile_w, int tile_h, int tile_channels,
                                            float xmin, float ymin, float scale,
                                            float* __restrict__ storage,
                                            int n, bool first, int channel, bool chromatic) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float z = fmaxf(d_dz[i], 1e-8f);
    const float x = (d_dx[i] / z - xmin) * scale - 0.5f;
    const float y = (d_dy[i] / z - ymin) * scale - 0.5f;
    float rgba[4];
    sample_interleaved(tile, tile_channels, tile_w, tile_h, x, y, rgba);
    const float alpha = rgba[3];
    const float pdf = d_density[i];
    const float tr = d_trans[i];
    float* s = storage + std::size_t(i) * 15;
    for (int c = 0; c < 3; ++c) {
        const float unpremult = d_clamp(rgba[c] / fmaxf(alpha, 1e-8f), 0.0f, 1.0f);
        const float val = lens_linear(unpremult) * alpha * tr;
        if (first) {
            s[9 + c] = val;
            s[12 + c] = alpha;
        }
        if (!chromatic || c == channel) {
            s[0 + c] += val * pdf;
            s[3 + c] += pdf;
            s[6 + c] += alpha * pdf;
        }
    }
}

__global__ void lens_accumulate_rgba_kernel(const float* __restrict__ cubemap_rgba,
                                            const float* __restrict__ d_density,
                                            const float* __restrict__ d_trans,
                                            float* __restrict__ storage,
                                            int n, bool first, int channel, bool chromatic) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float* rgba = cubemap_rgba + std::size_t(i) * 4;
    const float alpha = rgba[3];
    const float pdf = d_density[i];
    const float tr = d_trans[i];
    float* s = storage + std::size_t(i) * 15;
    for (int c = 0; c < 3; ++c) {
        const float unpremult = d_clamp(rgba[c] / fmaxf(alpha, 1e-8f), 0.0f, 1.0f);
        const float val = lens_linear(unpremult) * alpha * tr;
        if (first) {
            s[9 + c] = val;
            s[12 + c] = alpha;
        }
        if (!chromatic || c == channel) {
            s[0 + c] += val * pdf;
            s[3 + c] += pdf;
            s[6 + c] += alpha * pdf;
        }
    }
}

__global__ void lens_finalize_kernel(const float* __restrict__ storage,
                                     float* __restrict__ out_rgb,
                                     float* __restrict__ out_alpha,
                                     int* __restrict__ missing,
                                     int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float* s = storage + std::size_t(i) * 15;
    float rgb[3], alpha = 0.0f;
    int uncovered_count = 0;
    for (int c = 0; c < 3; ++c) {
        const float w = s[3 + c];
        const bool uncov = (w <= 1e-10f);
        rgb[c] = uncov ? s[9 + c] : (s[0 + c] / fmaxf(w, 1e-10f));
        const float a = uncov ? s[12 + c] : (s[6 + c] / fmaxf(w, 1e-10f));
        alpha = fmaxf(alpha, a);
        uncovered_count += int(uncov);
    }
    alpha = d_clamp(alpha, 0.0f, 1.0f);
    if (out_alpha)
        out_alpha[i] = alpha;
    for (int c = 0; c < 3; ++c)
        out_rgb[std::size_t(i) * 3 + c] = lens_srgb(rgb[c] / fmaxf(alpha, 1e-8f)) * alpha;
    if (uncovered_count)
        atomicAdd(missing, uncovered_count);
}

__global__ void strip_rgba_to_rgb_kernel(const float* __restrict__ src,
                                         float* __restrict__ dst_rgb,
                                         float* __restrict__ dst_alpha,
                                         int channels, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    for (int c = 0; c < 3; ++c)
        dst_rgb[std::size_t(i) * 3 + c] = d_clamp(src[std::size_t(i) * channels + c], 0.0f, 1.0f);
    if (dst_alpha)
        dst_alpha[i] = (channels == 4) ? d_clamp(src[std::size_t(i) * 4 + 3], 0.0f, 1.0f) : 1.0f;
}

// --- Native CUDA Finishing Kernels (all 32 controls) ---

__global__ void scale_exposure_and_hot_kernel(const float* __restrict__ orig,
                                              float* __restrict__ exposed,
                                              float* __restrict__ hot,
                                              float gain, float threshold, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 3)
        return;
    const float v = orig[i] * gain;
    exposed[i] = v;
    hot[i] = fmaxf(v - threshold, 0.0f);
}

__global__ void resize_rgb_bilinear_kernel(const float* __restrict__ src, int sw, int sh,
                                           float* __restrict__ dst, int dw, int dh) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dw * dh)
        return;
    const int x = idx % dw, y = idx / dw;
    const float fx = d_clamp((float(x) + 0.5f) * float(sw) / float(dw) - 0.5f, 0.0f, float(sw - 1));
    const float fy = d_clamp((float(y) + 0.5f) * float(sh) / float(dh) - 0.5f, 0.0f, float(sh - 1));
    float rgba[4];
    sample_interleaved(src, 3, sw, sh, fx, fy, rgba);
    for (int c = 0; c < 3; ++c)
        dst[std::size_t(idx) * 3 + c] = rgba[c];
}

// Separable box average matching PyTorch F.avg_pool2d(img, k, 1, radius) with zero-padding.
__global__ void box_blur_1d_kernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   int w, int h, int radius, bool horizontal, float threshold_sub) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h)
        return;
    const int x = idx % w, y = idx / w;
    const int k = 2 * radius + 1;
    float sum[3] = {0.0f, 0.0f, 0.0f};
    if (horizontal) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const int sx = x + dx;
            if (sx >= 0 && sx < w) {
                const float* p = src + (std::size_t(y) * w + sx) * 3;
                for (int c = 0; c < 3; ++c)
                    sum[c] += fmaxf(p[c] - threshold_sub, 0.0f);
            }
        }
    } else {
        for (int dy = -radius; dy <= radius; ++dy) {
            const int sy = y + dy;
            if (sy >= 0 && sy < h) {
                const float* p = src + (std::size_t(sy) * w + x) * 3;
                for (int c = 0; c < 3; ++c)
                    sum[c] += p[c];
            }
        }
    }
    const float inv_k = 1.0f / float(k);
    for (int c = 0; c < 3; ++c)
        dst[std::size_t(idx) * 3 + c] = sum[c] * inv_k;
}

__global__ void add_bloom_kernel(float* __restrict__ rgb, const float* __restrict__ blur_img,
                                 float amount, int n3) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n3)
        rgb[i] += blur_img[i] * amount;
}

__global__ void add_halation_kernel(float* __restrict__ rgb, const float* __restrict__ blur_img,
                                    const float* __restrict__ hot, float amount, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float tint[3] = {1.0f, 0.17f, 0.035f};
    for (int c = 0; c < 3; ++c) {
        const float halo = fmaxf(blur_img[i * 3 + c] - hot[i * 3 + c] * 0.15f, 0.0f);
        rgb[i * 3 + c] += halo * tint[c] * amount;
    }
}

__global__ void add_streaks_kernel(float* __restrict__ rgb, const float* __restrict__ streak,
                                   float amount, bool blue_style, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float tint[3] = {blue_style ? 0.2f : 1.0f, blue_style ? 0.5f : 1.0f, 1.0f};
    for (int c = 0; c < 3; ++c)
        rgb[i * 3 + c] += streak[i * 3 + c] * tint[c] * amount;
}

__global__ void chromatic_finish_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                        int w, int h, float amount) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h)
        return;
    const int px = idx % w, py = idx / w;
    const float xx = w > 1 ? (-1.0f + 2.0f * float(px) / float(w - 1)) : 0.0f;
    const float yy = h > 1 ? (-1.0f + 2.0f * float(py) / float(h - 1)) : 0.0f;
    const float r2 = xx * xx + yy * yy;
    for (int c = 0; c < 3; ++c) {
        const float scale = 1.0f + float(c - 1) * amount * 0.005f * r2;
        const float u = d_clamp((xx * scale + 1.0f) * 0.5f * float(w - 1), 0.0f, float(w - 1));
        const float v = d_clamp((yy * scale + 1.0f) * 0.5f * float(h - 1), 0.0f, float(h - 1));
        float rgba[4];
        sample_interleaved(src, 3, w, h, u, v, rgba);
        dst[std::size_t(idx) * 3 + c] = rgba[c];
    }
}

__global__ void flare_ghosts_kernel(const float* __restrict__ orig, float* __restrict__ ghosts,
                                    int w, int h, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h)
        return;
    const int px = idx % w, py = idx / w;
    const float xx = w > 1 ? (-1.0f + 2.0f * float(px) / float(w - 1)) : 0.0f;
    const float yy = h > 1 ? (-1.0f + 2.0f * float(py) / float(h - 1)) : 0.0f;
    const float scales[3] = {-0.45f, -0.8f, -1.3f};
    const float energies[3] = {0.5f, 0.3f, 0.15f};
    float acc[3] = {0.0f, 0.0f, 0.0f};
    for (int g = 0; g < 3; ++g) {
        const float ux = xx * scales[g], uy = yy * scales[g];
        if (ux >= -1.0f && ux <= 1.0f && uy >= -1.0f && uy <= 1.0f) {
            const float fx = (ux + 1.0f) * 0.5f * float(w - 1);
            const float fy = (uy + 1.0f) * 0.5f * float(h - 1);
            float rgba[4];
            sample_interleaved(orig, 3, w, h, fx, fy, rgba);
            for (int c = 0; c < 3; ++c)
                acc[c] += fmaxf(rgba[c] - threshold, 0.0f) * energies[g];
        }
    }
    for (int c = 0; c < 3; ++c)
        ghosts[std::size_t(idx) * 3 + c] = acc[c];
}

__global__ void add_flares_kernel(float* __restrict__ rgb, const float* __restrict__ blurred_ghosts,
                                  float amount, int style, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float tint[3] = {1.0f, 1.0f, 1.0f};
    if (style == 1) { tint[0] = 1.0f; tint[1] = 0.65f; tint[2] = 0.3f; }
    else if (style == 2) { tint[0] = 0.3f; tint[1] = 0.65f; tint[2] = 1.0f; }
    for (int c = 0; c < 3; ++c)
        rgb[i * 3 + c] += blurred_ghosts[i * 3 + c] * tint[c] * amount;
}

__device__ __forceinline__ float hash_normal_01(std::uint32_t seed, int x, int y) {
    auto mix = [](std::uint32_t h) {
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        h *= 0xc2b2ae35u;
        h ^= h >> 16;
        return float(h) * (1.0f / 4294967296.0f);
    };
    const std::uint32_t base = seed * 747796405u + std::uint32_t(x) * 2654435761u + std::uint32_t(y) * 2246822519u;
    const float u1 = fmaxf(mix(base), 1e-7f);
    const float u2 = mix(base ^ 0x9e3779b9u);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * kPi * u2);
}

__global__ void dirt_and_grain_kernel(float* __restrict__ rgb, int w, int h,
                                      float dust_amt, float smudge_amt, float scratch_amt, float print_amt,
                                      float filter_scale, float filter_seed, float filter_clear,
                                      float grain_amt, float grain_size, std::uint32_t grain_seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h)
        return;
    const int px = idx % w, py = idx / w;
    const float xx = w > 1 ? (-1.0f + 2.0f * float(px) / float(w - 1)) : 0.0f;
    const float yy = h > 1 ? (-1.0f + 2.0f * float(py) / float(h - 1)) : 0.0f;
    const float r = sqrtf(xx * xx + yy * yy);

    if (dust_amt > 0.0f || smudge_amt > 0.0f || scratch_amt > 0.0f || print_amt > 0.0f) {
        const float pattern = sinf((xx * 37.0f + filter_seed * 0.13f) * filter_scale) *
                              cosf((yy * 31.0f - filter_seed * 0.27f) * filter_scale);
        const float clear = d_clamp((r - filter_clear) / 0.2f, 0.0f, 1.0f);
        const float dust = (fabsf(pattern) > 0.997f ? 1.0f : 0.0f) * dust_amt * 0.45f;
        const float smear = (sinf(xx * 9.0f * filter_scale + cosf(yy * 13.0f * filter_scale)) * 0.5f + 0.5f) * smudge_amt * 0.1f;
        const float scratches = (fabsf(sinf(xx * 157.0f * filter_scale + filter_seed)) > 0.9995f ? 1.0f : 0.0f) * scratch_amt * 0.35f;
        const float prints = (sinf(r * 155.0f * filter_scale + atan2f(yy, xx) * 3.0f) > 0.97f ? 1.0f : 0.0f) * print_amt * 0.12f;
        const float atten = 1.0f - clear * (dust + smear + scratches + prints);
        for (int c = 0; c < 3; ++c)
            rgb[std::size_t(idx) * 3 + c] *= atten;
    }

    if (grain_amt > 0.0f) {
        const int gw = max(1, int(roundf(float(w) / fmaxf(1.0f, grain_size))));
        const int gh = max(1, int(roundf(float(h) / fmaxf(1.0f, grain_size))));
        const float gx = d_clamp((float(px) + 0.5f) * float(gw) / float(w) - 0.5f, 0.0f, float(gw - 1));
        const float gy = d_clamp((float(py) + 0.5f) * float(gh) / float(h) - 0.5f, 0.0f, float(gh - 1));
        const int x0 = int(floorf(gx)), y0 = int(floorf(gy));
        const int x1 = min(x0 + 1, gw - 1), y1 = min(y0 + 1, gh - 1);
        const float ux = gx - float(x0), uy = gy - float(y0);
        const float n00 = hash_normal_01(grain_seed, x0, y0);
        const float n10 = hash_normal_01(grain_seed, x1, y0);
        const float n01 = hash_normal_01(grain_seed, x0, y1);
        const float n11 = hash_normal_01(grain_seed, x1, y1);
        const float noise = n00 * (1.0f - ux) * (1.0f - uy) + n10 * ux * (1.0f - uy) +
                            n01 * (1.0f - ux) * uy + n11 * ux * uy;
        for (int c = 0; c < 3; ++c)
            rgb[std::size_t(idx) * 3 + c] += noise * grain_amt * 0.045f;
    }
}

__global__ void denoise_3x3_kernel(const float* __restrict__ src, float* __restrict__ dst, int w, int h) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w * h)
        return;
    const int x = idx % w, y = idx / w;
    float low[3] = {0.0f, 0.0f, 0.0f};
    for (int dy = -1; dy <= 1; ++dy) {
        const int sy = y + dy;
        if (sy < 0 || sy >= h) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            const int sx = x + dx;
            if (sx < 0 || sx >= w) continue;
            const float* p = src + (std::size_t(sy) * w + sx) * 3;
            for (int c = 0; c < 3; ++c) low[c] += p[c];
        }
    }
    float var = 0.0f;
    for (int c = 0; c < 3; ++c) {
        low[c] *= (1.0f / 9.0f);
        const float diff = src[std::size_t(idx) * 3 + c] - low[c];
        var += diff * diff;
    }
    var *= (1.0f / 3.0f);
    const float blend = d_clamp(0.0004f / (var + 0.0004f), 0.0f, 0.7f);
    for (int c = 0; c < 3; ++c) {
        const float s = src[std::size_t(idx) * 3 + c];
        dst[std::size_t(idx) * 3 + c] = s + (low[c] - s) * blend;
    }
}

__global__ void finalize_finish_strength_kernel(const float* __restrict__ orig,
                                                const float* __restrict__ graded,
                                                float* __restrict__ out,
                                                float strength, int n3) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n3) {
        const float v = orig[i] + (graded[i] - orig[i]) * strength;
        out[i] = d_clamp(v, 0.0f, 1.0f);
    }
}

__global__ void rgb_f32_to_u8_kernel(const float* __restrict__ src,
                                     std::uint8_t* __restrict__ dst,
                                     std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v = src[i];
        dst[i] = isfinite(v) ? static_cast<std::uint8_t>(rintf(255.0f * d_clamp(v, 0.0f, 1.0f))) : 0u;
    }
}

} // namespace

struct GpuOpticsEngine::Scratch {
    ScratchBuf<float> d_params;
    ScratchBuf<float> d_dx, d_dy, d_dz, d_density, d_trans;
    ScratchBuf<int> d_face;
    ScratchBuf<float> d_bounds;
    ScratchBuf<float> d_storage;
    ScratchBuf<int> d_missing;
    ScratchBuf<float> d_tile;
    ScratchBuf<float> d_cubemap_rgba;
    ScratchBuf<float> d_raw_rgb;
    // Finishing scratch
    ScratchBuf<float> d_fin_orig, d_fin_work, d_fin_hot, d_fin_tmp;
    ScratchBuf<float> d_small_a, d_small_b, d_upsampled;
};

GpuOpticsEngine::GpuOpticsEngine() : scratch_(std::make_unique<Scratch>()) {}
GpuOpticsEngine::~GpuOpticsEngine() = default;

void GpuOpticsEngine::apply_finishing(const float* d_in_rgb,
                                      float* d_out_rgb,
                                      int width,
                                      int height,
                                      const OpticsState& optics,
                                      int frame_index) {
    const int n = width * height;
    const int n3 = n * 3;
    const unsigned blocks_n = static_cast<unsigned>((n + 255) / 256);
    const unsigned blocks_n3 = static_cast<unsigned>((n3 + 255) / 256);

    const bool bypass = optics.finish_value("bypass") != 0.0f;
    if (!optics.finishing_enabled || bypass) {
        finalize_finish_strength_kernel<<<blocks_n3, 256>>>(d_in_rgb, d_in_rgb, d_out_rgb, 0.0f, n3);
        check_cuda(cudaGetLastError(), "Bypass finishing clamp");
        return;
    }

    float* d_orig = scratch_->d_fin_orig.ensure(n3);
    float* d_work = scratch_->d_fin_work.ensure(n3);
    float* d_hot = scratch_->d_fin_hot.ensure(n3);
    float* d_tmp = scratch_->d_fin_tmp.ensure(n3);
    check_cuda(cudaMemcpy(d_orig, d_in_rgb, std::size_t(n3) * sizeof(float), cudaMemcpyDeviceToDevice),
               "Copy original RGB for finishing");

    const float gain = std::pow(2.0f, optics.exposure);
    const float threshold = optics.finish_value("threshold");
    scale_exposure_and_hot_kernel<<<blocks_n3, 256>>>(d_orig, d_work, d_hot, gain, threshold, n);
    check_cuda(cudaGetLastError(), "Exposure and highlight threshold");

    const int qual_idx = static_cast<int>(std::lround(optics.finish_value("quality")));
    const float qual_scale = (qual_idx == 0) ? 0.0625f : (qual_idx == 2 ? 0.25f : 0.125f);
    const int sw = std::max(2, static_cast<int>(std::lround(width * qual_scale)));
    const int sh = std::max(2, static_cast<int>(std::lround(height * qual_scale)));

    auto run_blur = [&](const float* d_src, float radius_param) -> float* {
        float* sa = scratch_->d_small_a.ensure(std::size_t(sw) * sh * 3);
        float* sb = scratch_->d_small_b.ensure(std::size_t(sw) * sh * 3);
        float* up = scratch_->d_upsampled.ensure(n3);
        const unsigned b_small = static_cast<unsigned>((sw * sh + 255) / 256);
        resize_rgb_bilinear_kernel<<<b_small, 256>>>(d_src, width, height, sa, sw, sh);
        const int rad = std::clamp(static_cast<int>(std::lround(radius_param * std::min(sw, sh) * 0.15f)), 1, 31);
        for (int pass = 0; pass < 2; ++pass) {
            box_blur_1d_kernel<<<b_small, 256>>>(sa, sb, sw, sh, rad, true, 0.0f);
            box_blur_1d_kernel<<<b_small, 256>>>(sb, sa, sw, sh, rad, false, 0.0f);
        }
        resize_rgb_bilinear_kernel<<<blocks_n, 256>>>(sa, sw, sh, up, width, height);
        return up;
    };

    const float bloom = optics.finish_value("bloom");
    if (bloom > 0.0f) {
        float* blurred = run_blur(d_hot, optics.finish_value("radius"));
        add_bloom_kernel<<<blocks_n3, 256>>>(d_work, blurred, bloom, n3);
    }

    const float halation = optics.finish_value("halation");
    if (halation > 0.0f) {
        float* blurred = run_blur(d_hot, optics.finish_value("halation_radius"));
        add_halation_kernel<<<blocks_n, 256>>>(d_work, blurred, d_hot, halation, n);
    }

    const float streaks = optics.finish_value("streaks");
    if (streaks > 0.0f) {
        const int half_k = std::max(1, static_cast<int>(std::lround(width * 0.12f)) / 2);
        box_blur_1d_kernel<<<blocks_n, 256>>>(d_orig, d_tmp, width, height, half_k, true,
                                              optics.finish_value("streak_threshold"));
        const bool blue = static_cast<int>(std::lround(optics.finish_value("streak_style"))) == 1;
        add_streaks_kernel<<<blocks_n, 256>>>(d_work, d_tmp, streaks, blue, n);
    }

    const float chromatic = optics.finish_value("chromatic");
    if (chromatic > 0.0f) {
        chromatic_finish_kernel<<<blocks_n, 256>>>(d_work, d_tmp, width, height, chromatic);
        std::swap(d_work, d_tmp);
    }

    const float flares = optics.finish_value("flares");
    if (flares > 0.0f) {
        flare_ghosts_kernel<<<blocks_n, 256>>>(d_orig, d_tmp, width, height,
                                               optics.finish_value("flare_threshold"));
        float* blurred = run_blur(d_tmp, optics.finish_value("flare_spread"));
        const int style = static_cast<int>(std::lround(optics.finish_value("flare_style")));
        add_flares_kernel<<<blocks_n, 256>>>(d_work, blurred, flares, style, n);
    }

    const float dust = optics.finish_value("dust");
    const float smudges = optics.finish_value("smudges");
    const float scratches = optics.finish_value("scratches");
    const float fingerprints = optics.finish_value("fingerprints");
    const float grain = optics.finish_value("grain");
    if (dust > 0.0f || smudges > 0.0f || scratches > 0.0f || fingerprints > 0.0f || grain > 0.0f) {
        const bool anim = optics.finish_value("grain_animated") != 0.0f;
        const std::uint32_t gseed = static_cast<std::uint32_t>(
            std::max(0, static_cast<int>(std::lround(optics.finish_value("grain_seed"))) + (anim ? frame_index : 0)));
        dirt_and_grain_kernel<<<blocks_n, 256>>>(
            d_work, width, height, dust, smudges, scratches, fingerprints,
            optics.finish_value("filter_scale"), optics.finish_value("filter_seed"),
            optics.finish_value("filter_clear"),
            grain, optics.finish_value("grain_size"), gseed);
    }

    if (optics.finish_value("gaussian_denoise") != 0.0f) {
        denoise_3x3_kernel<<<blocks_n, 256>>>(d_work, d_tmp, width, height);
        std::swap(d_work, d_tmp);
    }

    finalize_finish_strength_kernel<<<blocks_n3, 256>>>(
        d_orig, d_work, d_out_rgb, optics.finish_value("strength"), n3);
    check_cuda(cudaGetLastError(), "Finalize finishing pipeline");
}

LensRenderResult GpuOpticsEngine::render_frame(const RadianceCallback& radiance,
                                               const FrameState& center,
                                               int width,
                                               int height,
                                               double metres_per_unit,
                                               double sensor_width_mm,
                                               const ShutterCameraCallback& camera_at,
                                               double shutter_seconds,
                                               int shutter_samples,
                                               bool dynamic_shutter,
                                               int frame_index,
                                               bool bypass_aperture_and_blur,
                                               bool use_preview_samples,
                                               float* d_out_rgb,
                                               float* d_out_alpha,
                                               const ThinLensCallback& thin_lens) {
    const int n = width * height;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);

    // Fast pinhole bypass path (preview camera review OR optical effects disabled with 1 shutter sample)
    const bool optics_active = center.optics.enabled && !bypass_aperture_and_blur;
    const int eff_shutter_samples = bypass_aperture_and_blur ? 1 : std::max(1, shutter_samples);

    if (!optics_active && eff_shutter_samples <= 1) {
        float* d_tile = scratch_->d_tile.ensure(std::size_t(n) * 4);
        Camera cam = center.camera;
        cam.width = width;
        cam.height = height;
        const int ch = radiance(cam, center.source_time, center.wave ? &(*center.wave) : nullptr, d_tile);
        float* d_raw = scratch_->d_raw_rgb.ensure(std::size_t(n) * 3);
        strip_rgba_to_rgb_kernel<<<blocks, 256>>>(d_tile, d_raw, d_out_alpha, ch, n);
        check_cuda(cudaGetLastError(), "Pinhole strip RGBA");
        if (!bypass_aperture_and_blur && center.optics.finishing_enabled)
            apply_finishing(d_raw, d_out_rgb, width, height, center.optics, frame_index);
        else
            check_cuda(cudaMemcpy(d_out_rgb, d_raw, std::size_t(n) * 3 * sizeof(float), cudaMemcpyDeviceToDevice),
                       "Copy pinhole RGB");
        return {1.0, 1};
    }

    // Build effective 58 optical parameter array
    std::array<float, 58> lens = center.optics.values;
    if (!optics_active) {
        // Pure camera motion blur without lens character/aperture spread
        OpticsState clean;
        lens = clean.values;
        lens[P_NEUTRAL] = 1.0f;
    }
    const float eff_focal_mm = (optics_active && center.optics.overridden[P_FOCAL_MM])
        ? std::clamp(center.optics.values[P_FOCAL_MM], 4.0f, 600.0f)
        : static_cast<float>(center.focal_mm);
    lens[P_FOCAL_MM] = eff_focal_mm;
    if (!center.optics.overridden[P_SCENE_UNIT_SCALE])
        lens[P_SCENE_UNIT_SCALE] = static_cast<float>(metres_per_unit);

    double aperture_focal = lens[P_FOCAL_MM];
    double angular_density = 0.0;
    const bool is_fisheye = optics_active && (lens[P_FISHEYE] != 0.0f) && (lens[P_NEUTRAL] == 0.0f);
    if (is_fisheye) {
        const double half_angle = double(lens[P_FISHEYE_FOV]) * double(kPi) / 360.0;
        aperture_focal = sensor_width_mm * double(std::min(width, height)) / double(width) * 0.5 *
                         double(lens[P_CIRCLE_SIZE]) / half_angle;
        angular_density = double(std::min(width, height)) * 0.5 * double(lens[P_CIRCLE_SIZE]) /
                          half_angle * double(lens[P_FISHEYE_ZOOM]);
    }
    const double physical = std::max(1e-8, aperture_focal * 0.001 /
                                           (2.0 * double(lens[P_F_NUMBER]) * double(lens[P_SCENE_UNIT_SCALE])));
    const auto proposals = build_proposals(lens, physical);

    const int ap_samples = optics_active
        ? std::max(1, use_preview_samples ? center.optics.preview_samples : center.optics.samples)
        : 1;
    int total_samples = std::max(ap_samples, eff_shutter_samples);
    const bool chromatic = optics_active && (lens[P_FRINGE] > 0.0f);
    if (chromatic)
        total_samples = ((total_samples + 2) / 3) * 3;

    const auto sobol_rows = scrambled_sobol_6d(total_samples);

    struct PreparedSample {
        FrameState state;
        std::array<float, 67> params{};
        std::array<double, 2> origin{0.0, 0.0};
        double pdf = 1.0;
        int channel = 1;
        float branch_pick = 0.0f;
        float root_pick = 0.0f;
    };
    std::vector<PreparedSample> prepared(total_samples);
    std::vector<float> host_params(std::size_t(total_samples) * 67);

    for (int i = 0; i < total_samples; ++i) {
        const auto& row = sobol_rows[i];
        auto& item = prepared[i];
        item.state = (camera_at && eff_shutter_samples > 1)
            ? camera_at((row[4] - 0.5) * shutter_seconds)
            : center;
        if (!dynamic_shutter) {
            item.state.source_time = center.source_time;
            item.state.wave = center.wave;
        }
        const double ratio = 1.0;
        item.state.camera.width = width;
        item.state.camera.height = height;
        if (optics_active && center.optics.overridden[P_FOCAL_MM] && sensor_width_mm > 0.0) {
            const double fy_over_fx = (item.state.camera.fx > 1e-6f)
                ? (double(item.state.camera.fy) / double(item.state.camera.fx))
                : 1.0;
            const double override_fx = (double(eff_focal_mm) / sensor_width_mm) * double(width);
            item.state.camera.fx = static_cast<float>(override_fx);
            item.state.camera.fy = static_cast<float>(override_fx * fy_over_fx);
            item.state.focal_mm = double(eff_focal_mm);
        } else {
            item.state.camera.fx = static_cast<float>(item.state.camera.fx * ratio);
            item.state.camera.fy = static_cast<float>(item.state.camera.fy * ratio);
        }

        const double focus_val = (!center.optics.auto_focus && center.optics.overridden[P_FOCUS_M])
            ? double(lens[P_FOCUS_M])
            : item.state.focus_m;

        for (int k = 0; k < 58; ++k)
            item.params[k] = lens[k];
        item.params[58] = float(width);
        item.params[59] = float(height);
        item.params[60] = item.state.camera.fx;
        item.params[61] = item.state.camera.fy;
        item.params[62] = item.state.camera.cx;
        item.params[63] = item.state.camera.cy;
        item.params[64] = float(sensor_width_mm);
        item.params[65] = float(focus_val);
        item.params[66] = float(physical);
        std::copy(item.params.begin(), item.params.end(), host_params.begin() + std::size_t(i) * 67);

        if (ap_samples <= 1) {
            item.origin = {0.0, 0.0};
            item.pdf = 1.0 / (double(kPi) * physical * physical);
        } else {
            auto [orig, q] = importance_sample(row, proposals);
            item.origin = orig;
            item.pdf = q;
        }
        item.channel = chromatic ? (i % 3) : 1;
        item.branch_pick = float(row[3]);
        item.root_pick = float(row[5]);
    }

    // Fast exact thin-lens path for CLEAN / neutral bokeh (zero distortion/swirl/prism/chromatic/vignette):
    // skips synth_lens_and_bounds_kernel, 64-128 blocking h_bounds D2H syncs, and 15-float d_storage traffic.
    const float amount_h = std::clamp(lens[P_CHARACTER], 0.0f, 1.0f) * (1.0f - lens[P_NEUTRAL]);
    const bool is_clean_thin_lens = !is_fisheye && !chromatic && d_out_alpha == nullptr &&
        (amount_h <= 1e-6f || (
            std::fabs(lens[P_SWIRL]) <= 1e-6f &&
            std::fabs(lens[P_OVAL] - 1.0f) <= 1e-6f &&
            std::fabs(lens[P_OVAL_EDGE]) <= 1e-6f &&
            std::fabs(lens[P_BOKEH_RIM]) <= 1e-6f &&
            std::fabs(lens[P_BOKEH_SPREAD] - 1.0f) <= 1e-6f &&
            std::fabs(lens[P_FALLOFF]) <= 1e-6f &&
            std::fabs(lens[P_DISTORTION]) <= 1e-6f &&
            std::fabs(lens[P_SOFTNESS]) <= 1e-6f &&
            std::fabs(lens[P_SPHERICAL]) <= 1e-6f &&
            std::fabs(lens[P_FIELD_CURVATURE]) <= 1e-6f &&
            std::fabs(lens[P_OBSTRUCTION]) <= 1e-6f &&
            (lens[P_PRISM_MODE] < 0.5f || std::fabs(lens[P_PRISM_STRENGTH]) <= 1e-6f) &&
            (lens[P_CREATIVE_MODE] < 0.5f || std::fabs(lens[P_CREATIVE_BLUR]) <= 1e-6f) &&
            std::fabs(lens[P_SPLIT_FOCUS]) <= 1e-6f));

    if (is_clean_thin_lens) {
        float* d_raw = scratch_->d_raw_rgb.ensure(std::size_t(n) * 3);
        check_cuda(cudaMemsetAsync(d_raw, 0, std::size_t(n) * 3 * sizeof(float)), "Clear clean thin-lens accumulator");
        float* d_tile = scratch_->d_tile.ensure(std::size_t(n) * 4);

        const float blades_h = lens[P_BLADES];
        const float ap_rot_h = lens[P_APERTURE_ROTATION] * kRad;
        const float ap_round_h = lens[P_APERTURE_ROUNDNESS];
        const float apod_h = lens[P_APODIZATION];
        const float unit_scale_h = std::max(lens[P_SCENE_UNIT_SCALE], 1e-9f);
        const auto h_ss = [](float e0, float e1, float x) -> float {
            const float t = std::clamp((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };

        // Ultra-fast single-sort multi-aperture path when all samples share the same camera pose & timestamp
        if (thin_lens && eff_shutter_samples <= 1 && total_samples <= 256) {
            std::vector<ThinLensSample> batch_samples;
            batch_samples.reserve(total_samples);
            double batch_weight = 0.0;
            double max_ap_r = 0.0;
            for (int i = 0; i < total_samples; ++i) {
                const auto& item = prepared[i];
                const double ox = item.origin[0];
                const double oy = item.origin[1];
                const float bx = static_cast<float>(ox / std::max(physical, 1e-8));
                const float by = static_cast<float>(oy / std::max(physical, 1e-8));
                const float r2 = bx * bx + by * by;
                const float unit = std::sqrt(r2);
                if (unit > 1.0f)
                    continue;
                float w = 1.0f;
                if (blades_h >= 3.0f && amount_h > 0.0f) {
                    const float sector = 2.0f * kPi / blades_h;
                    float theta = std::atan2(by, bx) - ap_rot_h;
                    theta -= sector * std::floor((theta + sector * 0.5f) / sector);
                    float boundary = std::cos(kPi / blades_h) / std::cos(theta);
                    boundary = boundary * (1.0f - ap_round_h) + ap_round_h;
                    w *= 1.0f - amount_h * h_ss(boundary - 0.01f, boundary, unit);
                }
                w *= std::exp(-apod_h * amount_h * r2);
                const double sample_w = double(w) / std::max(kPi * physical * physical * item.pdf, 1e-12);
                if (sample_w <= 1e-8)
                    continue;
                batch_samples.push_back({static_cast<float>(ox), static_cast<float>(oy), static_cast<float>(sample_w)});
                batch_weight += sample_w;
                max_ap_r = std::max(max_ap_r, std::hypot(ox, oy));
            }
            if (!batch_samples.empty() && batch_weight > 0.0) {
                const float inv_w = static_cast<float>(1.0 / batch_weight);
                for (auto& s : batch_samples)
                    s.weight *= inv_w;
                const auto& ref = prepared[0];
                const double focus = std::max(double(ref.params[65]), 1e-5);
                const double focal_scene = double(ref.params[0]) * 0.001 / double(unit_scale_h);
                const double focus_ratio = std::clamp(focal_scene / focus, 0.0, 0.85);
                const double fx_eff = double(ref.state.camera.fx) / (1.0 - focus_ratio);
                const double fy_eff = double(ref.state.camera.fy) / (1.0 - focus_ratio);
                Camera base_cam = camera_from_c2w(ref.state.c2w, fx_eff, fy_eff,
                                                  double(ref.state.camera.cx), double(ref.state.camera.cy),
                                                  width, height);
                if (thin_lens(base_cam, ref.state.source_time,
                              ref.state.wave ? &(*ref.state.wave) : nullptr,
                              static_cast<float>(focus), static_cast<float>(max_ap_r),
                              batch_samples.data(), static_cast<int>(batch_samples.size()), d_raw)) {
                    apply_finishing(d_raw, d_out_rgb, width, height, center.optics, frame_index);
                    return {1.0, static_cast<int>(batch_samples.size())};
                }
            }
        }

        double total_weight = 0.0;
        int executed_samples = 0;
        for (int i = 0; i < total_samples; ++i) {
            const auto& item = prepared[i];
            const double ox = item.origin[0];
            const double oy = item.origin[1];
            const float bx = static_cast<float>(ox / std::max(physical, 1e-8));
            const float by = static_cast<float>(oy / std::max(physical, 1e-8));
            const float r2 = bx * bx + by * by;
            const float unit = std::sqrt(r2);
            if (unit > 1.0f)
                continue;
            float w = 1.0f;
            if (blades_h >= 3.0f && amount_h > 0.0f) {
                const float sector = 2.0f * kPi / blades_h;
                float theta = std::atan2(by, bx) - ap_rot_h;
                theta -= sector * std::floor((theta + sector * 0.5f) / sector);
                float boundary = std::cos(kPi / blades_h) / std::cos(theta);
                boundary = boundary * (1.0f - ap_round_h) + ap_round_h;
                w *= 1.0f - amount_h * h_ss(boundary - 0.01f, boundary, unit);
            }
            w *= std::exp(-apod_h * amount_h * r2);
            const double sample_w = double(w) / std::max(kPi * physical * physical * item.pdf, 1e-12);
            if (sample_w <= 1e-8)
                continue;

            std::array<double, 12> shifted_c2w = item.state.c2w;
            shifted_c2w[3]  += shifted_c2w[0] * ox - shifted_c2w[1] * oy;
            shifted_c2w[7]  += shifted_c2w[4] * ox - shifted_c2w[5] * oy;
            shifted_c2w[11] += shifted_c2w[8] * ox - shifted_c2w[9] * oy;

            const double focus = std::max(double(item.params[65]), 1e-5);
            const double focal_scene = double(item.params[0]) * 0.001 / double(unit_scale_h);
            const double focus_ratio = std::clamp(focal_scene / focus, 0.0, 0.85);
            const double fx_eff = double(item.state.camera.fx) / (1.0 - focus_ratio);
            const double fy_eff = double(item.state.camera.fy) / (1.0 - focus_ratio);
            const double cx_eff = double(item.state.camera.cx) + fx_eff * (ox / focus);
            const double cy_eff = double(item.state.camera.cy) - fy_eff * (oy / focus);

            Camera tile_cam = camera_from_c2w(shifted_c2w, fx_eff, fy_eff, cx_eff, cy_eff, width, height);
            const int ch = radiance(tile_cam, item.state.source_time,
                                    item.state.wave ? &(*item.state.wave) : nullptr, d_tile);
            clean_thin_lens_accum_kernel<<<blocks, 256>>>(d_tile, ch, static_cast<float>(sample_w), d_raw, n);
            check_cuda(cudaGetLastError(), "Accumulate clean thin-lens sample");
            total_weight += sample_w;
            ++executed_samples;
        }
        if (total_weight > 0.0) {
            clean_thin_lens_finalize_kernel<<<blocks, 256>>>(d_raw, static_cast<float>(1.0 / total_weight), n);
            check_cuda(cudaGetLastError(), "Finalize clean thin-lens integration");
        }
        apply_finishing(d_raw, d_out_rgb, width, height, center.optics, frame_index);
        return {1.0, std::max(1, executed_samples)};
    }

    float* d_params = scratch_->d_params.ensure(host_params.size());
    check_cuda(cudaMemcpy(d_params, host_params.data(), host_params.size() * sizeof(float), cudaMemcpyHostToDevice),
               "Upload batched lens parameters");

    float* d_dx = scratch_->d_dx.ensure(n);
    float* d_dy = scratch_->d_dy.ensure(n);
    float* d_dz = scratch_->d_dz.ensure(n);
    float* d_density = scratch_->d_density.ensure(n);
    float* d_trans = scratch_->d_trans.ensure(n);
    int* d_face = scratch_->d_face.ensure(n);
    float* d_bounds = scratch_->d_bounds.ensure(35);
    float* d_storage = scratch_->d_storage.ensure(std::size_t(n) * 15);
    int* d_missing = scratch_->d_missing.ensure(1);

    check_cuda(cudaMemset(d_storage, 0, std::size_t(n) * 15 * sizeof(float)), "Clear lens accumulator");

    std::array<float, 35> h_bounds{};
    for (int i = 0; i < total_samples; ++i) {
        const auto& item = prepared[i];
        init_ray_bounds_kernel<<<1, 32>>>(d_bounds);
        synth_lens_and_bounds_kernel<<<blocks, 256>>>(
            d_params + std::size_t(i) * 67,
            float(item.origin[0]), float(item.origin[1]),
            item.branch_pick, float(item.channel),
            float(item.pdf), item.root_pick,
            d_dx, d_dy, d_dz, d_density, d_trans, d_face, d_bounds,
            width, height);
        check_cuda(cudaMemcpy(h_bounds.data(), d_bounds, 35 * sizeof(float), cudaMemcpyDeviceToHost),
                   "Download lens ray bounds");

        // Shift camera origin by R_c2w * [ox, -oy, 0]^T
        std::array<double, 12> shifted_c2w = item.state.c2w;
        shifted_c2w[3]  += shifted_c2w[0] * item.origin[0] - shifted_c2w[1] * item.origin[1];
        shifted_c2w[7]  += shifted_c2w[4] * item.origin[0] - shifted_c2w[5] * item.origin[1];
        shifted_c2w[11] += shifted_c2w[8] * item.origin[0] - shifted_c2w[9] * item.origin[1];

        const float f_xmin = h_bounds[30], f_xmax = h_bounds[31];
        const float f_ymin = h_bounds[32], f_ymax = h_bounds[33], f_zmin = h_bounds[34];

        // Single cropped front-face fast path
        if (!is_fisheye && f_zmin > 0.0f &&
            f_xmin >= -1.0f && f_xmax <= 1.0f &&
            f_ymin >= -1.0f && f_ymax <= 1.0f) {
            const double scale = std::max(1.0, double(item.state.camera.fx));
            const double xmin = std::min(double(f_xmin) - 2.0 / scale, -2.0 / scale);
            const double ymin = std::min(double(f_ymin) - 2.0 / scale, -2.0 / scale);
            const double xmax = std::max(double(f_xmax) + 2.0 / scale, 2.0 / scale);
            const double ymax = std::max(double(f_ymax) + 2.0 / scale, 2.0 / scale);
            const int rw = std::clamp(static_cast<int>(std::ceil((xmax - xmin) * scale)), 4, 8192);
            const int rh = std::clamp(static_cast<int>(std::ceil((ymax - ymin) * scale)), 4, 8192);

            Camera tile_cam = camera_from_c2w(shifted_c2w, scale, scale,
                                              -xmin * scale, -ymin * scale, rw, rh);
            float* d_tile = scratch_->d_tile.ensure(std::size_t(rw) * rh * 4);
            const int ch = radiance(tile_cam, item.state.source_time,
                                    item.state.wave ? &(*item.state.wave) : nullptr, d_tile);
            lens_accumulate_tile_kernel<<<blocks, 256>>>(
                d_dx, d_dy, d_dz, d_density, d_trans,
                d_tile, rw, rh, ch, float(xmin), float(ymin), float(scale),
                d_storage, n, i == 0, item.channel, chromatic);
            check_cuda(cudaGetLastError(), "Accumulate front-face lens sample");
            continue;
        }

        // 6-face cropped cubemap fallback for fisheye, wide prism, or extreme wide-angle
        float* d_cube = scratch_->d_cubemap_rgba.ensure(std::size_t(n) * 4);
        const double density_scale = std::max(4.0, (angular_density > 0.0) ? angular_density : double(item.state.camera.fx));
        for (int f = 0; f < 6; ++f) {
            if (h_bounds[f * 5 + 4] <= 0.0f)
                continue;
            const double xmin = std::min(double(h_bounds[f * 5 + 0]) - 2.0 / density_scale, -2.0 / density_scale);
            const double ymin = std::min(double(h_bounds[f * 5 + 2]) - 2.0 / density_scale, -2.0 / density_scale);
            const double xmax = std::max(double(h_bounds[f * 5 + 1]) + 2.0 / density_scale, 2.0 / density_scale);
            const double ymax = std::max(double(h_bounds[f * 5 + 3]) + 2.0 / density_scale, 2.0 / density_scale);
            const int rw = std::clamp(static_cast<int>(std::ceil((xmax - xmin) * density_scale)), 4, 8192);
            const int rh = std::clamp(static_cast<int>(std::ceil((ymax - ymin) * density_scale)), 4, 8192);

            // Rotate c2w by FACES[f]: R_face = R_c2w * FACES[f]
            std::array<double, 12> face_c2w = shifted_c2w;
            const double* rf = kFaces[f];
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    face_c2w[r * 4 + c] = shifted_c2w[r * 4 + 0] * rf[0 * 3 + c] +
                                          shifted_c2w[r * 4 + 1] * rf[1 * 3 + c] +
                                          shifted_c2w[r * 4 + 2] * rf[2 * 3 + c];
                }
            }
            Camera tile_cam = camera_from_c2w(face_c2w, density_scale, density_scale,
                                              -xmin * density_scale, -ymin * density_scale, rw, rh);
            float* d_tile = scratch_->d_tile.ensure(std::size_t(rw) * rh * 4);
            const int ch = radiance(tile_cam, item.state.source_time,
                                    item.state.wave ? &(*item.state.wave) : nullptr, d_tile);
            sample_cubemap_face_kernel<<<blocks, 256>>>(
                d_dx, d_dy, d_dz, d_face, f,
                d_tile, rw, rh, ch, float(xmin), float(ymin), float(density_scale),
                d_cube, n);
        }
        lens_accumulate_rgba_kernel<<<blocks, 256>>>(
            d_cube, d_density, d_trans, d_storage, n, i == 0, item.channel, chromatic);
        check_cuda(cudaGetLastError(), "Accumulate cubemap lens sample");
    }

    check_cuda(cudaMemset(d_missing, 0, sizeof(int)), "Clear missing coverage counter");
    float* d_raw = scratch_->d_raw_rgb.ensure(std::size_t(n) * 3);
    lens_finalize_kernel<<<blocks, 256>>>(d_storage, d_raw, d_out_alpha, d_missing, n);
    check_cuda(cudaGetLastError(), "Finalize lens integration");

    int h_missing = 0;
    check_cuda(cudaMemcpy(&h_missing, d_missing, sizeof(int), cudaMemcpyDeviceToHost),
               "Download lens coverage");
    const double coverage = 1.0 - double(h_missing) / double(3 * std::max(1, n));

    apply_finishing(d_raw, d_out_rgb, width, height, center.optics, frame_index);
    return {coverage, total_samples};
}

void convert_rgb_f32_to_u8_cuda(const float* d_rgb,
                                std::uint8_t* d_bytes,
                                int width,
                                int height,
                                cudaStream_t stream) {
    const std::size_t count = std::size_t(width) * height * 3;
    if (count == 0)
        return;
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    rgb_f32_to_u8_kernel<<<blocks, 256, 0, stream>>>(d_rgb, d_bytes, count);
    check_cuda(cudaGetLastError(), "Convert float32 RGB to uint8");
}

} // namespace blitz::effects
