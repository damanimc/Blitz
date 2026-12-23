#pragma once

#include <cuda_runtime.h>

namespace blitz::raster_detail {

inline constexpr int tile = 8;
inline constexpr int bin_tile = 2*tile;
// The upper four bits mark the 8x8 quadrants touched by the sorted primitive.
inline constexpr unsigned mask_shift = 28, id_mask = (1u << mask_shift)-1;
inline constexpr float log2_low_alpha = -7.994353437f;
inline constexpr float log2_e = 1.44269504089f;

struct Projection {
    float4 center_and_conic;  // Screen x and y, then inverse covariance xx and xy.
    float4 color_and_opacity; // RGB, then log2 opacity.
    float inverse_yy, depth;
    int xmin, xmax, ymin, ymax;
    float unfiltered_determinant_ratio;
};
static_assert(sizeof(Projection) == 64, "Keep the filter term in projection padding");

struct TileSlopes {
    float x_per_y, y_per_x;

    __device__ explicit TileSlopes(const Projection& p)
        : x_per_y(-p.center_and_conic.w/p.center_and_conic.z),
          y_per_x(-p.center_and_conic.w/p.inverse_yy) {}
};

// Minimize the screen-space quadratic over the tile's pixel-center rectangle.
template<int edge = bin_tile>
__device__ bool tile_overlaps(const Projection& p, TileSlopes slopes, int x, int y) {
    const float left = x*edge+.5f-p.center_and_conic.x, right = left+edge-1;
    const float top = y*edge+.5f-p.center_and_conic.y, bottom = top+edge-1;
    if (left <= 0 && right >= 0 && top <= 0 && bottom >= 0)
        return true;
    // Minimizing out y gives a convex function of x. Its unconstrained x minimum
    // comes from the feasible y closest to zero, then we constrain x and solve y.
    const float nearest_y = fminf(bottom, fmaxf(top, 0.f));
    const float dx = fminf(right, fmaxf(left, slopes.x_per_y*nearest_y));
    const float dy = fminf(bottom, fmaxf(top, slopes.y_per_x*dx));
    const float minimum = p.center_and_conic.z*dx*dx + 2*p.center_and_conic.w*dx*dy + p.inverse_yy*dy*dy;
    return .5f*minimum <= p.color_and_opacity.w-log2_low_alpha+log2_e*1e-5f;
}

// A convex ellipse intersects a contiguous span of macro tiles per row.
// Locate its minimum in the row, then find the two boundaries with the
// same pixel-center predicate used for short or poorly conditioned spans.
template<class Visit>
__device__ void visit_macro_spans(const Projection& p, bool full_rectangle, Visit visit) {
    if (full_rectangle) {
        for (int y = p.ymin; y < p.ymax; ++y)
            visit(y,p.xmin,p.xmax);
        return;
    }
    const TileSlopes slopes(p);
    const float correlation_sq = slopes.x_per_y*slopes.y_per_x;
    if (p.xmax-p.xmin < 10 || !(correlation_sq < .95f) ||
        fabsf(p.center_and_conic.x) > 32768.f || fabsf(p.center_and_conic.y) > 32768.f) {
        for (int y = p.ymin; y < p.ymax; ++y)
            for (int x = p.xmin; x < p.xmax; ++x)
                if (tile_overlaps(p,slopes,x,y))
                    visit(y,x,x+1);
        return;
    }
    for (int y = p.ymin; y < p.ymax; ++y) {
        const float top = y*bin_tile+.5f-p.center_and_conic.y;
        const float nearest_y = fminf(top+bin_tile-1,fmaxf(top,0.f));
        const float center_x = fmaf(slopes.x_per_y,nearest_y,p.center_and_conic.x);
        const int middle = __float2int_rd(fminf(float(p.xmax-1), fmaxf(float(p.xmin),center_x/bin_tile)));
        int inside = middle;
        if (!tile_overlaps(p,slopes,inside,y)) {
            // The optimum can fall between the pixel-center bounds of two tiles.
            inside += center_x < middle*bin_tile+.5f ? -1 : 1;
            if (inside < p.xmin || inside >= p.xmax || !tile_overlaps(p,slopes,inside,y))
                continue;
        }
        int left = p.xmin, right = p.xmax;
        if (!tile_overlaps(p,slopes,left,y)) {
            int hi = inside;
            while (left+1 < hi) {
                const int mid = (left+hi)/2;
                if (tile_overlaps(p,slopes,mid,y)) hi = mid;
                else left = mid;
            }
            left = hi;
        }
        if (!tile_overlaps(p,slopes,right-1,y)) {
            int lo = inside;
            while (lo+1 < right) {
                const int mid = (lo+right)/2;
                if (tile_overlaps(p,slopes,mid,y)) lo = mid;
                else right = mid;
            }
        }
        visit(y,left,right);
    }
}

}
