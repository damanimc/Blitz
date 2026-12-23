#pragma once

#include "cuda/tile_culling.cuh"

namespace blitz::raster_detail {

// Count the 32x32 tiles overlapping each splat's ellipse (exact ellipse-box test
// using tile_overlaps<2*bin_tile>, matching the 16x16 fine-bin predicate).
__device__ unsigned wide_bin_count(const Projection& p) {
    const int wx0 = p.xmin / 2, wx1 = (p.xmax + 1) / 2;
    const int wy0 = p.ymin / 2, wy1 = (p.ymax + 1) / 2;
    const int rect = (wx1 - wx0) * (wy1 - wy0);
    if (rect <= 2)
        return unsigned(rect);
    const TileSlopes slopes(p);
    unsigned count = 0;
    for (int y = wy0; y < wy1; ++y)
        for (int x = wx0; x < wx1; ++x)
            count += tile_overlaps<2 * bin_tile>(p, slopes, x, y);
    return count;
}

template<class Key>
__global__ void emit_wide_bins(int rows, int tiles_x, const Projection* projected,
                               const unsigned long long* offsets, Key* keys,
                               unsigned* ids, unsigned depth_base, int depth_bits, int depth_shift) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= rows || offsets[row] == offsets[row+1])
        return;
    const auto& p = projected[row];
    auto index = offsets[row];
    const auto depth = (__float_as_uint(p.depth)-depth_base) >> depth_shift;
    const int wx0 = p.xmin / 2, wx1 = (p.xmax + 1) / 2;
    const int wy0 = p.ymin / 2, wy1 = (p.ymax + 1) / 2;
    const int rect = (wx1 - wx0) * (wy1 - wy0);
    if (rect <= 2) {
        for (int y = wy0; y < wy1; ++y) {
            for (int x = wx0; x < wx1; ++x) {
                keys[index] = (Key(y*tiles_x+x) << depth_bits) | depth;
                ids[index++] = row;
            }
        }
    } else {
        const TileSlopes slopes(p);
        for (int y = wy0; y < wy1; ++y) {
            for (int x = wx0; x < wx1; ++x) {
                if (tile_overlaps<2 * bin_tile>(p, slopes, x, y)) {
                    keys[index] = (Key(y*tiles_x+x) << depth_bits) | depth;
                    ids[index++] = row;
                }
            }
        }
    }
}

__device__ unsigned wide_fine_mask(const Projection& p, TileSlopes slopes, int x, int y) {
    if (x < p.xmin || x >= p.xmax || y < p.ymin || y >= p.ymax || !tile_overlaps(p,slopes,x,y))
        return 0;
    unsigned mask = 0x10;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub)
        mask |= unsigned(tile_overlaps<tile>(p,slopes,2*x+(sub&1),2*y+(sub>>1))) << sub;
    return mask;
}

// Cache the four fine-bin masks for each wide intersection. The high nibble
// bit distinguishes a covered fine bin whose four pixel tiles all miss.
__global__ void count_wide_quadrants(const Projection* projected, const unsigned* wide_ids,
                                     const uint2* wide_ranges, unsigned* fine_counts,
                                     unsigned* quadrant_masks, int tiles_x, int tiles_y) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int x0 = 2*blockIdx.x, y0 = 2*blockIdx.y;
    const auto range = wide_ranges[blockIdx.y*gridDim.x+blockIdx.x];
    unsigned counts[4]{};
    for (unsigned index = range.x+threadIdx.x; index < range.y; index += blockDim.x) {
        const auto p = projected[wide_ids[index]];
        const TileSlopes slopes(p);
        unsigned packed = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int x = x0+(q&1), y = y0+(q>>1);
            const auto mask = wide_fine_mask(p,slopes,x,y);
            packed |= mask << (8*q);
            counts[q] += mask != 0;
        }
        quadrant_masks[index] = packed;
    }
    __shared__ unsigned partial[4][4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        unsigned count = counts[q];
        for (int distance = 16; distance; distance >>= 1)
            count += __shfl_down_sync(0xffffffffu,count,distance);
        if (!lane)
            partial[q][warp] = count;
    }
    __syncthreads();
    const int q = threadIdx.x;
    if (q < 4) {
        const int x = x0+(q&1), y = y0+(q>>1);
        if (x < tiles_x && y < tiles_y)
            fine_counts[y*tiles_x+x] = partial[q][0]+partial[q][1]+partial[q][2]+partial[q][3];
    }
}

// Mask addresses follow coarse-bin order and then quadrant order, matching
// the order of reserved slices even when a right or bottom quadrant is absent.
__device__ unsigned wide_fine_index(unsigned x, unsigned y, unsigned fine_tiles_x) {
    return 4*((y/2)*((fine_tiles_x+1)/2)+x/2)+2*(y&1)+(x&1);
}

// Reserve one coarse-list-length slice per quadrant. Each warp emits its
// sorted subsequence directly, independent of the size of the other slices.
__global__ void expand_wide_bins_direct(const Projection* projected, const unsigned* wide_ids,
                                        const uint2* wide_ranges, uint2* ranges, unsigned* ids,
                                        int tiles_x, int tiles_y) {
    const int lane = threadIdx.x % 32, quadrant = threadIdx.x / 32;
    const int x = 2*blockIdx.x+(quadrant&1), y = 2*blockIdx.y+(quadrant>>1);
    if (x >= tiles_x || y >= tiles_y)
        return;
    const auto range = wide_ranges[blockIdx.y*gridDim.x+blockIdx.x];
    const unsigned begin = 4*range.x+quadrant*(range.y-range.x);
    unsigned cursor = begin;
    for (unsigned first = range.x; first < range.y; first += 32) {
        const unsigned index = first+lane;
        unsigned row = 0, mask = 0;
        if (index < range.y) {
            row = wide_ids[index];
            const auto p = projected[row];
            mask = wide_fine_mask(p,TileSlopes(p),x,y);
        }
        const unsigned lanes = __ballot_sync(0xffffffffu,mask != 0);
        if (mask)
            ids[cursor+__popc(lanes & ((1u << lane)-1))] = ((mask & 15u) << mask_shift) | row;
        cursor += __popc(lanes);
    }
    if (!lane)
        ranges[y*tiles_x+x] = make_uint2(begin,cursor);
}

__global__ void expand_wide_bins(const unsigned* wide_ids, const uint2* wide_ranges,
                                 const unsigned* fine_counts, const unsigned* quadrant_masks,
                                 uint2* ranges, unsigned* ids, int tiles_x, int tiles_y) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned lower_lanes = (1u << lane)-1;
    const int x0 = 2*blockIdx.x, y0 = 2*blockIdx.y;
    const auto range = wide_ranges[blockIdx.y*gridDim.x+blockIdx.x];
    unsigned cursors[4]{};
    int bins[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int x = x0+(q&1), y = y0+(q>>1);
        bins[q] = x < tiles_x && y < tiles_y ? y*tiles_x+x : -1;
        if (bins[q] >= 0)
            cursors[q] = fine_counts[bins[q]];
    }
    __shared__ unsigned totals[4][4];
    for (unsigned start = range.x; start < range.y; start += blockDim.x) {
        const unsigned index = start+threadIdx.x;
        const unsigned packed = index < range.y ? quadrant_masks[index] : 0;
        const unsigned row = index < range.y ? wide_ids[index] : 0;
        unsigned ballots[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            ballots[q] = __ballot_sync(0xffffffffu,packed & (0x10u << (8*q)));
            if (!lane)
                totals[q][warp] = __popc(ballots[q]);
        }
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (ballots[q] & (1u << lane)) {
                unsigned prefix = __popc(ballots[q] & lower_lanes);
                for (int previous = 0; previous < warp; ++previous)
                    prefix += totals[q][previous];
                ids[cursors[q]+prefix] = (((packed >> (8*q)) & 15u) << mask_shift) | row;
            }
            cursors[q] += totals[q][0]+totals[q][1]+totals[q][2]+totals[q][3];
        }
        __syncthreads();
    }
    if (!threadIdx.x) {
        #pragma unroll
        for (int q = 0; q < 4; ++q)
            if (bins[q] >= 0)
                ranges[bins[q]] = make_uint2(fine_counts[bins[q]],cursors[q]);
    }
}

}
