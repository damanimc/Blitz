"""Studio's clip-long static run clustering and depth validation."""

import numpy as np
from scipy.spatial import cKDTree

from trajectory_init import Trajectories

try:
    from numba import njit as _njit
    from trajectory_init import _build_cell_hash_numba
except ImportError:
    _njit = None
    _build_cell_hash_numba = None


if _njit is not None:
    @_njit(cache=True)
    def _cluster_grid_numba(xyz, xyz_sorted, rgb, seed_order, ht_keys, ht_starts, ht_ends, mask, sorted_idx,
                            inv_r, r2, tolerance):
        n = len(xyz)
        groups = np.full(n, -1, np.int32)
        cluster = 0
        cand_cap = 256
        cands = np.empty(cand_cap, np.int64)
        dists = np.empty(cand_cap, np.float32)
        c1 = np.uint64(0x9E3779B97F4A7C15)
        c2 = np.uint64(0xBF58476D1CE4E5B9)
        umask = np.uint64(mask)

        for seed in seed_order:
            if groups[seed] >= 0:
                continue
            sx, sy, sz = xyz[seed, 0], xyz[seed, 1], xyz[seed, 2]
            cx = np.int64(np.floor(sx * inv_r)) + (1 << 20)
            cy = np.int64(np.floor(sy * inv_r)) + (1 << 20)
            cz = np.int64(np.floor(sz * inv_r)) + (1 << 20)
            count = 0
            for dx in (-1, 0, 1):
                nx = cx + dx
                if nx < 0 or nx >= (1 << 21):
                    continue
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= (1 << 21):
                        continue
                    base = (nx << 42) | (ny << 21)
                    for dz in (-1, 0, 1):
                        nz = cz + dz
                        if nz < 0 or nz >= (1 << 21):
                            continue
                        key = base | nz
                        h = np.uint64(key) * c1
                        h = h ^ (h >> np.uint64(30))
                        h = h * c2
                        h = h ^ (h >> np.uint64(27))
                        slot = np.int64(h & umask)
                        while True:
                            hk = ht_keys[slot]
                            if hk == -1:
                                break
                            if hk == key:
                                for p in range(ht_starts[slot], ht_ends[slot]):
                                    idx = sorted_idx[p]
                                    if groups[idx] >= 0:
                                        continue
                                    ddx = xyz_sorted[p, 0] - sx
                                    ddy = xyz_sorted[p, 1] - sy
                                    ddz = xyz_sorted[p, 2] - sz
                                    d2 = ddx * ddx + ddy * ddy + ddz * ddz
                                    if ((np.float64(xyz_sorted[p,0])-sx)**2 + (np.float64(xyz_sorted[p,1])-sy)**2
                                            + (np.float64(xyz_sorted[p,2])-sz)**2 <= r2):
                                        if count >= cand_cap:
                                            new_cap = cand_cap * 2
                                            nc = np.empty(new_cap, np.int64)
                                            nd = np.empty(new_cap, np.float32)
                                            nc[:count] = cands[:count]
                                            nd[:count] = dists[:count]
                                            cands, dists, cand_cap = nc, nd, new_cap
                                        cands[count] = idx
                                        dists[count] = d2
                                        count += 1
                                break
                            slot = (slot + 1) & mask
            nearest = np.argsort(dists[:count], kind="mergesort")
            lr, lg, lb = rgb[seed, 0], rgb[seed, 1], rgb[seed, 2]
            hr, hg, hb = lr, lg, lb
            for i in range(count):
                idx = cands[nearest[i]]
                r, g, b = rgb[idx, 0], rgb[idx, 1], rgb[idx, 2]
                nlr = r if r < lr else lr
                nlg = g if g < lg else lg
                nlb = b if b < lb else lb
                nhr = r if r > hr else hr
                nhg = g if g > hg else hg
                nhb = b if b > hb else hb
                if (nhr - nlr <= tolerance) and (nhg - nlg <= tolerance) and (nhb - nlb <= tolerance):
                    groups[idx] = cluster
                    lr, lg, lb = nlr, nlg, nlb
                    hr, hg, hb = nhr, nhg, nhb
            cluster += 1
        return groups, cluster


def _cluster_static(xyz, rgb, radius, tolerance, weights):
    seed_order = np.argsort(-weights, kind="stable")
    if _njit is not None:
        cells = np.floor(xyz.astype(np.float64) / radius).astype(np.int64) + (1 << 20)
        if np.all((cells >= 0) & (cells < (1 << 21))):
            keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
            order = np.argsort(keys, kind="stable")
            sorted_keys = keys[order]
            change = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
            starts = np.r_[0, change].astype(np.int64)
            ends = np.r_[change, len(order)].astype(np.int64)
            unique_keys = sorted_keys[starts]
            ht_keys, ht_starts, ht_ends, mask = _build_cell_hash_numba(unique_keys, starts, ends)
            xyz_c = np.ascontiguousarray(xyz, np.float32)
            xyz_sorted = np.ascontiguousarray(xyz_c[order], np.float32)
            return _cluster_grid_numba(
                xyz_c, xyz_sorted,
                np.ascontiguousarray(rgb, np.float32), seed_order,
                ht_keys, ht_starts, ht_ends, mask, order.astype(np.int64),
                float(1.0 / radius), float(radius * radius), float(tolerance))
    tree = cKDTree(xyz)
    groups = np.full(len(xyz), -1, np.int32)
    cluster = 0
    for seed in seed_order:
        if groups[seed] >= 0:
            continue
        neighbors = np.asarray(tree.query_ball_point(xyz[seed], radius), dtype=np.intp)
        neighbors = neighbors[groups[neighbors] < 0]
        distance = np.sum((xyz[neighbors] - xyz[seed]) ** 2, axis=1)
        neighbors = neighbors[np.argsort(distance, kind="stable")]
        low = high = rgb[seed].copy()
        for index in neighbors:
            new_low = np.minimum(low, rgb[index])
            new_high = np.maximum(high, rgb[index])
            if np.max(new_high - new_low) <= tolerance:
                groups[index] = cluster
                low, high = new_low, new_high
        cluster += 1
    return groups, cluster


def merge_clip_static(cloud, stamps, voxel, empty_vote=None, tolerance=15/255,
                      static_voxel_scale=1., radius_multiplier=2.25):
    """Merge similar full-clip stationary seeds; restore contradicted clusters."""
    stamps = np.asarray(stamps,dtype=np.float64)
    if len(stamps) < 2 or len(cloud.xyz) == 0:
        return cloud,dict(candidates=0,clusters=0,rejected=0)
    step = float(np.median(np.diff(stamps)))
    full_width = .5/np.sqrt(-2*np.log(.99))
    static = (cloud.stationary & (cloud.duration >= full_width*.95)
              & (np.linalg.norm(cloud.velocity*step,axis=1) < .4*voxel))
    source = np.flatnonzero(static)
    if len(source) < 2:
        return cloud,dict(candidates=len(source),clusters=len(source),rejected=0)
    xyz = cloud.xyz[source]
    rgb = cloud.rgb[source]
    radius = max(radius_multiplier*voxel,.85*voxel*static_voxel_scale)
    weights = cloud.observations[source].astype(np.float64)
    groups, cluster = _cluster_static(xyz, rgb, radius, tolerance, weights)
    size = np.bincount(groups,weights=weights,minlength=cluster)
    merged_xyz = np.column_stack([
        np.bincount(groups,weights=xyz[:,axis]*weights,minlength=cluster)/size
        for axis in range(3)]).astype(np.float32)
    linear = np.where(rgb <= .04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    merged_linear = np.column_stack([
        np.bincount(groups,weights=linear[:,axis]*weights,minlength=cluster)/size
        for axis in range(3)])
    merged_rgb = np.where(merged_linear <= .0031308,12.92*merged_linear,
                          1.055*np.maximum(merged_linear,0)**(1/2.4)-.055).astype(np.float32)
    accepted = np.ones(cluster,bool)
    if empty_vote is not None:
        velocity = np.zeros_like(merged_xyz)
        for frame,stamp in enumerate(stamps):
            active = np.flatnonzero(accepted)
            if not len(active):
                break
            accepted[active[empty_vote(frame,merged_xyz[active],velocity[active],stamp)]] = False
    kept = np.r_[np.flatnonzero(~static),source[~accepted[groups]]]
    selected = np.flatnonzero(accepted)
    midpoint = float((stamps[0]+stamps[-1])*.5)
    additions = Trajectories(merged_xyz[selected],merged_rgb[selected],
                             np.zeros((len(selected),3),np.float32),
                             np.full(len(selected),midpoint,np.float32),
                             np.full(len(selected),full_width,np.float32),size[selected].astype(np.int32))
    orig_count = len(cloud.xyz)
    merged_fields = []
    for name in Trajectories.__dataclass_fields__:
        arr = np.concatenate((getattr(cloud, name)[kept], getattr(additions, name)))
        merged_fields.append(arr)
        setattr(cloud, name, None)
        setattr(additions, name, None)
    result = Trajectories(*merged_fields)
    return result,dict(candidates=len(source),clusters=cluster,rejected=int((~accepted).sum()),
                       removed=orig_count-len(result.xyz))
