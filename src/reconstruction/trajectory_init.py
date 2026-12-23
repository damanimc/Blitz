"""Build temporal seed runs and correct their velocities from visible track owners."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from depth_output import depth_edge_mask
from knn_after import attach_frame, correct_owner_velocity


_VOTE_COUNTS = np.array([bin(bits).count("1") for bits in range(256)],dtype=np.uint8)


@dataclass(frozen=True)
class InitSettings:
    matching: str = "radius"
    matching_radius: float = 2.25
    color_tolerance: float = 15/255
    static_merge: bool = True
    static_radius: float = 2.25
    static_color_tolerance: float = 15/255
    empty_votes: int = 2
    empty_relative: float = .02
    empty_voxels: float = 2.25
    empty_edge: float = .05
    pixel_motion_threshold: float = .75
    min_moving_frames: int = 3

    def __post_init__(self):
        if not (self.matching in ("voxel","radius","screen") and 0 < self.matching_radius <= 20 and 0 < self.static_radius <= 20
                and 0 <= self.color_tolerance <= 1 and 0 <= self.static_color_tolerance <= 1
                and 1 <= self.empty_votes <= 32 and isinstance(self.empty_votes, int)
                and 0 <= self.empty_relative <= 1 and 0 <= self.empty_voxels <= 20 and 0 <= self.empty_edge <= 1
                and 0 < self.pixel_motion_threshold <= 20 and 1 <= self.min_moving_frames <= 100
                and isinstance(self.min_moving_frames, int)
                and isinstance(self.static_merge, bool)):
            raise ValueError("Invalid initialization matching or occupancy setting")


def frontmost_owners(keys, depth, pixels):
    """Return the nearest row per occupied pixel, breaking equal depths by row order."""
    if pixels > 4*len(keys):
        order = np.lexsort((depth,keys))
        _, first = np.unique(keys[order],return_index=True)
        return order[first]
    nearest = np.full(pixels,np.inf,dtype=depth.dtype)
    np.minimum.at(nearest,keys,depth)
    front = np.flatnonzero(depth == nearest[keys])
    first = np.full(pixels,len(keys),dtype=np.intp)
    np.minimum.at(first,keys[front],front)
    return first[first < len(keys)]


def raster_pixels(uv, width, height):
    """Gather valid pixel coordinates from the solver's half-integer grid."""
    u,v = uv.T
    ids = np.flatnonzero((u >= 0) & (u < width) & (v >= 0) & (v < height))
    return ids,u[ids].astype(np.intp),v[ids].astype(np.intp)


def project_tracks(xyz, velocity, pose, offset, k, pixel_dtype):
    points = xyz + np.float32(offset)*velocity
    camera = points @ pose[:,:3].astype(np.float32).T + pose[:,3].astype(np.float32)
    depth = camera[:,2]
    projected = np.full((len(xyz),2),np.nan,dtype=pixel_dtype)
    valid = np.isfinite(depth) & (depth > 0)
    projected[valid] = camera[valid,:2]/depth[valid,None]*k[(0,1),(0,1)] + k[:2,2]
    return projected,depth


def cross_view_votes(xyz, uv, velocity, images, poses, phase, masks, intrinsics, grid):
    """Test fitted tracks against depth measured independently in each camera."""
    import cv2

    contradictions = []
    kernel = np.ones((3,3),np.uint8)
    for camera, (image,pose,mask,k) in enumerate(zip(images,poses,masks,intrinsics)):
        input_height,input_width = image.shape[:2]
        width,height = grid or (input_width,input_height)
        width,height = min(width,input_width),min(height,input_height)
        scale = np.array([width/input_width,height/input_height],dtype=np.float32)
        projected,depth = project_tracks(xyz,velocity,pose,phase[camera],k,uv.dtype)
        # Only actual correspondences may provide evidence. Reprojecting all
        # fitted tracks would let a stray point hide behind its own raster depth.
        ids,x,y = raster_pixels(uv[:,camera],input_width,input_height)
        valid = np.isfinite(depth[ids]) & (depth[ids] > 0)
        if mask is not None:
            valid &= mask[y,x]
        ids = ids[valid]
        # Compare at the sampling density of the correspondence map.
        # A full image-resolution 3x3 stencil treats sparse match samples as holes.
        local,x,y = raster_pixels(uv[ids,camera]*scale,width,height)
        ids = ids[local]
        measured = np.full((height,width),np.inf,dtype=np.float32)
        np.minimum.at(measured,(y,x),depth[ids])
        measured[~np.isfinite(measured)] = 0.
        spread = cv2.dilate(measured,kernel)-cv2.erode(measured,kernel)
        stable = (measured > 0.) & (spread < .05*measured)
        ids,x,y = raster_pixels(projected*scale,width,height)
        reliable = (x > 0) & (x+1 < width) & (y > 0) & (y+1 < height) & stable[y,x]
        target = measured[y,x]
        vote = np.zeros(len(xyz),dtype=bool)
        vote[ids] = reliable & (target-depth[ids] > .02*target)
        contradictions.append(vote)
    return contradictions,np.sum(contradictions,axis=0,dtype=np.uint8)


@dataclass
class OwnerFrame:
    time: float
    xyz: np.ndarray
    rgb: np.ndarray
    velocity: np.ndarray
    exposure_times: np.ndarray | None = None

    visible_candidates: int = 0
    single_view_candidates: int = 0
    single_view_retained: int = 0
    depth_edge_observations_rejected: int = 0
    owned_pixels: int = 0
    raster_pixels: int = 0
    cross_view_observations_rejected: int = 0
    support: np.ndarray | None = None
    error: np.ndarray | None = None
    motion_known: np.ndarray | None = None
    camera: np.ndarray | None = None

    def with_camera_observations(self, timed, calibrations, times):
        """Recover per-camera colour samples for verified owners in a timed reconstruction."""
        import torch
        _, width, height, views, tracks, degree, camera, gx, gy, rgb = timed
        if not len(self.xyz) or not len(tracks):
            return self
        device = "cuda" if torch.cuda.is_available() else "cpu"
        def tensor(array):
            return torch.as_tensor(array, device=device)
        xyz, vel, tracked = tensor(self.xyz), tensor(self.velocity), tensor(tracks)
        def keys(points):
            bits = points.contiguous().view(torch.int32).long()
            return bits[:, 0]*73856093 ^ bits[:, 1]*19349663 ^ bits[:, 2]*83492791
        # The archive stores exact float32 coordinates. Verify all three coordinates after hashing.
        ordered, order = keys(xyz).sort(stable=True)
        query = keys(tracked)
        lo = torch.searchsorted(ordered, query)
        hi = torch.searchsorted(ordered, query, right=True)
        owner = order[lo.clamp_max(len(order)-1)]
        match = (hi-lo == 1) & (tracked == xyz[owner]).all(1)
        source = torch.repeat_interleave(torch.arange(len(tracked), device=device), tensor(degree).long(),
                                         output_size=len(camera))
        keep = match[source]
        source = owner[source[keep]]
        if not len(source):
            return self
        cam = tensor(camera).long()[keep]
        if gx.dtype == np.uint16 and gy.dtype == np.uint16:
            gy_t = (torch.as_tensor(np.ascontiguousarray(gy).view(np.int16), device=device).to(torch.int64) & 0xFFFF)[keep]
            gx_t = (torch.as_tensor(np.ascontiguousarray(gx).view(np.int16), device=device).to(torch.int64) & 0xFFFF)[keep]
        else:
            gy_t = tensor(gy.astype(np.int32))[keep].long()
            gx_t = tensor(gx.astype(np.int32))[keep].long()
        pixel = (cam * height + gy_t) * width + gx_t
        zrow = tensor(np.asarray([calibrations[v][12:16] for v in views], np.float32))
        dt = tensor(np.asarray([times[v] - self.time for v in views], np.float32))
        z = ((xyz[source] + vel[source] * dt[cam, None]) * zrow[cam, :3]).sum(1) + zrow[cam, 3]
        # Keep the nearest observation per camera pixel, with observation order breaking depth ties.
        valid = torch.isfinite(z) & (z > 0)
        valid_idx = torch.nonzero(valid).flatten()
        total_pixels = len(views) * height * width
        if valid_idx.numel() == 0:
            take = valid_idx
        elif total_pixels <= 32_000_000 and len(z) < (1 << 31):
            z_bits = z[valid_idx].contiguous().view(torch.int32).to(torch.int64)
            packed = (z_bits << 32) | valid_idx
            max_i64 = torch.iinfo(torch.int64).max
            best = torch.full((total_pixels,), max_i64, device=device, dtype=torch.int64)
            best.scatter_reduce_(0, pixel[valid_idx], packed, reduce="amin", include_self=True)
            winners = best[best < max_i64]
            take = winners & 0xFFFFFFFF
        else:
            order = torch.argsort(z[valid_idx], stable=True)
            order = order[torch.argsort(pixel[valid_idx][order], stable=True)]
            pix = pixel[valid_idx][order]
            first = torch.ones_like(pix, dtype=torch.bool)
            first[1:] = pix[1:] != pix[:-1]
            take = valid_idx[order[first]]
        sample = source[take]
        missing = torch.ones(len(xyz), device=device, dtype=torch.bool)
        missing[sample] = False
        row = torch.cat((sample, torch.nonzero(missing).flatten()))
        cam_dtype = torch.uint8 if len(views) < 255 else torch.int32
        camera_ids = torch.cat((cam[take].to(cam_dtype), torch.full((len(row) - len(sample),), len(views), device=device, dtype=cam_dtype)))
        colors = torch.cat((tensor(rgb)[keep][take].float() / 255, tensor(self.rgb)[missing]))
        out_xyz = xyz.index_select(0, row).cpu().numpy()
        out_vel = vel.index_select(0, row).cpu().numpy()
        ids = row.cpu().numpy() if (self.motion_known is not None or self.exposure_times is not None) else None
        return replace(self, xyz=out_xyz, velocity=out_vel, rgb=colors.cpu().numpy(),
                       camera=camera_ids.cpu().numpy(),
                       motion_known=None if self.motion_known is None else self.motion_known[ids],
                       exposure_times=None if self.exposure_times is None else self.exposure_times[ids])

    @classmethod
    def from_tracks(cls, stamp, xyz, uv, velocity, images, poses, phase, masks, track_exposure=False,
                    *, budget=None, error=None, depth_edge_relative=0., intrinsics=None, track_rgb=None,
                    on_depth=None, cross_view_intrinsics=None, cross_view_grid=None, cross_view_mask=None):
        rejected = cross_rejected = 0
        if cross_view_mask is None and cross_view_intrinsics is not None and len(images) >= 3:
            contradictions,_ = cross_view_votes(
                xyz,uv,velocity,images,poses,phase,masks,cross_view_intrinsics,cross_view_grid)
            cross_view_mask = np.zeros(len(xyz),dtype=np.uint8)
            for camera, contradicts in enumerate(contradictions):
                cross_view_mask[contradicts] |= 1 << camera
        if cross_view_mask is not None:
            votes = _VOTE_COUNTS[cross_view_mask]
        total = np.zeros(len(xyz), dtype=np.int32)
        color = np.zeros_like(xyz)
        color_count = np.zeros_like(total)
        raster_size = 0
        exposure = np.zeros(len(xyz),dtype=np.float64) if track_exposure else None
        for camera, (image, pose, mask) in enumerate(zip(images, poses, masks)):
            height, width = image.shape[:2]
            raster_size += height*width if mask is None else np.count_nonzero(mask)
            measurements = uv[:,camera]
            if intrinsics is None:
                projected = measurements
                depth = None
            else:
                projected,depth = project_tracks(xyz,velocity,pose,phase[camera],intrinsics[camera],uv.dtype)
            ids,x,y = raster_pixels(projected,width,height)
            depth = ((xyz[ids] + phase[camera]*velocity[ids]) @ pose[2,:3] + pose[2,3]
                     if depth is None else depth[ids])
            valid = np.isfinite(depth) & (depth > 0)
            if mask is not None:
                if mask.shape != (height,width):
                    raise ValueError("6DoF owner mask must match the prepared image grid")
                valid &= mask[y, x]
            if cross_view_mask is not None:
                # A measured sample needs two contradictions from other cameras.
                # A projected sample without a measurement cannot vote for itself.
                own = (cross_view_mask[ids] & (1 << camera)) != 0
                if intrinsics is not None:
                    measured_ids,mx,my = raster_pixels(measurements[ids],width,height)
                    if mask is not None:
                        measured_ids = measured_ids[mask[my,mx]]
                    own_measured = np.zeros(len(ids),dtype=bool)
                    own_measured[measured_ids] = True
                    own &= own_measured
                cross = votes[ids]-own >= 2
                cross_rejected += int(np.count_nonzero(valid & cross))
                valid &= ~cross
            ids, x, y, depth = ids[valid], x[valid], y[valid], depth[valid]
            key = y*width + x
            owners = frontmost_owners(key,depth,height*width)
            if on_depth is not None:
                on_depth(camera,width,height,x[owners],y[owners],depth[owners])
            if depth_edge_relative and len(owners):
                depth_map = np.zeros((height,width),dtype=np.float32)
                pixels = y[owners],x[owners]
                depth_map[pixels] = depth[owners]
                edges = depth_edge_mask(depth_map,depth_edge_relative,pixels)
                rejected += int(edges.sum())
                owners = owners[~edges]
            rows = ids[owners]
            total[rows] += 1
            if exposure is not None:
                exposure[rows] += phase[camera]
            if intrinsics is None:
                color[rows] += image[y[owners],x[owners]] / 255.
                color_count[rows] += 1
            else:
                # A projected owner can be visible in an unmeasured view. Only measured pixels supply color.
                measured,mx,my = raster_pixels(measurements[rows],width,height)
                color_rows = rows[measured]
                if mask is not None:
                    valid_color = mask[my,mx]
                    color_rows,mx,my = color_rows[valid_color],mx[valid_color],my[valid_color]
                color[color_rows] += image[my,mx] / 255.
                color_count[color_rows] += 1
        return cls.from_counts(stamp,xyz,velocity,total,color,color_count,exposure,raster_size,
                               track_rgb,budget,error,rejected,cross_rejected)

    @classmethod
    def from_counts(cls, stamp, xyz, velocity, total, color, color_count, exposure, raster_size,
                    track_rgb, budget, error, rejected=0, cross_rejected=0):
        visible = np.flatnonzero(total)
        candidates = len(visible)
        single_before = int((total[visible] == 1).sum())
        if budget is not None and candidates > budget:
            if error is None:
                visible = visible[np.linspace(0,candidates-1,budget,dtype=np.intp)]
            else:
                # Candidates arrive in spatial voxel order. Retain one supported observation per interval.
                interval = np.arange(candidates,dtype=np.int64)*budget//candidates
                residual = np.where(np.isfinite(error[visible]),error[visible],np.inf)
                ranked = np.lexsort((residual,-total[visible],interval))
                _, first = np.unique(interval[ranked],return_index=True)
                visible = visible[ranked[first]]
        timestamps = stamp+exposure[visible]/total[visible] if exposure is not None else None
        rgb = color[visible]/np.maximum(color_count[visible,None],1)
        if track_rgb is not None:
            fallback = color_count[visible] == 0
            rgb[fallback] = track_rgb[visible[fallback]] / 255.
        return cls(stamp,xyz[visible],rgb,velocity[visible],timestamps,
                   candidates,single_before,int((total[visible] == 1).sum()),rejected,
                   int(total.sum()),raster_size,cross_rejected,
                   total[visible],None if error is None else error[visible])


@dataclass
class Trajectories:
    xyz: np.ndarray
    rgb: np.ndarray
    velocity: np.ndarray
    time: np.ndarray
    duration: np.ndarray
    observations: np.ndarray | None = None
    stationary: np.ndarray | None = None

    def __post_init__(self):
        if self.stationary is None:
            self.stationary = np.ones(len(self.time), bool)
        if self.observations is None:
            self.observations = np.ones(len(self.time), np.int32)


def estimate_voxel(frames, samples_per_frame=4096):
    parts = [row.xyz[::max(1,len(row.xyz)//samples_per_frame)].copy() for row in frames if len(row.xyz)]
    if not parts:
        raise ValueError("6DoF produced no visible trajectory seeds")
    points = np.concatenate(parts)
    span = np.diff(np.percentile(points, (5,95), axis=0), axis=0).max()
    voxel = float(span)/256
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Cannot estimate the trajectory grid from verified geometry")
    return voxel


def _camera_consensus(xyz, rgb, camera, voxel_ids, n, disp, known, motion, return_tensors=False):
    import torch
    device = xyz.device
    camera = torch.as_tensor(camera, device=device, dtype=torch.long)
    nc = int(camera.max()) + 1
    out = torch.empty((n, 6), device=device, dtype=torch.float32)
    values = (torch.cat((xyz, rgb, disp * known[:, None].to(disp.dtype), known[:, None].to(disp.dtype)), dim=1).float()
              if motion else torch.cat((xyz, rgb), dim=1).float())
    width = values.shape[1]
    velocity = torch.zeros((n, 3), device=device, dtype=torch.float32)
    valid = torch.ones(n, device=device, dtype=torch.bool)

    # Aggregate only present (voxel, camera) pairs instead of dense (n * nc).
    vc_keys = voxel_ids * nc + camera
    u_vc, vc_inv, vc_cnt = torch.unique(vc_keys, return_inverse=True, return_counts=True)
    vc_sums = values.new_zeros((len(u_vc), width)).index_add_(0, vc_inv, values)
    vc_cnt_f = vc_cnt.to(torch.float32)
    vc_means = vc_sums / vc_cnt_f[:, None]
    v_idx = u_vc // nc
    c_idx = u_vc % nc
    cams_per_vox = torch.bincount(v_idx, minlength=n)
    row_cams = cams_per_vox[v_idx]

    # Case 1: single-camera voxels (no pairwise consensus needed).
    m1 = row_cams == 1
    if bool(m1.any()):
        v1 = v_idx[m1]
        means1 = vc_means[m1]
        out[v1] = means1[:, :6]
        if motion:
            k1 = means1[:, 9] >= 0.5
            valid[v1] = k1
            kc1 = vc_sums[m1, 9].clamp_min(1.0)
            vel1 = vc_sums[m1, 6:9] / kc1[:, None]
            velocity[v1] = torch.where(k1[:, None], vel1, torch.zeros_like(vel1))

    # Case 2: two-camera voxels (u_vc is sorted by (v_idx, c_idx), so pairs are contiguous).
    m2 = row_cams == 2
    if bool(m2.any()):
        v2 = v_idx[m2][::2]
        means2 = vc_means[m2].view(-1, 2, width)
        d01 = (means2[:, 0, 3:6] - means2[:, 1, 3:6]).abs().amax(-1)
        agree_c = d01 <= (20.0 / 255.0)
        out[v2] = torch.where(
            agree_c[:, None],
            0.5 * (means2[:, 0, :6] + means2[:, 1, :6]),
            means2[:, 0, :6],
        )
        if motion:
            sums2 = vc_sums[m2].view(-1, 2, width)
            cvel2 = sums2[:, :, 6:9] / sums2[:, :, 9:10].clamp_min(1.0)
            k0 = means2[:, 0, 9] >= 0.5
            k1 = agree_c & (means2[:, 1, 9] >= 0.5)
            both_k = k0 & k1
            vd = (cvel2[:, 0] - cvel2[:, 1]).norm(dim=-1)
            vn0 = cvel2[:, 0].norm(dim=-1)
            vn1 = cvel2[:, 1].norm(dim=-1)
            vtol = torch.maximum(0.5 * torch.maximum(vn0, vn1), torch.full_like(vd, 1e-6))
            agree_v = vd <= vtol
            vel2 = torch.zeros((len(v2), 3), device=device, dtype=torch.float32)
            vel2 = torch.where(k0[:, None], cvel2[:, 0], vel2)
            vel2 = torch.where((k1 & ~k0)[:, None], cvel2[:, 1], vel2)
            vel2 = torch.where((both_k & agree_v)[:, None], 0.5 * (cvel2[:, 0] + cvel2[:, 1]), vel2)
            velocity[v2] = vel2
            valid[v2] = k0 | k1

    # Case 3: >= 3 camera voxels (dense nc x nc consensus on the remaining subset).
    m3 = row_cams >= 3
    if bool(m3.any()):
        v3_rows = v_idx[m3]
        c3_rows = c_idx[m3]
        means3 = vc_means[m3]
        sums3 = vc_sums[m3] if motion else None
        v3_unique, v3_local = torch.unique_consecutive(v3_rows, return_inverse=True)
        n3 = len(v3_unique)
        batch = max(1, 32_000_000 // (nc * nc))
        starts_grid = torch.arange(0, n3, batch, device=device, dtype=v3_local.dtype)
        ends_grid = (starts_grid + batch).clamp_max(n3)
        all_edges = torch.cat((starts_grid, ends_grid[-1:]))
        bound_idx = torch.searchsorted(v3_local, all_edges).tolist()
        for bi, start in enumerate(range(0, n3, batch)):
            end = min(start + batch, n3)
            bsz = end - start
            lo, hi = bound_idx[bi], bound_idx[bi + 1]
            loc_v = v3_local[lo:hi] - start
            loc_c = c3_rows[lo:hi]
            means_b = values.new_zeros((bsz, nc, width))
            means_b[loc_v, loc_c] = means3[lo:hi]
            present = torch.zeros((bsz, nc), device=device, dtype=torch.bool)
            present[loc_v, loc_c] = True
            # Channel-by-channel L_inf avoids allocating (bsz, nc, nc, 3).
            r, g, b_ch = means_b[:, :, 3], means_b[:, :, 4], means_b[:, :, 5]
            delta = (r[:, :, None] - r[:, None, :]).abs()
            delta = torch.maximum(delta, (g[:, :, None] - g[:, None, :]).abs())
            delta = torch.maximum(delta, (b_ch[:, :, None] - b_ch[:, None, :]).abs())
            agrees = (delta <= 20 / 255) & present[:, None, :]
            support = agrees.sum(-1).masked_fill(~present, -1)
            cost = (delta * present[:, None, :]).sum(-1)
            best = cost.masked_fill(support != support.amax(1, keepdim=True), float("inf")).argmin(1)
            inliers = agrees[torch.arange(bsz, device=device), best]
            summed = (means_b[:, :, :6] * inliers[:, :, None]).sum(1)
            dst = v3_unique[start:end]
            out[dst] = summed / inliers.sum(1).clamp_min(1)[:, None]
            if motion:
                cvel_b = values.new_zeros((bsz, nc, 3))
                kc_sub = sums3[lo:hi, 9:10].clamp_min(1.0)
                cvel_b[loc_v, loc_c] = sums3[lo:hi, 6:9] / kc_sub
                cam_known = inliers & (means_b[:, :, 9] >= 0.5)
                dx = cvel_b[:, :, None, 0] - cvel_b[:, None, :, 0]
                dy = cvel_b[:, :, None, 1] - cvel_b[:, None, :, 1]
                dz = cvel_b[:, :, None, 2] - cvel_b[:, None, :, 2]
                vdelta = torch.sqrt(dx * dx + dy * dy + dz * dz)
                vnorm = cvel_b.norm(dim=-1)
                vtol = torch.maximum(0.5 * torch.maximum(vnorm[:, :, None], vnorm[:, None, :]),
                                     torch.full_like(vdelta, 1e-6))
                vagrees = (vdelta <= vtol) & cam_known[:, None, :]
                vsupport = vagrees.sum(-1).masked_fill(~cam_known, -1)
                vcost = (vdelta * cam_known[:, None, :]).sum(-1)
                vbest = vcost.masked_fill(vsupport != vsupport.amax(1, keepdim=True), float("inf")).argmin(1)
                vinliers = vagrees[torch.arange(bsz, device=device), vbest]
                vcount = vinliers.sum(1)
                has_vel = vcount > 0
                valid[dst] = has_vel
                velocity[dst] = torch.where(
                    has_vel[:, None],
                    (cvel_b * vinliers[:, :, None]).sum(1) / vcount.clamp_min(1)[:, None],
                    torch.zeros((bsz, 3), device=device, dtype=torch.float32),
                )
    if return_tensors:
        return out[:, :3], out[:, 3:], velocity, valid
    return out[:, :3].cpu().numpy(), out[:, 3:].cpu().numpy(), velocity, valid


def aggregate_owner_voxels(frame, voxel, frame_step, dynamic_scale=1., static_scale=1., position_only=False, static_color_tolerance=15/255):
    """Reduce static and moving owners on independent Studio-style grids (CUDA accelerated)."""
    from occupancy_visibility import voxel_keys
    if not len(frame.xyz):
        return frame
    if min(dynamic_scale,static_scale) <= 0:
        raise ValueError("Owner voxel scales must be positive")
    if position_only:
        dynamic_scale = static_scale = 1.
    coarse_scale = static_scale
    if frame.camera is not None:
        static_scale = dynamic_scale
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        use_cuda = (device == "cuda" and len(frame.xyz) >= 4096) or frame.camera is not None
    except ImportError:
        use_cuda = False

    if use_cuda:
        with torch.inference_mode():
            xyz = torch.as_tensor(frame.xyz, device=device, dtype=torch.float32)
            rgb = torch.as_tensor(frame.rgb, device=device, dtype=torch.float32).clamp_(0.0, 1.0)
            vel = torch.as_tensor(frame.velocity, device=device, dtype=torch.float32)
            disp = (torch.as_tensor(frame.velocity, device=device).double()*frame_step).float()
            moving = torch.linalg.norm(disp, dim=1) >= (0.25 * float(voxel * dynamic_scale))
            # If no velocity-labeled moving points exist, keep the finer grid pre-merge
            # so occupancy retirement can preserve fine dynamic detail before static_merge coarsens background.
            eff_static_scale = float(min(dynamic_scale, static_scale)) if not bool(moving.any()) else float(static_scale)

            # Compute 21-bit signed voxel keys per motion class
            scale_t = torch.where(moving, float(voxel * dynamic_scale), float(voxel * eff_static_scale))
            cells = torch.floor(xyz / scale_t[:, None]).to(torch.int64) + (1 << 20)
            if bool((cells >= 0).all() and (cells < (1 << 21)).all()):
                vkeys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
                if frame.camera is not None or (position_only and (frame.motion_known is not None or bool(moving.any()))):
                    known = (torch.as_tensor(frame.motion_known, device=xyz.device) if frame.motion_known is not None
                             else torch.ones_like(moving))
                    moving &= known
                    group = (~known).long()
                    if bool(moving.any()):
                        if frame.camera is not None:
                            group[moving] = 2
                        else:
                            bins = torch.floor(disp[moving] / (.25 * voxel * dynamic_scale)).long()
                            group[moving] = torch.unique(bins, dim=0, return_inverse=True)[1] + 2
                    cells20 = cells - (1 << 19)
                    if frame.camera is not None and bool((cells20 >= 0).all() and (cells20 < (1 << 20)).all()):
                        packed_key = (cells20[:, 0] << 42) | (cells20[:, 1] << 22) | (cells20[:, 2] << 2) | group
                        _, inv, counts = torch.unique(packed_key, return_inverse=True, return_counts=True)
                    else:
                        _, inv, counts = torch.unique(torch.stack((vkeys, group), dim=1), dim=0,
                                                      return_inverse=True, return_counts=True)
                elif eff_static_scale != 1.0:
                    cbins = torch.floor(rgb / (15.0 / 255.0)).to(torch.int64).clamp_(0, 17)
                    cpack = (cbins[:, 0] * 324) + (cbins[:, 1] * 18) + cbins[:, 2]
                    cpack = torch.where(moving, torch.zeros_like(cpack), cpack + 1)
                    # Pack (vkeys, cpack) via 2-column unique on GPU
                    pair_keys = torch.stack((vkeys, cpack), dim=1)
                    _, inv, counts = torch.unique(pair_keys, dim=0, return_inverse=True, return_counts=True)
                else:
                    cells20 = cells - (1 << 19)
                    if bool((cells20 >= 0).all() and (cells20 < (1 << 20)).all()):
                        packed_key = (cells20[:, 0] << 41) | (cells20[:, 1] << 21) | (cells20[:, 2] << 1) | moving.to(torch.int64)
                        _, inv, counts = torch.unique(packed_key, return_inverse=True, return_counts=True)
                    else:
                        # Pack moving bit into separate column for clean 1-point-per-voxel aggregation
                        pair_keys = torch.stack((vkeys, moving.to(torch.int64)), dim=1)
                        _, inv, counts = torch.unique(pair_keys, dim=0, return_inverse=True, return_counts=True)
                n_out = len(counts)
                denom = counts.to(torch.float32)[:, None]

                exposure_t = None
                if frame.exposure_times is not None:
                    exp_t = torch.as_tensor(frame.exposure_times, device=device, dtype=torch.float64)
                    sum_exp = torch.zeros((n_out,), device=device, dtype=torch.float64)
                    sum_exp.index_add_(0, inv, exp_t)
                    exposure_t = sum_exp / counts.to(torch.float64)

                if frame.camera is not None:
                    out_xyz_t, out_rgb_t, step_vel, known_out_t = _camera_consensus(
                        xyz, rgb, frame.camera, inv, n_out, disp, known, not position_only, return_tensors=True)
                    speed = step_vel.norm(dim=1)
                    known_out_t &= torch.isfinite(speed) & (speed <= 20 * voxel)
                    step_vel[~known_out_t | (speed < .4 * voxel)] = 0
                    out_vel_t = step_vel if position_only else (step_vel.double() / frame_step)
                    if not position_only and coarse_scale > 1:
                        stationary_t = known_out_t & ~torch.any(out_vel_t != 0, dim=1)
                        if bool(stationary_t.any()):
                            stat_xyz = out_xyz_t[stationary_t]
                            stat_rgb = out_rgb_t[stationary_t]
                            stat_vel = out_vel_t[stationary_t]
                            non_stat = ~stationary_t
                            c_scale = float(voxel * coarse_scale)
                            c_cells = torch.floor(stat_xyz / c_scale).to(torch.int64) + (1 << 20)
                            tol_c = max(float(static_color_tolerance), 1e-6)
                            c_cols = torch.floor(stat_rgb / tol_c).to(torch.int64)
                            c_min = int(c_cols.min()) if c_cols.numel() else 0
                            c_max = int(c_cols.max()) if c_cols.numel() else 0
                            c_cells16 = c_cells - (1 << 20) + (1 << 15)
                            if (c_min >= 0 and c_max < 32
                                    and bool((c_cells16 >= 0).all() and (c_cells16 < (1 << 16)).all())):
                                c_pack1d = ((c_cells16[:, 0] << 47) | (c_cells16[:, 1] << 31) | (c_cells16[:, 2] << 15)
                                            | (c_cols[:, 0] << 10) | (c_cols[:, 1] << 5) | c_cols[:, 2])
                                _, c_inv, c_w = torch.unique(c_pack1d, return_inverse=True, return_counts=True)
                            elif bool((c_cells >= 0).all() and (c_cells < (1 << 21)).all()):
                                c_vkeys = (c_cells[:, 0] << 42) | (c_cells[:, 1] << 21) | c_cells[:, 2]
                                if c_min >= 0 and c_max < 256:
                                    c_cpack = (c_cols[:, 0] << 16) | (c_cols[:, 1] << 8) | c_cols[:, 2]
                                    _, c_inv, c_w = torch.unique(torch.stack((c_vkeys, c_cpack), dim=1), dim=0,
                                                                 return_inverse=True, return_counts=True)
                                else:
                                    _, c_inv, c_w = torch.unique(torch.cat((c_vkeys[:, None], c_cols), dim=1), dim=0,
                                                                 return_inverse=True, return_counts=True)
                            else:
                                _, c_inv, c_w = torch.unique(torch.cat((c_cells, c_cols), dim=1), dim=0,
                                                             return_inverse=True, return_counts=True)
                            n_c = len(c_w)
                            c_wf64 = c_w.to(torch.float64)[:, None]
                            def _coarsen_gpu(vals, rest):
                                if vals.ndim == 1:
                                    pooled = torch.zeros((n_c,), device=device, dtype=torch.float64).index_add_(0, c_inv, vals.double()) / c_w.to(torch.float64)
                                else:
                                    pooled = torch.zeros((n_c, vals.shape[1]), device=device, dtype=torch.float64).index_add_(0, c_inv, vals.double()) / c_wf64
                                return torch.cat((pooled.to(vals.dtype), rest), dim=0)
                            out_xyz_t = _coarsen_gpu(stat_xyz, out_xyz_t[non_stat])
                            out_rgb_t = _coarsen_gpu(stat_rgb, out_rgb_t[non_stat])
                            out_vel_t = _coarsen_gpu(stat_vel, out_vel_t[non_stat])
                            known_out_t = torch.cat((torch.ones(n_c, device=device, dtype=torch.bool), known_out_t[non_stat]), dim=0)
                            if exposure_t is not None:
                                exposure_t = _coarsen_gpu(exposure_t[stationary_t], exposure_t[non_stat])
                    out_xyz = out_xyz_t.cpu().numpy()
                    out_rgb = (torch.round(out_rgb_t * 255.0) / 255.0).cpu().numpy()
                    out_vel = out_vel_t.cpu().numpy()
                    known_out = known_out_t.cpu().numpy() if not position_only else None
                    exposure = exposure_t.cpu().numpy() if exposure_t is not None else None
                    return replace(frame, xyz=out_xyz, rgb=out_rgb,
                                   velocity=np.zeros_like(out_vel) if position_only else out_vel,
                                   exposure_times=exposure, motion_known=known_out, camera=None)
                else:
                    linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                    def average(values):
                        return values.new_zeros((n_out, 3)).index_add_(0, inv, values) / denom
                    out_xyz = average(xyz).cpu().numpy()
                    avg_lin = average(linear)
                    out_rgb = torch.where(avg_lin <= .0031308, 12.92*avg_lin,
                                          1.055*avg_lin.clamp_min(0)**(1/2.4)-.055).clamp_(0,1).cpu().numpy()
                    out_vel = average(vel).cpu().numpy()
                    known_out = None
                    exposure = exposure_t.cpu().numpy() if exposure_t is not None else None
                return replace(frame, xyz=out_xyz, rgb=np.rint(out_rgb*255)/255, velocity=np.zeros_like(out_vel) if position_only else out_vel,
                               exposure_times=exposure, motion_known=known_out, camera=None)

    displacement = np.asarray(frame.velocity*frame_step, np.float32)
    moving = np.linalg.norm(displacement,axis=1) >= .25*voxel
    eff_static_scale = min(dynamic_scale, static_scale) if not moving.any() else static_scale
    keys = np.empty(len(frame.xyz),dtype=np.int64)
    for class_mask,scale in ((~moving,eff_static_scale),(moving,dynamic_scale)):
        if class_mask.any():
            keys[class_mask] = voxel_keys(frame.xyz[class_mask],voxel*scale)
    # Studio's coarse static reduction keeps different surface colours apart.
    bins = np.zeros((len(frame.xyz),3),dtype=np.int16)
    if eff_static_scale != 1. and (~moving).any():
        bins[~moving] = np.floor(np.clip(frame.rgb[~moving],0,1)/(15/255)).astype(np.int16)
    group = moving
    if position_only:
        known = np.ones(len(keys), bool) if frame.motion_known is None else frame.motion_known
        moving &= known
        group = (~known).astype(np.int64)
        if moving.any():
            velocity_bins = np.floor(displacement[moving] / (.25 * voxel)).astype(np.int64)
            group[moving] = np.unique(velocity_bins, axis=0, return_inverse=True)[1] + 2
    order = np.lexsort((bins[:,2],bins[:,1],bins[:,0],group,keys))
    ordered_keys,ordered_motion = keys[order],group[order]
    ordered_bins = bins[order]
    first = np.r_[0,np.flatnonzero((ordered_keys[1:] != ordered_keys[:-1])
                               | (ordered_motion[1:] != ordered_motion[:-1])
                               | np.any(ordered_bins[1:] != ordered_bins[:-1],axis=1))+1]
    count = np.diff(np.r_[first,len(order)])
    def average(values):
        return (np.add.reduceat(values[order].astype(np.float64),first,axis=0)
                / count.reshape((-1,)+(1,)*(values.ndim-1)))
    color = np.clip(frame.rgb,0,1)
    linear = np.where(color <= .04045,color/12.92,((color+.055)/1.055)**2.4)
    average_color = average(linear)
    rgb = np.where(average_color <= .0031308,12.92*average_color,
                   1.055*np.maximum(average_color,0)**(1/2.4)-.055)
    exposure = average(frame.exposure_times) if frame.exposure_times is not None else None
    return replace(frame,xyz=average(frame.xyz).astype(np.float32),
                   rgb=(np.rint(np.clip(rgb,0,1)*255)/255).astype(np.float32),
                   velocity=np.zeros((len(count),3), np.float32) if position_only else average(frame.velocity).astype(np.float32), motion_known=None, camera=None,
                   exposure_times=exposure)


try:
    from numba import njit as _njit, prange as _prange
except ImportError:
    _njit = None
    _prange = range


if _njit is not None:
    @_njit(cache=True)
    def _build_cell_hash_numba(cell_keys, cell_starts, cell_ends):
        n_cells = len(cell_keys)
        cap = 16
        while cap < n_cells * 2:
            cap <<= 1
        imask = np.int64(cap - 1)
        umask = np.uint64(cap - 1)
        ht_keys = np.full(cap, -1, np.int64)
        ht_starts = np.zeros(cap, np.int64)
        ht_ends = np.zeros(cap, np.int64)
        c1 = np.uint64(0x9E3779B97F4A7C15)
        c2 = np.uint64(0xBF58476D1CE4E5B9)
        for i in range(n_cells):
            key = cell_keys[i]
            h = np.uint64(key) * c1
            h = h ^ (h >> np.uint64(30))
            h = h * c2
            h = h ^ (h >> np.uint64(27))
            slot = np.int64(h & umask)
            while ht_keys[slot] != -1:
                slot = (slot + 1) & imask
            ht_keys[slot] = key
            ht_starts[slot] = cell_starts[i]
            ht_ends[slot] = cell_ends[i]
        return ht_keys, ht_starts, ht_ends, imask

    @_njit(parallel=True, cache=True)
    def _grid_knn_numba(ref_sorted, query_xyz, ht_keys, ht_starts, ht_ends, mask, sorted_idx, inv_r, r2, k):
        m = len(query_xyz)
        n_ref = len(ref_sorted)
        out_dist = np.full((m, k), np.inf, np.float64)
        out_idx = np.full((m, k), n_ref, np.int64)
        c1 = np.uint64(0x9E3779B97F4A7C15)
        c2 = np.uint64(0xBF58476D1CE4E5B9)
        umask = np.uint64(mask)
        for i in _prange(m):
            qx, qy, qz = query_xyz[i, 0], query_xyz[i, 1], query_xyz[i, 2]
            cx = np.int64(np.floor(qx * inv_r)) + (1 << 20)
            cy = np.int64(np.floor(qy * inv_r)) + (1 << 20)
            cz = np.int64(np.floor(qz * inv_r)) + (1 << 20)
            worst_d2 = r2
            filled = 0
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
                                    ddx = ref_sorted[p, 0] - qx
                                    ddy = ref_sorted[p, 1] - qy
                                    ddz = ref_sorted[p, 2] - qz
                                    d2 = ddx * ddx + ddy * ddy + ddz * ddz
                                    idx = sorted_idx[p]
                                    if d2 < worst_d2 or (filled == k and d2 == worst_d2 and idx < out_idx[i, k - 1]):
                                        pos = filled if filled < k else k - 1
                                        if filled < k:
                                            filled += 1
                                        while pos > 0 and (d2 < out_dist[i, pos - 1] or (d2 == out_dist[i, pos - 1] and idx < out_idx[i, pos - 1])):
                                            out_dist[i, pos] = out_dist[i, pos - 1]
                                            out_idx[i, pos] = out_idx[i, pos - 1]
                                            pos -= 1
                                        out_dist[i, pos] = d2
                                        out_idx[i, pos] = idx
                                        if filled == k:
                                            worst_d2 = out_dist[i, k - 1]
                                break
                            slot = (slot + 1) & mask
            for j in range(filled):
                out_dist[i, j] = np.sqrt(out_dist[i, j])
        return out_dist, out_idx

    @_njit(cache=True)
    def _assign_numba(distances, neighbors, prev_rgb, cur_rgb, anchor_rgb, has_anchor,
                      prev_vec, cur_vec, prev_moving, moving, speed, prev_speed,
                      velocity_limit, use_studio, radius, static_radius, has_static_radius,
                      scale, color_tol):
        n_cur = neighbors.shape[0]
        k_nn = neighbors.shape[1]
        n_prev = len(prev_rgb)
        matched = np.full(n_cur, -1, np.int64)
        used = np.zeros(n_prev, np.uint8)
        closest = np.full(n_prev, np.inf, np.float64)
        earliest = np.full(n_prev, n_cur, np.int64)
        cand_rows = np.empty(n_cur, np.int64)
        cand_owners = np.empty(n_cur, np.int64)
        cand_dists = np.empty(n_cur, np.float64)
        pending = np.arange(n_cur, dtype=np.int64)
        n_pending = n_cur
        for rank in range(k_nn):
            if n_pending == 0:
                break
            n_cand = 0
            next_pending = 0
            for pi in range(n_pending):
                row = pending[pi]
                owner = neighbors[row, rank]
                if owner >= n_prev:
                    continue
                pending[next_pending] = row
                next_pending += 1
                if used[owner]:
                    continue
                m_row = moving[row]
                if m_row != prev_moving[owner]:
                    continue
                d = distances[row, rank]
                if has_static_radius:
                    lim = radius if m_row else static_radius
                    if d > lim:
                        continue
                dr = abs(prev_rgb[owner, 0] - cur_rgb[row, 0])
                dg = abs(prev_rgb[owner, 1] - cur_rgb[row, 1])
                db = abs(prev_rgb[owner, 2] - cur_rgb[row, 2])
                if dr > color_tol or dg > color_tol or db > color_tol:
                    continue
                if has_anchor:
                    ar = abs(anchor_rgb[owner, 0] - cur_rgb[row, 0])
                    ag = abs(anchor_rgb[owner, 1] - cur_rgb[row, 1])
                    ab = abs(anchor_rgb[owner, 2] - cur_rgb[row, 2])
                    if ar > color_tol or ag > color_tol or ab > color_tol:
                        continue
                dvx = prev_vec[owner, 0] - cur_vec[row, 0]
                dvy = prev_vec[owner, 1] - cur_vec[row, 1]
                dvz = prev_vec[owner, 2] - cur_vec[row, 2]
                dv = np.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                if use_studio:
                    sp = prev_speed[owner]
                    sr = speed[row]
                    tol = 0.4 * scale
                    half_max = 0.5 * (sp if sp > sr else sr)
                    if half_max > tol:
                        tol = half_max
                    if dv > tol:
                        continue
                else:
                    if dv > velocity_limit[row]:
                        continue
                cand_rows[n_cand] = row
                cand_owners[n_cand] = owner
                cand_dists[n_cand] = d
                if d < closest[owner]:
                    closest[owner] = d
                    earliest[owner] = row
                elif d == closest[owner] and row < earliest[owner]:
                    earliest[owner] = row
                n_cand += 1
            for ci in range(n_cand):
                owner = cand_owners[ci]
                row = cand_rows[ci]
                if cand_dists[ci] == closest[owner] and row == earliest[owner]:
                    matched[row] = owner
                    used[owner] = 1
            # Compact pending to unmatched rows
            compacted = 0
            for pi in range(next_pending):
                row = pending[pi]
                if matched[row] < 0:
                    pending[compacted] = row
                    compacted += 1
            n_pending = compacted
        return matched


_BLITZ_KNN_LIB = False


def _load_blitz_knn():
    global _BLITZ_KNN_LIB
    if _BLITZ_KNN_LIB is not False:
        return _BLITZ_KNN_LIB
    import ctypes
    from pathlib import Path
    here = Path(__file__).resolve()
    candidates = [
        here.with_name("blitz_knn.dll"),
        here.with_name("libblitz_knn.so"),
        here.parents[2] / "build" / "windows-cuda" / "engine" / "blitz_knn.dll",
    ]
    lib = None
    for path in candidates:
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                lib.blitz_build_cell_hash_cuda.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                    ctypes.c_void_p,
                ]
                lib.blitz_build_cell_hash_cuda.restype = ctypes.c_int
                lib.blitz_radius_knn_cuda.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_double, ctypes.c_float, ctypes.c_int32,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ]
                lib.blitz_radius_knn_cuda.restype = ctypes.c_int
                lib.blitz_correct_velocity_cuda.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                    ctypes.c_double, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ]
                lib.blitz_correct_velocity_cuda.restype = ctypes.c_int
                break
            except OSError:
                lib = None
    _BLITZ_KNN_LIB = lib
    return lib


def _radius_knn_blitz_cuda(ref_xyz, query_xyz, k, bound):
    lib = _load_blitz_knn()
    if lib is None or not (1 <= k <= 32) or bound <= 0:
        return None
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    inv_r = 1.0 / float(bound)
    limit = float(bound) * ((1 << 20) - 1)
    if (ref_xyz.min() <= -limit or ref_xyz.max() >= limit
            or query_xyz.min() <= -limit or query_xyz.max() >= limit):
        return None
    n_ref = len(ref_xyz)
    m = len(query_xyz)
    with torch.inference_mode():
        ref_t = torch.as_tensor(np.ascontiguousarray(ref_xyz, np.float32), device="cuda")
        cells = torch.floor(ref_t.double() * inv_r).to(torch.int64) + (1 << 20)
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        sorted_keys, order = torch.sort(keys)
        cell_keys, counts = torch.unique_consecutive(sorted_keys, return_counts=True)
        n_cells = int(cell_keys.numel())
        cell_ends = counts.cumsum(0, dtype=torch.int32)
        cell_starts = cell_ends - counts.to(torch.int32)
        cap = 16
        while cap < n_cells * 2:
            cap <<= 1
        mask = cap - 1
        ht_keys = torch.full((cap,), -1, device="cuda", dtype=torch.int64)
        ht_starts = torch.empty((cap,), device="cuda", dtype=torch.int32)
        ht_ends = torch.empty((cap,), device="cuda", dtype=torch.int32)
        stream = int(torch.cuda.current_stream().cuda_stream)
        err = lib.blitz_build_cell_hash_cuda(
            cell_keys.data_ptr(), cell_starts.data_ptr(), cell_ends.data_ptr(), n_cells,
            ht_keys.data_ptr(), ht_starts.data_ptr(), ht_ends.data_ptr(), mask, stream)
        if err != 0:
            return None
        ref_sorted = ref_t[order].contiguous()
        sorted_idx = order.to(torch.int32).contiguous()
        query_t = torch.as_tensor(np.ascontiguousarray(query_xyz, np.float32), device="cuda")
        out_dist = torch.empty((m, k), device="cuda", dtype=torch.float32)
        out_idx = torch.empty((m, k), device="cuda", dtype=torch.int32)
        err = lib.blitz_radius_knn_cuda(
            ref_sorted.data_ptr(), query_t.data_ptr(),
            ht_keys.data_ptr(), ht_starts.data_ptr(), ht_ends.data_ptr(), mask,
            sorted_idx.data_ptr(), m, n_ref, inv_r, float(bound * bound), int(k),
            out_dist.data_ptr(), out_idx.data_ptr(), stream)
        if err != 0:
            return None
        return out_dist.cpu().numpy(), out_idx.cpu().numpy()


def _radius_knn(ref_xyz, query_xyz, k, bound):
    if 1 <= k <= 32 and len(ref_xyz) >= 4096 and bound > 0:
        gpu_res = _radius_knn_blitz_cuda(ref_xyz, query_xyz, k, bound)
        if gpu_res is not None:
            return gpu_res
    if k == 32 and len(ref_xyz) >= 4096 and ref_xyz.dtype == query_xyz.dtype == np.float32:
        try:
            import torch
            from synth_initialization_cuda import neighbors_hashed
        except ImportError:
            pass
        else:
            limit = bound*((1 << 20)-1)
            if torch.cuda.is_available() and np.abs(ref_xyz).max() < limit and np.abs(query_xyz).max() < limit:
                with torch.inference_mode():
                    pts, pool = (torch.as_tensor(v,device="cuda").contiguous() for v in (query_xyz,ref_xyz))
                    distances, indices, ambiguous = (v.cpu().numpy() for v in neighbors_hashed(pts,pool,bound))
                if ambiguous.any():
                    distances[ambiguous], indices[ambiguous] = cKDTree(ref_xyz).query(
                        query_xyz[ambiguous],k=32,distance_upper_bound=bound,workers=4)
                return distances, indices
    if _njit is not None and bound > 0 and len(ref_xyz) >= 4096:
        inv_r = 1.0 / float(bound)
        cells = np.floor(ref_xyz * inv_r).astype(np.int64) + (1 << 20)
        if (cells >= 0).all() and (cells < (1 << 21)).all():
            keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
            order = np.argsort(keys)
            sorted_keys = keys[order]
            change = np.empty(len(sorted_keys) + 1, dtype=np.bool_)
            change[0] = True
            change[-1] = True
            change[1:-1] = sorted_keys[1:] != sorted_keys[:-1]
            boundaries = np.flatnonzero(change)
            cell_keys = sorted_keys[boundaries[:-1]]
            cell_starts = boundaries[:-1]
            cell_ends = boundaries[1:]
            ht_keys, ht_starts, ht_ends, mask = _build_cell_hash_numba(cell_keys, cell_starts, cell_ends)
            ref_sorted = np.ascontiguousarray(ref_xyz[order], np.float32)
            return _grid_knn_numba(
                ref_sorted,
                np.ascontiguousarray(query_xyz, np.float32),
                ht_keys, ht_starts, ht_ends, mask, order.astype(np.int64),
                float(inv_r), float(bound * bound), int(k))
    return cKDTree(ref_xyz).query(
        query_xyz, k=list(range(1, k + 1)),
        distance_upper_bound=bound, workers=-1)


def _claim_static(order, neighbors, xyz, rgb, last_rgb, anchor_xyz, anchor_rgb, last_seen, last_empty, radius, tolerance, compact=None):
    used = np.zeros(len(last_rgb), np.bool_)
    result = np.full(len(xyz), -1, np.int64)
    for row in order:
        source = row
        if compact is not None:
            offsets, candidates, ambiguous = compact
            source = ambiguous[row]
            if source < 0:
                for j in range(offsets[row], offsets[row+1]):
                    owner = candidates[j]
                    if not used[owner]:
                        result[row], used[owner] = owner, True
                        break
                continue
        for owner in neighbors[source]:
            if owner >= len(used):
                break
            if used[owner] or last_seen[owner] < last_empty[row]:
                continue
            distance2 = 0.
            for axis in range(3):
                color = rgb[row, axis]
                if (abs(color - last_rgb[owner, axis]) > tolerance
                        or abs(color - anchor_rgb[owner, axis]) > tolerance):
                    break
                delta = xyz[row, axis] - anchor_xyz[owner, axis]
                distance2 += delta * delta
            else:
                if distance2 <= radius * radius:
                    result[row] = owner
                    used[owner] = True
                    break
    return result


def match_static(frame, pool, color, seed, anchor, last, empty, stamps, bound, tolerance):
    compact = None
    if _njit is not None and len(pool)>=4096:
        try:
            import torch
            from synth_initialization_cuda import neighbors_filtered
        except ImportError:
            pass
        else:
            if torch.cuda.is_available() and max(np.abs(pool).max(),np.abs(frame.xyz).max()) < bound*((1<<20)-1):
                def upload(v):
                    return torch.as_tensor(np.ascontiguousarray(v),device="cuda")
                indices = np.searchsorted(stamps,empty).astype(np.int32)
                indices[~np.isfinite(empty)] = -1
                values = (frame.xyz,frame.rgb,indices,pool,color,seed,anchor,np.searchsorted(stamps,last).astype(np.int32))
                near, offsets, candidates, uncertain = (v.cpu().numpy() for v in neighbors_filtered(
                    *(upload(v) for v in values),bound,tolerance))
                rows = np.flatnonzero(uncertain)
                lookup = np.full(len(near),-1,np.int32)
                lookup[rows] = np.arange(len(rows))
                neighbors = np.empty((0,32),np.int64)
                if len(rows):
                    distances, neighbors = cKDTree(pool).query(frame.xyz[rows],k=32,distance_upper_bound=bound,workers=4)
                    near[rows] = distances[:,0]
                compact = (offsets,candidates,lookup)
    if compact is None:
        distances, neighbors = _radius_knn(pool,frame.xyz,min(32,len(pool)),bound)
        near = distances[:,0]
    rows = np.flatnonzero(near<=bound)
    order = rows[np.argsort(near[rows],kind="stable")]
    return _claim_static(order,neighbors,frame.xyz,frame.rgb,color,seed,anchor,last,empty,bound,tolerance,compact)


def _claim_motion(order, neighbors, distances, color, last_color, first_color, speed, previous_speed,
                  velocity, previous_velocity, known, previous_known, last, empty, threshold, radius, static_radius, tolerance):
    n_prev = len(last)
    k_nn = neighbors.shape[1]
    claimed = np.zeros(n_prev, np.bool_)
    result = np.full(len(color), -1, np.int64)
    for idx in range(len(order)):
        row = order[idx]
        moving = speed[row] >= threshold
        lim = radius if moving else static_radius
        for slot in range(k_nn):
            owner = neighbors[row, slot]
            if owner >= n_prev:
                break
            if (claimed[owner] or known[row] != previous_known[owner] or moving != (previous_speed[owner] >= threshold)
                    or distances[row, slot] > lim
                    or (not moving and empty[row] > last[owner])):
                continue
            difference = 0.
            for axis in range(3):
                if (abs(color[row, axis] - last_color[owner, axis]) > tolerance
                        or abs(color[row, axis] - first_color[owner, axis]) > tolerance):
                    break
                delta = velocity[row, axis] - previous_velocity[owner, axis]
                difference += delta * delta
            else:
                if not moving or difference <= max(threshold, .5 * max(speed[row], previous_speed[owner])) ** 2:
                    result[row] = owner
                    claimed[owner] = True
                    break
    return result


if _njit is not None:
    _claim_static = _njit(cache=True)(_claim_static)
    _claim_motion = _njit(cache=True)(_claim_motion)


def assign(prev_xyz, prev_rgb, prev_vel, current, dt, radius, scale,
           anchor_rgb=None, studio_frame_step=None, static_radius=None, voxel=None, color_tolerance=15/255):
    """Match visible observations to predicted ends with one active run per match."""
    matched = np.full(len(current.xyz),-1,dtype=np.intp)
    if not len(prev_xyz) or not len(current.xyz):
        return matched
    prev_step = prev_vel*dt
    cur_step = current.velocity*dt
    k_nn = min(8, len(prev_xyz))
    bound = max(radius, static_radius or radius)
    distances, neighbors = _radius_knn(prev_xyz + prev_step, current.xyz, k_nn, bound)
    motion_thresh = .4*(voxel if voxel is not None else scale)
    if studio_frame_step is None:
        speed = np.linalg.norm(cur_step,axis=1)
        prev_moving = np.linalg.norm(prev_step,axis=1) >= motion_thresh
        moving = speed >= motion_thresh
        velocity_limit = np.maximum(motion_thresh,.75*speed)
        prev_speed = np.empty(0, np.float64)
        prev_vec, cur_vec = prev_step, cur_step
    else:
        prev_rate = prev_vel*studio_frame_step
        cur_rate = current.velocity*studio_frame_step
        speed = np.linalg.norm(cur_rate,axis=1)
        prev_speed = np.linalg.norm(prev_rate,axis=1)
        prev_moving = prev_speed >= motion_thresh
        moving = speed >= motion_thresh
        velocity_limit = np.empty(0, np.float64)
        prev_vec, cur_vec = prev_rate, cur_rate
    if _njit is not None:
        dummy_anchor = np.empty((0, 3), np.float32)
        return _assign_numba(
            np.ascontiguousarray(distances, np.float64),
            np.ascontiguousarray(neighbors, np.int64),
            np.ascontiguousarray(prev_rgb, np.float32),
            np.ascontiguousarray(current.rgb, np.float32),
            np.ascontiguousarray(anchor_rgb, np.float32) if anchor_rgb is not None else dummy_anchor,
            anchor_rgb is not None,
            np.ascontiguousarray(prev_vec, np.float64),
            np.ascontiguousarray(cur_vec, np.float64),
            np.ascontiguousarray(prev_moving, np.bool_),
            np.ascontiguousarray(moving, np.bool_),
            np.ascontiguousarray(speed, np.float64),
            np.ascontiguousarray(prev_speed, np.float64),
            np.ascontiguousarray(velocity_limit, np.float64),
            studio_frame_step is not None,
            float(radius),
            float(static_radius) if static_radius is not None else 0.0,
            static_radius is not None,
            float(scale),
            float(color_tolerance)).astype(np.intp, copy=False)
    used = np.zeros(len(prev_xyz),dtype=bool)
    closest = np.full(len(prev_xyz),np.inf)
    earliest = np.full(len(prev_xyz),len(matched),dtype=np.intp)
    pending = np.arange(len(matched),dtype=np.intp)
    for rank in range(neighbors.shape[1]):
        possible = neighbors[pending,rank]
        in_range = possible < len(prev_xyz)
        pending, possible = pending[in_range],possible[in_range]
        available = ~used[possible]
        rows,owners = pending[available],possible[available]
        same_motion = moving[rows] == prev_moving[owners]
        if static_radius is not None:
            same_motion &= distances[rows,rank] <= np.where(moving[rows],radius,static_radius)
        same_color = np.abs(prev_rgb[owners]-current.rgb[rows]).max(axis=1) <= color_tolerance
        if anchor_rgb is not None:
            same_color &= np.abs(anchor_rgb[owners]-current.rgb[rows]).max(axis=1) <= color_tolerance
        agreed = same_motion & same_color
        rows,owners = rows[agreed],owners[agreed]
        if studio_frame_step is None:
            nearby = np.linalg.norm(prev_step[owners]-cur_step[rows],axis=1) <= velocity_limit[rows]
        else:
            tolerance = np.maximum(.4*scale,.5*np.maximum(prev_speed[owners],speed[rows]))
            nearby = np.linalg.norm(prev_rate[owners]-cur_rate[rows],axis=1) <= tolerance
        rows,owners = rows[nearby],owners[nearby]

        # Each owner touched by the reductions has a winner and is retired
        # from this assignment. Equal distances favor the earlier input row.
        distance = distances[rows,rank]
        np.minimum.at(closest,owners,distance)
        nearest = distance == closest[owners]
        rows,owners = rows[nearest],owners[nearest]
        np.minimum.at(earliest,owners,rows)
        wins = rows == earliest[owners]
        matched[rows[wins]] = owners[wins]
        used[owners[wins]] = True
        pending = pending[matched[pending] < 0]
    return matched


def changed_voxel_colors(predicted, previous_rgb, anchor_rgb, current, voxel, tolerance=15/255):
    """Detect Studio's same-voxel appearance split for unmatched static runs."""
    result = np.zeros(len(predicted),bool)
    if not len(predicted) or not len(current.xyz):
        return result
    cur_cells = np.floor(current.xyz / voxel).astype(np.int64) + (1 << 20)
    pred_cells = np.floor(predicted / voxel).astype(np.int64) + (1 << 20)
    if ((cur_cells >= 0).all() and (cur_cells < (1 << 21)).all()
            and (pred_cells >= 0).all() and (pred_cells < (1 << 21)).all()):
        keys = (cur_cells[:, 0] << 42) | (cur_cells[:, 1] << 21) | cur_cells[:, 2]
        query = (pred_cells[:, 0] << 42) | (pred_cells[:, 1] << 21) | pred_cells[:, 2]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
    else:
        key_type = np.dtype([("x",np.int64),("y",np.int64),("z",np.int64)])
        keys = np.ascontiguousarray(cur_cells - (1 << 20)).view(key_type).reshape(-1)
        order = np.argsort(keys,kind="stable")
        sorted_keys = keys[order]
        query = np.ascontiguousarray(pred_cells - (1 << 20)).view(key_type).reshape(-1)
    positions = np.searchsorted(sorted_keys,query)
    safe = np.minimum(positions,len(order)-1)
    present = (positions < len(order)) & (sorted_keys[safe] == query)
    color = current.rgb[order[safe]]
    result[present] = ((np.abs(color[present]-previous_rgb[present]).max(axis=1) > tolerance)
                       | (np.abs(color[present]-anchor_rgb[present]).max(axis=1) > tolerance))
    return result


def infer_temporal_velocity(frames, voxel, persist=None):
    """Estimate velocity with at most two adjacent position-only owner clouds."""
    sequence = iter(frames)
    a = next(sequence,None)
    if a is None:
        return 0

    def finish(index, frame, total, count):
        frame.velocity[:] = total/np.maximum(count,1)[:,None]
        if frame.exposure_times is not None:
            frame.xyz += frame.velocity*(frame.time-frame.exposure_times)[:,None]
        if persist is not None:
            persist(index,frame)
        return int(np.count_nonzero(count))

    scale = voxel/.651134
    total_a = np.zeros_like(a.velocity)
    count_a = np.zeros(len(a.xyz),dtype=np.int32)
    corrected = index = 0
    for index,b in enumerate(sequence,1):
        dt = b.time-a.time
        if not dt > 0:
            raise ValueError("Position-only owner frames must be chronological")
        forward = assign(a.xyz,a.rgb,a.velocity,b,dt,2.25*voxel,scale)
        reverse = assign(b.xyz,b.rgb,b.velocity,a,dt,2.25*voxel,scale)
        dest = np.flatnonzero(forward >= 0)
        src = forward[dest]
        reciprocal = reverse[src] == dest
        src,dest = src[reciprocal],dest[reciprocal]
        delta = b.xyz[dest]-a.xyz[src]
        elapsed = np.full(len(src),dt) if a.exposure_times is None else b.exposure_times[dest]-a.exposure_times[src]
        moving = (elapsed > 0.) & (np.linalg.norm(delta,axis=1) >= .4*scale)
        moving &= (np.abs(delta) <= 65504.*elapsed[:,None]).all(axis=1)
        src,dest = src[moving],dest[moving]
        velocity = delta[moving]/elapsed[moving,None]
        total_a[src] += velocity
        count_a[src] += 1
        total_b = np.zeros_like(b.velocity)
        count_b = np.zeros(len(b.xyz),dtype=np.int32)
        total_b[dest] += velocity
        count_b[dest] += 1
        corrected += finish(index-1,a,total_a,count_a)
        a, total_a, count_a = b, total_b, count_b
    return corrected + finish(index,a,total_a,count_a)


if _njit is not None:
    @_njit(parallel=True, cache=True)
    def _linear_rgb_numba(rgb):
        n = rgb.shape[0]
        out = np.empty((n, 3), np.float32)
        for i in _prange(n):
            for c in range(3):
                v = float(rgb[i, c])
                if v <= 0.04045:
                    out[i, c] = np.float32(v / 12.92)
                else:
                    out[i, c] = np.float32(((v + 0.055) / 1.055) ** 2.4)
        return out

    @_njit(parallel=True, cache=True)
    def _srgb_numba(rgb):
        n = rgb.shape[0]
        out = np.empty((n, 3), np.float32)
        for i in _prange(n):
            for c in range(3):
                v = float(rgb[i, c])
                if v <= 0.0031308:
                    out[i, c] = np.float32(12.92 * v)
                else:
                    if v < 0.0:
                        v = 0.0
                    out[i, c] = np.float32(1.055 * (v ** (1.0 / 2.4)) - 0.055)
        return out


def _linear_rgb(rgb):
    if _njit is not None and isinstance(rgb, np.ndarray) and rgb.ndim == 2 and rgb.shape[1] == 3 and len(rgb) >= 4096:
        return _linear_rgb_numba(np.ascontiguousarray(rgb, np.float32))
    value = np.asarray(rgb, np.float64)
    return np.where(value <= .04045, value/12.92, ((value+.055)/1.055)**2.4).astype(np.float32)


def _srgb(rgb):
    if _njit is not None and isinstance(rgb, np.ndarray) and rgb.ndim == 2 and rgb.shape[1] == 3 and len(rgb) >= 4096:
        return _srgb_numba(np.ascontiguousarray(rgb, np.float32))
    value = np.asarray(rgb, np.float64)
    return np.where(value <= .0031308, 12.92*value, 1.055*np.maximum(value,0)**(1/2.4)-.055).astype(np.float32)


def voxel_runs(frames, timeline, step, tolerance):
    size = len(timeline.keys)
    active = np.zeros(size,bool)
    start, count = np.zeros((2,size),np.int32)
    xyz, color, anchor, previous = np.zeros((4,size,3),np.float32)
    stamps = timeline.stamps

    def close(ids, end):
        active[ids] = False
        begin = stamps[start[ids]]
        center = ((begin+stamps[end])*1.5).astype(np.float32)/3
        variance = ((stamps[end]-begin+step)*1.5)**2/(-2*np.log(.05))
        variance[(start[ids]==0)&(end==len(stamps)-1)] = 1.5**2/(-2*np.log(.99))
        avg = color[ids]
        rgb = np.where(avg <= .0031308, 12.92*avg, 1.055*np.maximum(avg,0)**(1/2.4)-.055)
        return Trajectories(xyz[ids],rgb,np.zeros((len(ids),3),np.float32),
                            center,np.sqrt(variance.astype(np.float32))/3,count[ids])

    for index, frame in enumerate(frames):
        timeline.advance(index,frame)
        ids, valid = timeline.lookup(frame.xyz)
        if not valid.all() or len(np.unique(ids))!=len(ids):
            raise ValueError("Voxel matching requires one observation per spatial cell")
        ended = np.flatnonzero(active & timeline.current_empty)
        if len(ended): yield close(ended,index-1)
        changed = active[ids] & ((abs(frame.rgb-anchor[ids]).max(1)>tolerance)
                                 | (abs(frame.rgb-previous[ids]).max(1)>tolerance))
        if changed.any():
            yield close(ids[changed],index-1)
            timeline.last_empty[ids[changed]] = index-1
        fresh = ~active[ids]
        new = ids[fresh]
        start[new] = timeline.last_empty[new]+1
        anchor[new] = frame.rgb[fresh]
        count[new] = 0
        weights = count[ids,None].astype(np.float32)
        xyz[ids] = (xyz[ids]*weights+frame.xyz)/(weights+1)
        rgb = frame.rgb
        linear = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        color[ids] = (color[ids]*weights+linear)/(weights+1)
        count[ids] += 1
        previous[ids] = rgb
        active[ids] = True
    yield close(np.flatnonzero(active),len(stamps)-1)


def retired_trajectories(frames, voxel, step, empty_evidence=None,
                         dynamic_voxel_scale=1., static_voxel_scale=1., position_only=False, settings=InitSettings()):
    """Yield completed tracks in retirement order as they leave the active set."""
    if settings.matching == "voxel":
        if not position_only or not hasattr(empty_evidence,"lookup"):
            raise ValueError("Voxel matching requires position-only initialization with occupancy retirement")
        yield from voxel_runs(frames,empty_evidence,step,settings.color_tolerance)
        return
    previous = None
    indexed = hasattr(empty_evidence,"current_rows")
    radius, scale = settings.matching_radius*voxel*dynamic_voxel_scale, voxel/.651134
    static_radius = max(settings.matching_radius*voxel*static_voxel_scale, .85*voxel*static_voxel_scale)
    stamps = frames.stamps if hasattr(frames,"stamps") else [frame.time for frame in frames]
    first_stamp, final_stamp = stamps[0],stamps[-1]

    def close(mask, end=None):
        begin = first[mask]
        end = last[mask] if end is None else end
        if empty_evidence is not None:
            single = count[mask] < 2
            if single.any():
                begin = np.where(single, last[mask], begin)
                end = np.where(single, last[mask], end)
        stamp = (begin+end)*.5
        if empty_evidence is None:
            duration = np.minimum(1.,np.maximum(step*2,(end-begin+step)*.5))
        else:
            # Studio stores temporal variance in its 0..3 model clock.
            # Convert its sigma to this manifest's 0..1 clock.
            variance = ((end-begin+step)*1.5)**2/(-2*np.log(.05))
            full = (begin <= first_stamp+1e-6) & (end >= final_stamp-1e-6) & (count[mask] >= max(2, len(stamps)//2))
            variance[full] = 1.5**2/(-2*np.log(.99))
            duration = np.maximum(1e-4, np.sqrt(variance.astype(np.float32))/3)
            stamp = (stamp*3).astype(np.float32)/3
        if position_only:
            fitted = xyz[mask]
        else:
            fitted = (xyz[mask] + velocity[mask]*(stamp-reference[mask])[:,None]).astype(np.float32)
        return Trajectories(fitted,
                                   (_srgb(linear_rgb[mask]) if empty_evidence is not None else rgb[mask]).astype(np.float32, copy=False),
                                   velocity[mask],
                                   stamp.astype(np.float32, copy=False),
                                   duration.astype(np.float32, copy=False), count[mask], stationary[mask])

    for frame_index, frame in enumerate(frames):
        if hasattr(empty_evidence,"advance"):
            empty_evidence.advance(frame_index,frame)
        frame_lookup = None
        if hasattr(empty_evidence, "lookup"):
            frame_lookup = empty_evidence.lookup(frame.xyz)
        if indexed:
            cell_now = frame_lookup[0].copy()
        count_now = np.ones(len(frame.xyz),dtype=np.int32)
        xyz_now, rgb_now, velocity_now = frame.xyz.copy(), frame.rgb.copy(), frame.velocity.copy()
        known_now = frame.motion_known.copy() if frame.motion_known is not None else np.ones(len(frame.xyz), bool)
        stationary_now = known_now & (np.linalg.norm(velocity_now*step, axis=1) < .4*voxel)
        linear_now = None
        if empty_evidence is not None:
            color = frame.rgb
            linear_now = (np.where(color <= .04045, color/12.92, ((color+.055)/1.055)**2.4)
                          if previous is None else _linear_rgb(color))
        anchor_now = frame.rgb.copy()
        seed_now = frame.xyz.copy() if empty_evidence is not None else None
        first_now = (empty_evidence.start_times(frame_index,frame.xyz,frame.velocity,frame.time)
                     if hasattr(empty_evidence,"start_times") else np.full(len(frame.xyz),frame.time))
        last_now = np.full(len(frame.xyz),frame.time)
        reference_now = last_now.copy()
        if previous is not None:
            dt = frame.time-previous
            if not dt > 0:
                raise ValueError("Trajectory owner frames must be chronological")
            if empty_evidence is not None and len(xyz) and len(frame.xyz):
                bound = settings.matching_radius * voxel if position_only else max(radius, static_radius)
                predicted = xyz if position_only else xyz + (velocity*step).astype(np.float32)*np.rint((frame.time-reference)/step).astype(np.float32)[:,None]
                last_empty = np.full(len(frame.xyz), -np.inf)
                if frame_lookup is not None:
                    ids, valid = frame_lookup
                    indices = empty_evidence.last_empty[ids[valid]]
                    last_empty[valid] = np.where(indices >= 0, np.asarray(stamps)[indices], -np.inf)
                if position_only:
                    matching = match_static(frame,xyz,rgb,seed_xyz,anchor,last,last_empty,stamps,bound,settings.color_tolerance)
                else:
                    distance, neighbors = _radius_knn(predicted, frame.xyz, min(32, len(xyz)), bound)
                    valid_rows = np.flatnonzero(distance[:, 0] <= bound)
                    order = valid_rows[np.argsort(distance[valid_rows, 0], kind="stable")]
                    rate, previous_rate = ((v*step).astype(np.float32) for v in (frame.velocity, velocity))
                    rate_speed = np.sqrt((rate * rate).sum(axis=1))
                    prev_rate_speed = np.sqrt((previous_rate * previous_rate).sum(axis=1))
                    matching = _claim_motion(order, neighbors, distance, frame.rgb, rgb, anchor,
                                             rate_speed, prev_rate_speed,
                                             rate, previous_rate, known_now, known, last, last_empty, .4*voxel,
                                             radius, static_radius, settings.color_tolerance)
            else:
                matching = assign(xyz + velocity*(previous-reference)[:,None],rgb,velocity,
                                  frame,dt,radius,scale,anchor if empty_evidence is not None else None,
                                  step if empty_evidence is not None else None,static_radius,
                                  voxel=voxel if empty_evidence is not None else None, color_tolerance=settings.color_tolerance)
            accepted = matching >= 0
            old = matching[accepted]
            retired = np.ones(len(xyz),dtype=bool)
            retired[old] = False
            if empty_evidence is None:
                yield close(retired)
            else:
                # Studio leaves an unmatched run open when depth supplies no
                # evidence. Only measured free space can retire it.
                missing = np.flatnonzero(retired)
                predicted = xyz[missing] if position_only else xyz[missing]+velocity[missing]*(frame.time-reference[missing])[:,None]
                empty = empty_evidence(frame_index,predicted,velocity[missing],frame.time)
                if empty.shape != (len(missing),):
                    raise ValueError("Occupancy evidence must return one vote per missing trajectory")
                moving_missing = np.zeros(len(missing),bool) if position_only else np.linalg.norm(velocity[missing]*step,axis=1) >= .4*voxel
                if indexed and len(frame.xyz):
                    rows = empty_evidence.current_rows[cells[missing]]
                    compare = np.flatnonzero((rows>=0) & ~empty & ~moving_missing)
                    colors = frame.rgb[rows[compare]]
                    changed = np.zeros(len(missing),bool)
                    changed[compare] = ((abs(colors-rgb[missing[compare]]).max(1)>settings.color_tolerance)
                                        | (abs(colors-anchor[missing[compare]]).max(1)>settings.color_tolerance))
                else:
                    changed = changed_voxel_colors(seed_xyz[missing],rgb[missing],anchor[missing],frame,voxel,settings.color_tolerance)
                # Studio closes moving runs at their last observation. Only
                # stationary runs can bridge unknown depth to a later frame.
                if hasattr(empty_evidence, "mark_changed"):
                    changed_ids = empty_evidence.mark_changed(frame_index, seed_xyz[missing[changed & ~empty & ~moving_missing]])
                    if len(changed_ids):
                        ids, valid = frame_lookup
                        reset = ~accepted & valid & np.isin(ids, changed_ids)
                        empty_evidence.backdated -= np.count_nonzero(first_now[reset] < frame.time)
                        first_now[reset] = frame.time
                single_missing = count[missing] < 2
                stale_missing = (frame.time - last[missing]) > 3.5*step
                transient_stale = stale_missing & (count[missing] < max(2, len(stamps)//2))
                close_missing = empty | moving_missing | changed | single_missing | transient_stale
                ended = missing[close_missing]
                ended_mask = np.zeros(len(xyz),bool)
                ended_mask[ended] = True
                end = np.where((moving_missing | single_missing | transient_stale)[close_missing],last[ended],previous)
                yield close(ended_mask,end)
            n = count[old]
            weight = 1./(1+n)
            if empty_evidence is None:
                new_reference = reference[old]+(frame.time-reference[old])*weight
                rgb_now[accepted] = rgb[old]+(frame.rgb[accepted]-rgb[old])*weight[:,None]
            else:
                new_reference = reference[old]+(frame.time-reference[old])*weight
                samples = n.astype(np.float32)[:, None]
                linear_now[accepted] = (linear_rgb[old]*samples + linear_now[accepted])/(samples+1)
            known_now[accepted] &= known[old]
            stationary_now[accepted] &= stationary[old]
            if empty_evidence is not None:
                if position_only:
                    xyz_now[accepted] = (xyz[old]*samples + frame.xyz[accepted])/(samples+1)
                else:
                    old_at_new = xyz[old]+velocity[old]*(new_reference-reference[old])[:,None]
                    obs_at_new = frame.xyz[accepted]+frame.velocity[accepted]*(new_reference-frame.time)[:,None]
                    xyz_now[accepted] = (old_at_new*samples + obs_at_new)/(samples+1)
                    averaged = ((velocity[old]*step).astype(np.float32)*samples
                                + (frame.velocity[accepted]*step).astype(np.float32))/(samples+1)
                    velocity_now[accepted] = averaged.astype(np.float64)/step
            else:
                velocity_now[accepted] = velocity[old]+(frame.velocity[accepted]-velocity[old])*weight[:,None]
                old_at_new = xyz[old]+velocity[old]*(new_reference-reference[old])[:,None]
                obs_at_new = frame.xyz[accepted]+frame.velocity[accepted]*(new_reference-frame.time)[:,None]
                xyz_now[accepted] = old_at_new+(obs_at_new-old_at_new)*weight[:,None]
            anchor_now[accepted] = anchor[old] if empty_evidence is not None else frame.rgb[accepted]
            first_now[accepted], reference_now[accepted], count_now[accepted] = first[old],new_reference,n+1
            if empty_evidence is not None:
                keep = missing[~close_missing]
                seed_now[accepted] = seed_xyz[old]
                # Retain surviving runs in pool order, followed by new observations in input order.
                surviving = np.flatnonzero(~ended_mask)
                n_surv = len(surviving)
                unaccepted = np.flatnonzero(~accepted)
                n_out_total = n_surv + len(unaccepted)
                is_old = np.zeros(len(xyz), dtype=bool)
                is_old[old] = True
                surv_from_old = is_old[surviving]
                old_to_acc = np.empty(len(xyz), dtype=np.intp)
                old_to_acc[old] = np.flatnonzero(accepted)
                surv_old_src = old_to_acc[surviving[surv_from_old]]
                surv_old_dst = np.flatnonzero(surv_from_old)
                surv_keep_dst = np.flatnonzero(~surv_from_old)
                surv_keep_src = surviving[~surv_from_old]
                def compact(current, previous_values):
                    out = np.empty((n_out_total,) + current.shape[1:], dtype=current.dtype)
                    out[surv_old_dst] = current[surv_old_src]
                    out[surv_keep_dst] = previous_values[surv_keep_src]
                    out[n_surv:] = current[unaccepted]
                    return out
                xyz_now, rgb_now, linear_now, seed_now, anchor_now, velocity_now = (
                    compact(a, b) for a, b in ((xyz_now, xyz), (rgb_now, rgb), (linear_now, linear_rgb),
                    (seed_now, seed_xyz), (anchor_now, anchor), (velocity_now, velocity)))
                if indexed:
                    cell_now[accepted] = cells[old]
                    cell_now = compact(cell_now,cells)
                known_now, stationary_now = compact(known_now, known), compact(stationary_now, stationary)
                first_now, last_now, reference_now, count_now = (
                    compact(a, b) for a, b in ((first_now, first), (last_now, last),
                                               (reference_now, reference), (count_now, count)))
        if indexed:
            cells = cell_now
        known, stationary = known_now, stationary_now
        seed_xyz = seed_now
        linear_rgb = linear_now
        xyz, rgb, velocity, anchor = xyz_now,rgb_now,velocity_now,anchor_now
        first, last, reference, count = first_now,last_now,reference_now,count_now
        previous = frame.time
    if empty_evidence is None:
        yield close(np.ones(len(xyz),dtype=bool))
    else:
        yield close(np.ones(len(xyz),dtype=bool),last)


def merge(frames, voxel, step, empty_evidence=None,
          dynamic_voxel_scale=1., static_voxel_scale=1., position_only=False, settings=InitSettings()):
    """Merge consecutive verified observations around their temporal midpoint."""
    output = list(retired_trajectories(frames,voxel,step,empty_evidence,
                                       dynamic_voxel_scale,static_voxel_scale,position_only,settings))
    return Trajectories(*(np.concatenate([getattr(row,key) for row in output])
                          for key in Trajectories.__dataclass_fields__))


def limit_trajectories(cloud, limit, motion_step=None, voxel=1.):
    """Conserve moving tracks first, then clip-long static background, then short-lived static."""
    count = len(cloud.xyz)
    if not limit or count <= limit:
        return cloud
    order = np.argsort(cloud.time,kind="stable")
    moving = (np.linalg.norm(cloud.velocity[order]*motion_step,axis=1) >= .4*voxel
              if motion_step is not None else np.any(cloud.velocity[order] != 0,axis=1))
    if motion_step is not None:
        clip_static = (~moving) & (cloud.duration[order] >= 2.5)
        moving_group = order[moving]
        static_group = order[clip_static]
        short_group = order[(~moving) & (~clip_static)]
        if len(moving_group) or (len(static_group) and len(short_group)):
            static_floor = min(len(static_group), max(1, limit // 4)) if len(static_group) else 0
            moving_quota = min(len(moving_group), limit - static_floor)
            rem = limit - moving_quota
            static_quota = 0
            short_quota = 0
            if len(static_group) and len(short_group):
                static_quota = min(len(static_group), max(static_floor, rem - rem // 3))
                short_quota = min(len(short_group), rem - static_quota)
                if static_quota + short_quota < rem:
                    static_quota = min(len(static_group), rem - short_quota)
            elif len(static_group):
                static_quota = min(len(static_group), rem)
            else:
                short_quota = min(len(short_group), rem)
            if moving_quota + static_quota + short_quota < limit:
                moving_quota = min(len(moving_group), limit - static_quota - short_quota)
            selected = np.sort(np.concatenate([
                group[np.arange(quota,dtype=np.int64)*len(group)//quota]
                for group,quota in ((moving_group, moving_quota), (static_group, static_quota), (short_group, short_quota))
                if quota
            ]))
            return Trajectories(*(getattr(cloud,key)[selected] for key in Trajectories.__dataclass_fields__))
    groups = (order[moving],order[~moving])
    moving_limit,static_limit = trajectory_quotas(len(groups[0]),len(groups[1]),limit)
    selected = np.sort(np.concatenate([
        group[np.arange(quota,dtype=np.int64)*len(group)//quota]
        for group,quota in zip(groups,(moving_limit,static_limit)) if quota
    ]))
    return Trajectories(*(getattr(cloud,key)[selected] for key in Trajectories.__dataclass_fields__))


def trajectory_quotas(moving, static, limit):
    count = moving+static
    if not limit or count <= limit:
        return moving,static
    moving_limit = (limit*moving+count//2)//count
    if limit > 1 and moving and static:
        moving_limit = min(limit-1,max(1,moving_limit))
    return moving_limit,limit-moving_limit


def correct_owner_velocity_fast(x, velocity, rgb, support, next_x, next_rgb, next_support, scale=1.):
    """GPU-accelerated frame-to-frame velocity refinement matching knn_after.correct_owner_velocity."""
    try:
        import torch
    except ImportError:
        return correct_owner_velocity(x, velocity, rgb, support, next_x, next_rgb, next_support, scale=scale)
    if not torch.cuda.is_available() or len(next_x) < 16384:
        return correct_owner_velocity(x, velocity, rgb, support, next_x, next_rgb, next_support, scale=scale)

    x_np = np.ascontiguousarray(x, dtype=np.float32)
    v_np = np.ascontiguousarray(velocity, dtype=np.float32)
    rgb_np = np.ascontiguousarray(rgb, dtype=np.float32)
    nx_np = np.ascontiguousarray(next_x, dtype=np.float32)
    nrgb_np = np.ascontiguousarray(next_rgb, dtype=np.float32)
    sup_np = np.asarray(support, dtype=bool)
    ns_np = np.asarray(next_support, dtype=bool)

    result = v_np.copy()
    changed = np.zeros(len(x_np), dtype=bool)
    rad = 2. * float(scale)
    rad2 = rad * rad
    disp2 = (5. * float(scale)) ** 2
    color_tol = 45. / 255.
    bound = float(1 << 20) * rad

    with torch.inference_mode():
        v_all = torch.as_tensor(v_np, device="cuda", dtype=torch.float32)
        speed_mask = (v_all * v_all).sum(dim=1) > float((.1 * scale) ** 2)
        if not bool(sup_np.all()):
            speed_mask &= torch.as_tensor(sup_np, device="cuda", dtype=torch.bool)
        ids_t = torch.nonzero(speed_mask).flatten()
        if ids_t.numel() == 0:
            return result, changed
        if bool(ns_np.all()):
            nx_t = torch.as_tensor(nx_np, device="cuda", dtype=torch.float32)
            nrgb_t = torch.as_tensor(nrgb_np, device="cuda", dtype=torch.float32)
        else:
            valid_next = np.flatnonzero(ns_np)
            if not len(valid_next):
                return result, changed
            nx_t = torch.as_tensor(nx_np[valid_next], device="cuda", dtype=torch.float32)
            nrgb_t = torch.as_tensor(nrgb_np[valid_next], device="cuda", dtype=torch.float32)
        x_t = torch.as_tensor(x_np, device="cuda", dtype=torch.float32).index_select(0, ids_t)
        v_t = v_all.index_select(0, ids_t)
        del v_all
        q_check = x_t + v_t
        if (bool((nx_t < -bound).any()) or bool((nx_t >= bound).any())
                or bool((q_check < -bound).any()) or bool((q_check >= bound).any())):
            return correct_owner_velocity(x, velocity, rgb, support, next_x, next_rgb, next_support, scale=scale)
        del q_check
        rgb_t = torch.as_tensor(rgb_np, device="cuda", dtype=torch.float32).index_select(0, ids_t)
        ids_np = ids_t.cpu().numpy()

        # Deduplicate dense target points on a 0.25*scale subgrid per color bin to keep cell occupancy bounded.
        sub = .25 * float(scale)
        sc = torch.floor(nx_t / sub).to(torch.int64) + (1 << 20)
        if bool((sc >= 0).all() and (sc < (1 << 21)).all()):
            skey = (sc[:, 0] << 42) | (sc[:, 1] << 21) | sc[:, 2]
            cb = (nrgb_t * (255. / 30.)).to(torch.int64).clamp_(0, 8)
            ckey = (cb[:, 0] * 81) + (cb[:, 1] * 9) + cb[:, 2]
            # Keep one representative per (subvoxel, color_bin) via sort + unique_consecutive
            sk_sorted, packed_order = (skey * 729 + ckey).sort()
            keep_rep = torch.ones_like(sk_sorted, dtype=torch.bool)
            keep_rep[1:] = sk_sorted[1:] != sk_sorted[:-1]
            rep = packed_order[keep_rep]
            nx_t = nx_t[rep]
            nrgb_t = nrgb_t[rep]

        cells = torch.floor(nx_t.double() / rad).to(torch.int64) + (1 << 20)
        keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
        sk, order = keys.sort()
        nx_s = nx_t[order].contiguous()
        nrgb_s = nrgb_t[order].contiguous()
        uk, cnt = torch.unique_consecutive(sk, return_counts=True)

        lib = _load_blitz_knn()
        if lib is not None:
            n_cells = int(uk.numel())
            cell_ends = cnt.cumsum(0, dtype=torch.int32)
            cell_starts = cell_ends - cnt.to(torch.int32)
            cap = 16
            while cap < n_cells * 2:
                cap <<= 1
            mask = cap - 1
            ht_keys = torch.full((cap,), -1, device="cuda", dtype=torch.int64)
            ht_starts = torch.empty((cap,), device="cuda", dtype=torch.int32)
            ht_ends = torch.empty((cap,), device="cuda", dtype=torch.int32)
            stream = int(torch.cuda.current_stream().cuda_stream)
            err = lib.blitz_build_cell_hash_cuda(
                uk.data_ptr(), cell_starts.data_ptr(), cell_ends.data_ptr(), n_cells,
                ht_keys.data_ptr(), ht_starts.data_ptr(), ht_ends.data_ptr(), mask, stream)
            if err == 0:
                m = len(ids_np)
                out_vel = torch.empty((m, 3), device="cuda", dtype=torch.float32)
                out_chg = torch.empty((m,), device="cuda", dtype=torch.uint8)
                err = lib.blitz_correct_velocity_cuda(
                    nx_s.data_ptr(), nrgb_s.data_ptr(),
                    ht_keys.data_ptr(), ht_starts.data_ptr(), ht_ends.data_ptr(), mask,
                    x_t.data_ptr(), v_t.data_ptr(), rgb_t.data_ptr(), m,
                    1.0 / rad, float(rad2), float(disp2), float(color_tol * 3.0),
                    out_vel.data_ptr(), out_chg.data_ptr(), stream)
                if err == 0:
                    chg_mask = out_chg.bool()
                    chg_np = chg_mask.cpu().numpy()
                    if chg_np.any():
                        acc = ids_np[chg_np]
                        result[acc] = out_vel[chg_mask].cpu().numpy()
                        changed[acc] = True
                    return result, changed

        starts = torch.cat((cnt.new_zeros(1), cnt.cumsum(0)[:-1]))
        off = torch.tensor([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
                           device="cuda", dtype=torch.int64)

        chunk = 131_072
        for start in range(0, len(ids_np), chunk):
            stop = min(len(ids_np), start + chunk)
            m = stop - start
            xq = x_t[start:stop]
            vq = v_t[start:stop]
            rq = rgb_t[start:stop]
            q = xq + vq
            qc = torch.floor(q / rad).to(torch.int64) + (1 << 20)
            nc = qc[:, None, :] + off[None, :, :]
            nk = (nc[..., 0] << 42) | (nc[..., 1] << 21) | nc[..., 2]
            idx = torch.searchsorted(uk, nk)
            safe = idx.clamp_max(len(uk) - 1)
            hit = (idx < len(uk)) & (uk[safe] == nk)
            if not bool(hit.any()):
                continue
            qi, ni_off = torch.nonzero(hit, as_tuple=True)
            cell_ids = safe[qi, ni_off]
            c_cnt = cnt[cell_ids].clamp_max(16)
            c_start = starts[cell_ids]
            total = int(c_cnt.sum())
            if not total:
                continue
            q_rep = torch.repeat_interleave(qi, c_cnt)
            # Local offset within each cell: arange(total) - cumsum_start
            c_end = c_cnt.cumsum(0)
            c_base = c_end - c_cnt
            local = torch.arange(total, device="cuda", dtype=torch.int64) - torch.repeat_interleave(c_base, c_cnt)
            t_idx = torch.repeat_interleave(c_start, c_cnt) + local

            diff = nx_s[t_idx] - q[q_rep]
            d2 = (diff * diff).sum(1)
            delta = nx_s[t_idx] - xq[q_rep]
            ok = (d2 < rad2) & ((nrgb_s[t_idx] - rq[q_rep]).abs().mean(1) < color_tol) & ((delta * delta).sum(1) < disp2)
            if not bool(ok.any()):
                continue
            q_ok = q_rep[ok]
            d2_ok = d2[ok]
            delta_ok = delta[ok]
            best_d2 = torch.full((m,), rad2, device="cuda", dtype=torch.float32)
            best_d2.scatter_reduce_(0, q_ok, d2_ok, reduce="amin", include_self=True)
            win = d2_ok == best_d2[q_ok]
            q_win = q_ok[win]
            d_win = delta_ok[win]
            out_chunk = vq.clone()
            out_chunk[q_win] = d_win
            has_win = torch.zeros((m,), device="cuda", dtype=torch.bool)
            has_win[q_win] = True
            has_np = has_win.cpu().numpy()
            if has_np.any():
                acc = ids_np[start:stop][has_np]
                result[acc] = out_chunk[has_win].cpu().numpy()
                changed[acc] = True

    return result, changed


def correct_trajectory_interval(cloud, ids, current, following, scale):
    dt = following.time-current.time
    support = np.ones(len(current.xyz),dtype=bool)
    next_support = np.ones(len(following.xyz),dtype=bool)
    original = current.velocity*dt
    corrected, changed = correct_owner_velocity(
        current.xyz,original,current.rgb,support,following.xyz,following.rgb,next_support,scale=scale)
    count = int(changed.sum())
    if not len(ids) or not count:
        return count,0
    # Studio's attachment takes a uniform three-unit time domain. Map
    # this pair onto that domain so it uses the actual exposure cadence.
    units = dt/3
    updated, matched = attach_frame(
        cloud.xyz[ids],cloud.velocity[ids]*units,cloud.rgb[ids],
        (cloud.time[ids]-current.time)/units,0,2,current.xyz,original,corrected,
        current.rgb,support,scale=scale)
    velocity = updated/units
    matched &= (np.abs(velocity) <= 65504).all(axis=1)
    cloud.velocity[ids[matched]] = velocity[matched]
    return count,int(matched.sum())


def apply_knn_after(cloud, frames, voxel):
    """Apply Studio's owner KNN and attachment after trajectory merge."""
    scale = voxel/.651134
    stamps = np.array([frame.time for frame in frames])
    step = float(np.median(np.diff(stamps)))
    moving = np.linalg.norm(cloud.velocity*step,axis=1) >= .4*voxel
    order = np.argsort(cloud.time,kind="stable")
    boundaries = np.searchsorted(cloud.time[order], (stamps[1:]+stamps[:-1])*.5, side="right")
    counts = np.concatenate(([0],boundaries,[len(order)]))
    corrected_owners = attached = 0
    for i, (current, following) in enumerate(zip(frames, frames[1:])):
        corrected, updated = correct_trajectory_interval(
            cloud,order[counts[i]:counts[i+1]][moving[order[counts[i]:counts[i+1]]]],
            current,following,scale)
        corrected_owners += corrected
        attached += updated
    return corrected_owners, attached
