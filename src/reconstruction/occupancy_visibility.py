"""Studio-compatible observed-empty votes for timed reconstruction tracks.

Depth is camera-space, zero where unmeasured. A missing measurement is unknown,
not evidence that a track disappeared. The caller supplies only unmatched
tracks so the vectorized camera pass stays bounded.
"""

import warnings
from functools import lru_cache

import cv2
import numpy as np


def rasterize_raw_depth_group(xyz, cameras_arr, img_hw, max_dim=640, *, velocity=None, offsets=None):
    """Rasterize cached owners into camera-space depth, optionally at each exposure time."""
    h0, w0 = img_hw
    scale = min(1.0, max_dim / float(max(h0, w0)))
    w = max(8, int(round(w0 * scale)))
    h = max(8, int(round(h0 * scale)))
    num_cams = len(cameras_arr)
    if not len(xyz) or not num_cams:
        return np.zeros((num_cams, h, w), dtype=np.float32), scale
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None or not torch.cuda.is_available():
        warnings.warn("CUDA unavailable; using CPU occupancy depth rasterization.", RuntimeWarning)
    else:
        try:
            with torch.inference_mode():
                return _rasterize_cuda(torch, xyz, cameras_arr, h, w, scale, velocity, offsets), scale
        except torch.cuda.OutOfMemoryError:
            warnings.warn("CUDA out of memory; using CPU occupancy depth rasterization.", RuntimeWarning)
    out = np.zeros((num_cams, h, w), dtype=np.float32)
    for c in range(num_cams):
        fx, fy, cx, cy = cameras_arr[c, :4] * scale
        pose = cameras_arr[c, 4:].reshape(3, 4)
        points = xyz if velocity is None else xyz + velocity * offsets[c]
        cam_pts = points @ pose[:, :3].T + pose[:, 3]
        z = cam_pts[:, 2]
        valid = np.isfinite(z) & (z > 1e-4)
        if not valid.any():
            continue
        inv_z = 1.0 / np.maximum(z, 1e-4)
        u = cam_pts[:, 0] * inv_z * fx + cx
        v = cam_pts[:, 1] * inv_z * fy + cy
        valid &= (u >= 0.0) & (v >= 0.0) & (u < w - 0.5) & (v < h - 0.5)
        if not valid.any():
            continue
        px = np.clip(np.rint(u[valid]).astype(np.intp), 0, w - 1)
        py = np.clip(np.rint(v[valid]).astype(np.intp), 0, h - 1)
        buf = np.full(h * w, np.inf, dtype=np.float32)
        np.minimum.at(buf, py * w + px, z[valid])
        buf[~np.isfinite(buf)] = 0.0
        out[c] = buf.reshape(h, w)
    return out, scale


def _rasterize_cuda(torch, xyz, cameras_arr, h, w, scale, velocity=None, offsets=None):
    num_cams = len(cameras_arr)
    pts = torch.as_tensor(xyz, device="cuda", dtype=torch.float32)
    motion = torch.as_tensor(velocity, device="cuda", dtype=torch.float32) if velocity is not None else None
    cams = torch.as_tensor(cameras_arr, device="cuda", dtype=torch.float32)
    out = torch.zeros((num_cams, h, w), device="cuda", dtype=torch.float32)
    inf_val = float("inf")
    buf = torch.empty(h * w, device="cuda", dtype=torch.float32)
    for c in range(num_cams):
        fx, fy, cx, cy = (float(value)*scale for value in cameras_arr[c, :4])
        pose = cams[c, 4:].reshape(3, 4)
        points = pts if motion is None else pts + motion * float(offsets[c])
        cam_pts = points @ pose[:, :3].T + pose[:, 3]
        z = cam_pts[:, 2]
        valid = torch.isfinite(z) & (z > 1e-4)
        inv_z = z.clamp_min(1e-4).reciprocal()
        u = cam_pts[:, 0] * inv_z * fx + cx
        v = cam_pts[:, 1] * inv_z * fy + cy
        valid = valid & (u >= 0.0) & (v >= 0.0) & (u < float(w) - 0.5) & (v < float(h) - 0.5)
        selected = valid.nonzero(as_tuple=True)[0]
        px = u.index_select(0, selected).round().long().clamp_(0, w - 1)
        py = v.index_select(0, selected).round().long().clamp_(0, h - 1)
        idx = py * w + px
        buf.fill_(inf_val)
        buf.scatter_reduce_(0, idx, z.index_select(0, selected), reduce="amin", include_self=True)
        buf = torch.where(torch.isfinite(buf), buf, 0.0)
        out[c] = buf.reshape(h, w)
    return out.cpu().numpy()


def depth_spread(depth):
    """Relative 3x3 depth range; invalid neighborhoods cannot vote."""
    kernel = np.ones((3, 3), np.uint8)
    valid = np.isfinite(depth) & (depth > 0)
    far = cv2.dilate(np.where(valid, depth, 0), kernel)
    near = cv2.erode(np.where(valid, depth, np.finfo(np.float32).max), kernel)
    result = np.full(depth.shape, np.inf, np.float32)
    np.divide(far - near, np.maximum(depth, 1e-8), out=result, where=valid)
    return result


def _votes(xyz, velocity, offsets, depth, poses, intrinsics, spread,
           minimum, relative, clearance, edge_relative):
    n = len(xyz)
    clear_counts = np.zeros(n, np.uint16)
    _, height, width = depth.shape
    poses32 = np.ascontiguousarray(poses, np.float32)
    intrinsics32 = np.ascontiguousarray(intrinsics, np.float32)
    chunk = 131_072
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        xyz_s = xyz[start:stop]
        vel_s = None if velocity is None else velocity[start:stop]
        c_sub = clear_counts[start:stop]
        for c in range(len(depth)):
            point = xyz_s if vel_s is None else (xyz_s + vel_s * np.float32(offsets[c]))
            camera = point @ poses32[c, :, :3].T + poses32[c, :, 3]
            z = camera[:, 2]
            inv_z = np.reciprocal(np.maximum(z, np.float32(1e-8)))
            u = camera[:, 0] * inv_z * intrinsics32[c, 0, 0] + intrinsics32[c, 0, 2]
            v = camera[:, 1] * inv_z * intrinsics32[c, 1, 1] + intrinsics32[c, 1, 2]
            valid = (np.isfinite(z) & (z > 0) & np.isfinite(u) & np.isfinite(v)
                     & (u >= 1) & (v >= 1) & (u < width - 2) & (v < height - 2))
            if not valid.any():
                continue
            selected = np.flatnonzero(valid)
            px = np.rint(u[valid]).astype(np.intp)
            py = np.rint(v[valid]).astype(np.intp)
            target = depth[c, py, px]
            smooth = np.isfinite(target) & (target > 0) & (spread[c, py, px] < edge_relative)
            margin = np.maximum(relative * target, clearance)
            diff = target - z[valid]
            c_sub[selected[smooth & (diff > margin)]] += 1
    return clear_counts >= minimum


def _depth_spread_cuda(depth_t):
    """Relative 3x3 depth range on CUDA; invalid neighborhoods cannot vote."""
    import torch
    from torch.nn import functional as F
    valid = torch.isfinite(depth_t) & (depth_t > 0)
    far = F.max_pool2d(torch.where(valid, depth_t, 0.).unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
    big = torch.finfo(torch.float32).max
    near = -F.max_pool2d(-torch.where(valid, depth_t, big).unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
    spread = torch.full_like(depth_t, float("inf"))
    spread = torch.where(valid, (far - near) / depth_t.clamp_min(1e-8), spread)
    return spread


@lru_cache(maxsize=1)
def _visibility_kernel():
    try:
        from synth_visibility_bounds_cuda import visibility
    except ImportError:
        try:
            from synth_initialization_cuda import visibility
        except ImportError:
            return None
    return visibility


@lru_cache(maxsize=1)
def _blitz_votes_lib():
    import ctypes
    from pathlib import Path
    here = Path(__file__).resolve()
    for path in (
        here.with_name("blitz_knn.dll"),
        here.with_name("libblitz_knn.so"),
        here.parents[2] / "build" / "windows-cuda" / "engine" / "blitz_knn.dll",
    ):
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                lib.blitz_occupancy_votes_cuda.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                    ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                    ctypes.c_void_p, ctypes.c_void_p,
                ]
                lib.blitz_occupancy_votes_cuda.restype = ctypes.c_int
                return lib
            except OSError:
                return None
    return None


def _votes_cuda(xyz, velocity, offsets, depth, poses, intrinsics, spread,
                minimum, relative, clearance, edge_relative):
    """Batch the same Studio vote rule on the already active CUDA device (zero mid-loop sync)."""
    import torch
    with torch.inference_mode():
        points = xyz if isinstance(xyz, torch.Tensor) else torch.as_tensor(xyz, device="cuda", dtype=torch.float32)
        speeds = None if velocity is None else (velocity if isinstance(velocity, torch.Tensor) else torch.as_tensor(velocity, device="cuda", dtype=torch.float32))
        cameras = poses if isinstance(poses, torch.Tensor) else torch.as_tensor(poses, device="cuda", dtype=torch.float32)
        lenses = intrinsics if isinstance(intrinsics, torch.Tensor) else torch.as_tensor(intrinsics, device="cuda", dtype=torch.float32)
        measured = depth if isinstance(depth, torch.Tensor) else torch.as_tensor(depth, device="cuda", dtype=torch.float32)
        if measured.dtype != torch.float32:
            measured = measured.float()
        edges = spread if isinstance(spread, torch.Tensor) else (_depth_spread_cuda(measured) if spread is None else torch.as_tensor(spread, device="cuda", dtype=torch.float32))
        kernel = _visibility_kernel()
        if kernel is not None and (speeds is None or not np.any(offsets)):
            votes, boundary = kernel(points.contiguous(), measured, cameras.double(), lenses.double(), edges,
                                     minimum, relative, clearance, edge_relative)
            result = votes.cpu().numpy()
            rows = torch.nonzero(boundary).flatten()
            if len(rows):
                # Resolve borderline pixel rounding and thresholds using the reference CPU arithmetic.
                pts = points[rows].cpu().numpy()
                result[rows.cpu().numpy()] = _votes(pts, np.zeros_like(pts), np.zeros(len(cameras), np.float32),
                    measured.cpu().numpy(), cameras.float().cpu().numpy(), lenses.float().cpu().numpy(), edges.cpu().numpy(),
                    minimum, relative, clearance, edge_relative)
            return result
        blib = _blitz_votes_lib()
        if blib is not None:
            n = len(points)
            num_cams, height, width = measured.shape
            pts_c = points.contiguous()
            vel_c = speeds.contiguous() if speeds is not None else None
            off_t = torch.as_tensor(offsets, device="cuda", dtype=torch.float32).contiguous()
            cam_c = cameras.float().contiguous()
            lens_flat = torch.stack((lenses[:, 0, 0], lenses[:, 1, 1], lenses[:, 0, 2], lenses[:, 1, 2]), dim=1).float().contiguous()
            out_empty = torch.empty((n,), device="cuda", dtype=torch.uint8)
            stream = int(torch.cuda.current_stream().cuda_stream)
            err = blib.blitz_occupancy_votes_cuda(
                pts_c.data_ptr(), vel_c.data_ptr() if vel_c is not None else 0, off_t.data_ptr(),
                measured.contiguous().data_ptr(), edges.contiguous().data_ptr(),
                cam_c.data_ptr(), lens_flat.data_ptr(),
                n, num_cams, height, width, int(minimum),
                float(relative), float(clearance), float(edge_relative),
                out_empty.data_ptr(), stream)
            if err == 0:
                return out_empty.bool().cpu().numpy()
        n = len(points)
        clear_counts = torch.zeros(n, device="cuda", dtype=torch.int16)
        _, height, width = measured.shape
        # Process in chunks to bound peak temporary VRAM without any CPU-GPU sync per camera.
        chunk = 1_000_000
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            p_sub = points[start:stop]
            v_sub = None if speeds is None else speeds[start:stop]
            c_sub = clear_counts[start:stop]
            for c in range(len(measured)):
                world = p_sub if v_sub is None else (p_sub + v_sub * float(offsets[c]))
                camera = world @ cameras[c, :, :3].T + cameras[c, :, 3]
                z = camera[:, 2]
                inv_z = z.clamp_min(1e-8).reciprocal()
                u = camera[:, 0] * inv_z * lenses[c, 0, 0] + lenses[c, 0, 2]
                v = camera[:, 1] * inv_z * lenses[c, 1, 1] + lenses[c, 1, 2]
                valid = (torch.isfinite(z) & (z > 0) & torch.isfinite(u) & torch.isfinite(v)
                         & (u >= 1) & (v >= 1) & (u < width - 2) & (v < height - 2))
                px = torch.nan_to_num(u).round().long().clamp_(0, width - 1)
                py = torch.nan_to_num(v).round().long().clamp_(0, height - 1)
                target = measured[c, py, px]
                smooth = valid & torch.isfinite(target) & (target > 0) & (edges[c, py, px] < edge_relative)
                margin = (relative * target).clamp_min(clearance)
                diff = target - z
                c_sub.add_((smooth & (diff > margin)).to(torch.int16))

        return (clear_counts >= minimum).cpu().numpy()


def prepare_depth_group(depth, poses, intrinsics, offsets, backend="auto"):
    """Precompute and optionally upload depth + 3x3 spread once per exposure group."""
    depth_raw = np.ascontiguousarray(depth)
    poses_arr = np.ascontiguousarray(poses, np.float64)
    intrinsics_arr = np.ascontiguousarray(intrinsics, np.float64)
    offsets_arr = np.ascontiguousarray(offsets, np.float32)
    if backend != "cpu":
        try:
            import torch
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                cached_free = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
                depth_f32_bytes = depth_raw.size * 4
                needed = 3 * depth_f32_bytes + 128 * 1024 * 1024
                if backend == "cuda" or (free + cached_free) > needed:
                    if free <= needed and cached_free > 0:
                        torch.cuda.empty_cache()
                    with torch.inference_mode():
                        d_t = torch.as_tensor(depth_raw, device="cuda").float()
                        s_t = _depth_spread_cuda(d_t)
                        p_t = torch.as_tensor(poses_arr, device="cuda", dtype=torch.float32)
                        k_t = torch.as_tensor(intrinsics_arr, device="cuda", dtype=torch.float32)
                        return ("cuda", d_t, s_t, p_t, k_t, offsets_arr)
        except Exception:
            if backend == "cuda":
                raise
    depth_arr = np.ascontiguousarray(depth_raw, np.float32)
    spread = np.ascontiguousarray(np.stack([depth_spread(view) for view in depth_arr]))
    return ("cpu", depth_arr, spread, poses_arr, intrinsics_arr, offsets_arr)


def observed_empty_prepared(xyz, velocity, prepared, voxel,
                            *, minimum_cameras=2, relative=.02, clearance_voxels=2.25,
                            edge_relative=.05):
    """Run observed-empty check against a cached prepared depth group."""
    if not len(xyz):
        return np.zeros(0, bool)
    mode, depth, spread, poses, intrinsics, offsets = prepared
    if len(depth) < minimum_cameras:
        return np.zeros(len(xyz), bool)
    if mode == "cuda":
        return _votes_cuda(xyz, velocity, offsets, depth, poses, intrinsics, spread,
                           minimum_cameras, relative, clearance_voxels*voxel, edge_relative)
    xyz_np = xyz.cpu().numpy() if hasattr(xyz, "cpu") else np.ascontiguousarray(xyz, np.float32)
    vel_np = (None if velocity is None
              else (velocity.cpu().numpy() if hasattr(velocity, "cpu") else np.ascontiguousarray(velocity, np.float32)))
    return _votes(xyz_np, vel_np, offsets, depth, poses, intrinsics, spread,
                  minimum_cameras, relative, clearance_voxels*voxel, edge_relative)


def observed_empty(xyz, velocity, offsets, depth, poses, intrinsics, voxel,
                   *, minimum_cameras=2, relative=.02, clearance_voxels=2.25,
                   edge_relative=.05, backend="auto"):
    """Return points confirmed empty by at least ``minimum_cameras`` views.

    ``xyz`` is positioned at the group's reference time; ``offsets`` gives
    each camera exposure relative to that time in the velocity's units.
    """
    xyz = np.ascontiguousarray(xyz, np.float32)
    velocity = np.ascontiguousarray(velocity, np.float32)
    offsets = np.ascontiguousarray(offsets, np.float32)
    depth = np.ascontiguousarray(depth, np.float32)
    poses = np.ascontiguousarray(poses, np.float32)
    intrinsics = np.ascontiguousarray(intrinsics, np.float32)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or velocity.shape != xyz.shape
            or depth.ndim != 3 or poses.shape != (len(depth), 3, 4)
            or intrinsics.shape != (len(depth), 3, 3) or offsets.shape != (len(depth),)):
        raise ValueError("Invalid timed occupancy observation dimensions")
    if minimum_cameras < 1 or not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Invalid occupancy vote threshold or voxel size")
    if len(depth) < minimum_cameras or not len(xyz):
        return np.zeros(len(xyz), bool)
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError("Unknown occupancy visibility backend")
    if backend != "cpu":
        import torch
        cuda = torch.cuda.is_available()
        if backend == "auto" and cuda:
            free, _ = torch.cuda.mem_get_info()
            cuda = (len(xyz)*len(depth) >= 200_000
                    and free > 4*depth.nbytes + 256*len(xyz))
        if cuda:
            return _votes_cuda(xyz, velocity, offsets, depth, poses, intrinsics, None,
                               minimum_cameras, relative, clearance_voxels*voxel, edge_relative)
        if backend == "cuda":
            raise RuntimeError("CUDA occupancy visibility is unavailable")
    spread = np.ascontiguousarray(np.stack([depth_spread(view) for view in depth]))
    return _votes(xyz, velocity, offsets, depth, poses, intrinsics, spread,
                  minimum_cameras, relative, clearance_voxels*voxel, edge_relative)


def voxel_keys(xyz, voxel):
    """Studio's signed 21-bit coordinate packing for static voxel runs."""
    cells = np.floor(np.asarray(xyz)/voxel).astype(np.int64) + (1 << 20)
    if np.any(cells < 0) or np.any(cells >= (1 << 21)):
        raise ValueError("Occupancy voxel coordinate exceeds the supported grid")
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


class OccupancyTimeline:
    """Precompute Studio-style static voxel representatives and empty history."""

    def __init__(self, frames, voxel, step, test_empty):
        self.voxel = voxel
        self.step = step
        self.test_empty = test_empty
        self.stamps = np.asarray(frames.stamps if hasattr(frames,"stamps") else
                                 [frame.time for frame in frames],np.float64)
        self._rep_gpu = None
        use_gpu_init = False
        try:
            import torch
            use_gpu_init = torch.cuda.is_available() and len(frames) > 0
        except ImportError:
            torch = None
        if use_gpu_init:
            with torch.inference_mode():
                all_keys = []
                for frame in frames:
                    if len(frame.xyz):
                        pts_t = torch.as_tensor(frame.xyz, device="cuda", dtype=torch.float32)
                        cells_t = torch.floor(pts_t / float(voxel)).to(torch.int64) + (1 << 20)
                        if bool((cells_t >= 0).all() and (cells_t < (1 << 21)).all()):
                            k_t = (cells_t[:, 0] << 42) | (cells_t[:, 1] << 21) | cells_t[:, 2]
                            all_keys.append(torch.unique(k_t))
                        else:
                            raise ValueError("Occupancy voxel coordinate exceeds the supported grid")
                if all_keys:
                    unique_t = torch.unique(torch.cat(all_keys))
                    n_u = int(unique_t.numel())
                    sums_t = torch.zeros((n_u, 3), device="cuda", dtype=torch.float32)
                    cnt_t = torch.zeros((n_u,), device="cuda", dtype=torch.int32)
                    for frame in frames:
                        if len(frame.xyz):
                            pts_t = torch.as_tensor(frame.xyz, device="cuda", dtype=torch.float32)
                            cells_t = torch.floor(pts_t / float(voxel)).to(torch.int64) + (1 << 20)
                            k_t = (cells_t[:, 0] << 42) | (cells_t[:, 1] << 21) | cells_t[:, 2]
                            ids_t = torch.searchsorted(unique_t, k_t)
                            sums_t.index_add_(0, ids_t, pts_t)
                            cnt_t.index_add_(0, ids_t, torch.ones_like(ids_t, dtype=torch.int32))
                    rep_t = sums_t / cnt_t.clamp_min(1).to(torch.float32)[:, None]
                    self.keys = unique_t.cpu().numpy()
                    self.representatives = rep_t.cpu().numpy()
                    free, _ = torch.cuda.mem_get_info()
                    if free > self.representatives.nbytes * 2 + 256 * 1024 * 1024:
                        self._rep_gpu = rep_t
                else:
                    self.keys = np.empty(0, np.int64)
                    self.representatives = np.empty((0, 3), np.float32)
        else:
            unique = np.empty(0,np.int64)
            pending = []
            for frame in frames:
                if len(frame.xyz):
                    pending.append(np.unique(voxel_keys(frame.xyz,voxel)))
                if len(pending) >= 8:
                    unique = np.union1d(unique,np.concatenate(pending))
                    pending.clear()
            if pending:
                unique = np.union1d(unique,np.concatenate(pending))
            self.keys = unique
            sums = np.zeros((len(unique),3),np.float64)
            count = np.zeros(len(unique),np.int64)
            for frame in frames:
                xyz = frame.xyz
                ids = np.searchsorted(unique,voxel_keys(xyz,voxel))
                count += np.bincount(ids,minlength=len(unique))
                for axis in range(3):
                    sums[:,axis] += np.bincount(ids,weights=xyz[:,axis],minlength=len(unique))
            self.representatives = (sums/np.maximum(count[:,None],1)).astype(np.float32)
        self.zeros = np.zeros_like(self.representatives)
        self.last_empty = np.full(len(self.keys),-1,np.int32)
        self.current_empty = np.zeros(len(self.keys),bool)
        self.current_xyz = None
        self.current_rows = np.full(len(self.keys), -1, np.int32)
        self.current_index = -1
        self.backdated = 0

    def lookup(self, xyz):
        if xyz is self.current_xyz:
            return self.current_ids
        if not len(self.keys) or not len(xyz):
            return np.zeros(len(xyz),np.intp),np.zeros(len(xyz),bool)
        keys = voxel_keys(xyz,self.voxel)
        ids = np.searchsorted(self.keys,keys)
        safe = np.minimum(ids,len(self.keys)-1)
        return safe,(ids < len(self.keys)) & (self.keys[safe] == keys)

    def advance(self, index, frame):
        if index != self.current_index+1:
            raise ValueError("Occupancy groups must be chronological")
        if len(self.keys):
            votes = np.zeros(len(self.keys), bool)
            ids, valid = self.lookup(frame.xyz)
            self.current_xyz, self.current_ids = frame.xyz, (ids,valid)
            self.current_rows.fill(-1)
            rows = np.flatnonzero(valid)[::-1]
            self.current_rows[ids[rows]] = rows
            unobs = np.flatnonzero(self.current_rows<0)
            if len(unobs):
                if self._rep_gpu is not None:
                    import torch
                    unobs_t = torch.as_tensor(unobs, device="cuda", dtype=torch.long)
                    sub_votes = self.test_empty(index, self._rep_gpu[unobs_t], None, frame.time)
                else:
                    sub_votes = self.test_empty(index, self.representatives[unobs], self.zeros[unobs], frame.time)
                votes[unobs] = sub_votes
            self.current_empty = votes
            self.last_empty[votes] = index
        self.current_index = index

    def __call__(self, index, xyz, velocity, stamp):
        if index != self.current_index:
            raise ValueError("Occupancy evidence is out of sequence")
        return self.test_empty(index,xyz,velocity,stamp)

    def mark_changed(self, index, xyz):
        ids, valid = self.lookup(xyz)
        changed = ids[valid]
        self.last_empty[changed] = index - 1
        return changed

    def start_times(self, index, xyz, velocity, stamp):
        start = np.full(len(xyz),stamp,np.float64)
        ids,valid = self.lookup(xyz)
        stationary = np.linalg.norm(velocity*self.step,axis=1) < .4*self.voxel
        selected = np.flatnonzero(valid & stationary)
        if len(selected):
            first_group = np.minimum(index,self.last_empty[ids[selected]]+1)
            start[selected] = self.stamps[first_group]
            self.backdated += int(np.count_nonzero(start[selected] < stamp))
        return start
