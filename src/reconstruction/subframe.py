"""CUDA same-exposure position and velocity triangulation for prepared rigs."""

import ctypes as ct
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch


class Tracks(NamedTuple):
    xyz: torch.Tensor
    velocity: torch.Tensor
    uv: torch.Tensor
    error: torch.Tensor
    observations: torch.Tensor
    rgb: torch.Tensor


class TrackBuffers(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in (
        *Tracks._fields, "valid", "needs_prior", "velocity_grid", "velocity_score"
    )]


class SubframeSolver:
    def __init__(self):
        self.library = ct.CDLL(str(Path(__file__).resolve().with_name("blitz_subframe.dll")))
        self.launch = self.library.blitz_subframe_tracks
        self.launch.argtypes = (
            [ct.c_void_p]*7 + [ct.c_int]*5 + [ct.c_float]*5 +
            [ct.c_void_p, ct.POINTER(TrackBuffers), ct.c_void_p, ct.c_int64, ct.c_void_p]
        )
        self.launch.restype = ct.c_int
        self.launch_cross_view = self.library.blitz_cross_view_votes
        self.launch_cross_view.argtypes = [ct.c_void_p]*5 + [ct.c_int64] + [ct.c_int]*5 + [ct.c_void_p]*4
        self.launch_cross_view.restype = ct.c_int
        self.launch_verification = self.library.blitz_verify_track_views
        self.launch_verification.argtypes = [ct.c_void_p]*6 + [ct.c_int64] + [ct.c_int]*7 + [ct.c_void_p]*4
        self.launch_verification.restype = ct.c_int
        self.launch_color_fit = self.library.blitz_fit_subframe_colors
        self.launch_color_fit.argtypes = [ct.c_uint]*2 + [ct.c_void_p]*6
        self.launch_color_fit.restype = ct.c_int
        self.launch_color_tables = self.library.blitz_subframe_color_tables
        self.launch_color_tables.argtypes = [ct.c_uint,ct.c_void_p,ct.c_void_p]
        self.launch_color_tables.restype = None
        self.launch_projected_owners = self.library.blitz_projected_owners
        self.launch_projected_owners.argtypes = [ct.c_void_p]*8 + [ct.c_int]*4 + [ct.c_void_p]*7
        self.launch_projected_owners.restype = ct.c_int

    def camera_color_tables(self, gains):
        tables = np.empty((len(gains),3,256),dtype=np.uint8)
        self.launch_color_tables(len(gains),gains.ctypes.data,tables.ctypes.data)
        return tables

    @staticmethod
    def _depth_dims(width, height, max_dimension):
        if max_dimension and max(width, height) > max_dimension:
            scale = max_dimension / max(width, height)
            return max(1, round(width * scale)), max(1, round(height * scale))
        return width, height

    @staticmethod
    @torch.inference_mode()
    def raster_depth_into(target_dict, view_indices, xyz, velocity, poses, intrinsics, phase, masks, width, height,
                          max_dimension=0):
        """Accumulate min camera-space depth directly into per-camera GPU buffers."""
        device = xyz.device
        dw, dh = SubframeSolver._depth_dims(width, height, max_dimension)
        sx, sy = dw / float(width), dh / float(height)
        for c, view_idx in enumerate(view_indices):
            p = torch.as_tensor(poses[c], device=device, dtype=torch.float32)
            k = torch.as_tensor(intrinsics[c], device=device, dtype=torch.float32)
            camera = (xyz + velocity * float(phase[c])) @ p[:, :3].T + p[:, 3]
            z = camera[:, 2]
            inv_z = z.clamp_min(1e-8).reciprocal()
            u = torch.round(camera[:, 0] * inv_z * (k[0, 0] * sx) + (k[0, 2] * sx)).long()
            v = torch.round(camera[:, 1] * inv_z * (k[1, 1] * sy) + (k[1, 2] * sy)).long()
            valid = torch.isfinite(z) & (z > 0) & (u >= 0) & (u < dw) & (v >= 0) & (v < dh)
            if masks[c] is not None:
                mask = masks[c] if isinstance(masks[c], torch.Tensor) else torch.as_tensor(masks[c], device=device)
                mu = (u.clamp(0, dw - 1) * width) // dw if dw != width else u.clamp(0, width - 1)
                mv = (v.clamp(0, dh - 1) * height) // dh if dh != height else v.clamp(0, height - 1)
                valid &= mask[mv, mu]
            if not valid.any():
                continue
            raster = target_dict.get(view_idx)
            if raster is None:
                raster = torch.full((dh * dw,), float('inf'), device=device, dtype=torch.float32)
                target_dict[view_idx] = raster
            raster.scatter_reduce_(0, v[valid] * dw + u[valid], z[valid], reduce='amin', include_self=True)

    @staticmethod
    @torch.inference_mode()
    def raster_depth(xyz, velocity, poses, intrinsics, phase, masks, width, height, max_dimension=0):
        """Rasterize fitted tracks on CUDA for occupancy visibility evidence."""
        device = xyz.device
        dw, dh = SubframeSolver._depth_dims(width, height, max_dimension)
        sx, sy = dw / float(width), dh / float(height)
        depths = []
        for c in range(len(poses)):
            p = torch.as_tensor(poses[c],device=device,dtype=torch.float32)
            k = torch.as_tensor(intrinsics[c],device=device,dtype=torch.float32)
            camera = (xyz+velocity*float(phase[c])) @ p[:,:3].T+p[:,3]
            z = camera[:,2]
            inv_z = z.clamp_min(1e-8).reciprocal()
            u = torch.round(camera[:,0]*inv_z*(k[0,0]*sx)+(k[0,2]*sx)).long()
            v = torch.round(camera[:,1]*inv_z*(k[1,1]*sy)+(k[1,2]*sy)).long()
            valid = torch.isfinite(z)&(z>0)&(u>=0)&(u<dw)&(v>=0)&(v<dh)
            if masks[c] is not None:
                mask = masks[c] if isinstance(masks[c], torch.Tensor) else torch.as_tensor(masks[c],device=device)
                mu = (u.clamp(0, dw - 1) * width) // dw if dw != width else u.clamp(0, width - 1)
                mv = (v.clamp(0, dh - 1) * height) // dh if dh != height else v.clamp(0, height - 1)
                valid &= mask[mv, mu]
            raster = torch.full((dh*dw,),float('inf'),device=device)
            raster.scatter_reduce_(0,(v[valid]*dw+u[valid]),z[valid],reduce='amin')
            raster.masked_fill_(~torch.isfinite(raster),0.)
            depths.append(raster.reshape(dh,dw).cpu().numpy())
        return depths

    def fit_camera_colors(self, cameras, pairs, rgb, held_out=None):
        pairs = np.ascontiguousarray(pairs,dtype=np.uint32)
        rgb = np.ascontiguousarray(rgb,dtype=np.uint8)
        if held_out is not None:
            held_out = np.ascontiguousarray(held_out,dtype=np.uint8)
            if len(held_out) != len(pairs):
                raise ValueError("Camera color validation flags must match the samples")
        gains = np.empty((cameras,3),dtype=np.float32)
        tables = np.empty((cameras,3,256),dtype=np.uint8)
        metrics = np.empty(8,dtype=np.float64)
        if self.launch_color_fit(cameras,len(pairs),pairs.ctypes.data,rgb.ctypes.data,
                                 held_out.ctypes.data if held_out is not None else None,
                                 gains.ctypes.data,tables.ctypes.data,metrics.ctypes.data):
            raise RuntimeError("Camera color calibration failed")
        return gains,tables,metrics

    @staticmethod
    def camera_inputs(device, poses, intrinsics, phase, masks, width, height):
        views = len(poses)
        parameters = np.column_stack((poses.reshape(views,12),intrinsics[:,(0,1),(0,1)],
                                      intrinsics[:,:2,2],phase)).astype(np.float32)
        cameras = torch.as_tensor(parameters,device=device)
        calibration_masks = None
        if any(mask is not None for mask in masks):
            if any(isinstance(mask, torch.Tensor) for mask in masks):
                ones = None
                tensors = []
                for mask in masks:
                    if mask is None:
                        if ones is None:
                            ones = torch.ones((height, width), dtype=torch.bool, device=device)
                        tensors.append(ones)
                    elif isinstance(mask, torch.Tensor):
                        tensors.append(mask)
                    else:
                        tensors.append(torch.as_tensor(mask, dtype=torch.bool, device=device))
                calibration_masks = torch.stack(tensors)
            else:
                calibration_masks = torch.as_tensor(
                    np.stack([np.ones((height,width),dtype=bool) if mask is None else mask for mask in masks]),
                    device=device)
        return cameras,calibration_masks

    @torch.inference_mode()
    def projected_owners(self, xyz, velocity, uv, poses, intrinsics, phase, masks, images, votes, track_exposure,
                         *, filter_visible=False, on_device=False):
        views,height,width,_ = images.shape
        count = len(xyz)
        with torch.cuda.device(xyz.device):
            cameras,calibration_masks = self.camera_inputs(xyz.device,poses,intrinsics,phase,masks,width,height)
            phase = np.ascontiguousarray(phase,dtype=np.float64)
            raster = torch.empty((height,width),dtype=torch.int64,device=xyz.device)
            observations = torch.zeros(count,dtype=torch.int32,device=xyz.device)
            color = torch.zeros((count,3),dtype=torch.float32,device=xyz.device)
            color_count = torch.zeros_like(observations)
            exposure = torch.zeros(count,dtype=torch.float64,device=xyz.device) if track_exposure else None
            rejected = torch.zeros(1,dtype=torch.int32,device=xyz.device)
            stream = torch.cuda.current_stream(xyz.device).cuda_stream
            code = self.launch_projected_owners(
                xyz.data_ptr(),velocity.data_ptr(),uv.data_ptr(),cameras.data_ptr(),phase.ctypes.data,
                images.data_ptr(),calibration_masks.data_ptr() if calibration_masks is not None else None,
                votes.data_ptr() if votes is not None else None,count,views,width,height,raster.data_ptr(),
                observations.data_ptr(),color.data_ptr(),color_count.data_ptr(),
                exposure.data_ptr() if exposure is not None else None,rejected.data_ptr(),stream)
            if code:
                raise RuntimeError(f"CUDA projected-owner raster launch failed ({code})")
            if filter_visible:
                keep = torch.nonzero(observations > 0).flatten()
                if on_device:
                    return (keep, observations[keep], color[keep], color_count[keep],
                            exposure[keep] if exposure is not None else None, int(rejected.item()))
                return (keep, observations[keep].cpu().numpy(), color[keep].cpu().numpy(),
                        color_count[keep].cpu().numpy(),
                        exposure[keep].cpu().numpy() if exposure is not None else None, int(rejected.item()))
            return (observations.cpu().numpy(),color.cpu().numpy(),color_count.cpu().numpy(),
                    exposure.cpu().numpy() if exposure is not None else None,int(rejected.item()))

    @torch.inference_mode()
    def verify_track_views(self, xyz, velocity, uv, poses, intrinsics, phase, masks, images, grid, *, recover_gaps=False, compare_color=True):
        views,height,width,_ = images.shape
        gw,gh = min(grid[0],width),min(grid[1],height)
        with torch.cuda.device(xyz.device):
            cameras,calibration_masks = self.camera_inputs(xyz.device,poses,intrinsics,phase,masks,width,height)
            depth = torch.empty((views,gh,gw),dtype=torch.int32,device=xyz.device)
            evidence = torch.empty(len(xyz),dtype=torch.int16,device=xyz.device)
            rgb = torch.empty((len(xyz),3),dtype=torch.uint8,device=xyz.device)
            stream = torch.cuda.current_stream(xyz.device).cuda_stream
            code = self.launch_verification(
                xyz.data_ptr(),velocity.data_ptr(),uv.data_ptr(),cameras.data_ptr(),images.data_ptr(),
                calibration_masks.data_ptr() if calibration_masks is not None else None,
                len(xyz),views,width,height,gw,gh,int(recover_gaps),int(compare_color),
                depth.data_ptr(),evidence.data_ptr(),rgb.data_ptr(),stream)
            if code:
                raise RuntimeError(f"CUDA depth and color verification failed ({code})")
            return evidence,rgb

    @torch.inference_mode()
    def cross_view_mask(self, xyz, velocity, uv, poses, intrinsics, phase, masks, width, height, grid, *, on_device=False):
        """Return one byte of independent depth contradictions per track."""
        views = uv.shape[1]
        if views < 3 or not len(xyz):
            return (torch.zeros(len(xyz),dtype=torch.uint8,device=xyz.device) if on_device
                    else np.zeros(len(xyz),dtype=np.uint8))
        gw,gh = min(grid[0],width),min(grid[1],height)
        with torch.cuda.device(xyz.device):
            cameras,calibration_masks = self.camera_inputs(xyz.device,poses,intrinsics,phase,masks,width,height)
            raster = torch.empty((views,gh,gw),dtype=torch.int32,device=xyz.device)
            stable = torch.empty_like(raster,dtype=torch.float32)
            votes = torch.empty(len(xyz),dtype=torch.uint8,device=xyz.device)
            stream = torch.cuda.current_stream(xyz.device).cuda_stream
            code = self.launch_cross_view(
                xyz.data_ptr(),velocity.data_ptr(),uv.data_ptr(),cameras.data_ptr(),
                calibration_masks.data_ptr() if calibration_masks is not None else None,
                len(xyz),views,width,height,gw,gh,raster.data_ptr(),stable.data_ptr(),votes.data_ptr(),stream)
            if code:
                raise RuntimeError(f"CUDA cross-view depth filter launch failed ({code})")
            return votes if on_device else votes.cpu().numpy()

    @torch.inference_mode()
    def solve(self, maps, images, poses, intrinsics, offsets, *, raw_intrinsics=None,
              distortion=None, static_tolerance=1.6, dynamic_tolerance=2.6,
              confidence=.05, max_velocity=350., fit_motion=True, max_static_span=0.,
              motion_mask=None):
        """Return verified tracks. Motion offsets and velocities use seconds."""
        cameras, partners, grid_height, grid_width, channels = maps.shape
        image_cameras, height, width, image_channels = images.shape
        if (not 2 <= cameras <= 8 or partners != cameras or image_cameras != cameras
                or channels != 3 or image_channels != 3 or min(grid_height, grid_width) < 1
                or maps.dtype != torch.float32 or images.dtype != torch.uint8
                or not maps.is_cuda or images.device != maps.device):
            raise ValueError("Expected packed reciprocal maps and CUDA RGB images for 2 to 8 cameras")
        if (not 0 <= confidence <= 1 or any(not np.isfinite(x) or x <= 0
                for x in (static_tolerance, dynamic_tolerance, max_velocity))):
            raise ValueError("Invalid subframe solver tolerances")

        def host_array(values, shape):
            array = np.ascontiguousarray(values, dtype=np.float64)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError("Invalid calibrated camera array")
            return array

        pose = host_array(poses, (cameras, 3, 4))
        k = host_array(intrinsics, (cameras, 3, 3))
        raw = k if raw_intrinsics is None else host_array(raw_intrinsics, k.shape)
        lens = host_array(np.zeros((cameras, 5)) if distortion is None else distortion, (cameras, 5))
        times = host_array(offsets, (cameras,))
        if np.any(k[:, (0, 1), (0, 1)] <= 0) or np.any(raw[:, (0, 1), (0, 1)] <= 0):
            raise ValueError("Invalid camera focal length")
        maps, images = maps.contiguous(), images.contiguous()
        device = maps.device
        grid = (cameras, grid_height, grid_width)
        count = cameras*(cameras-1)//2*grid_height*grid_width
        tracks = Tracks(
            torch.empty((count, 3), dtype=torch.float32, device=device),
            torch.empty((count, 3), dtype=torch.float32, device=device),
            torch.empty((count, cameras, 2), dtype=torch.float32, device=device),
            torch.empty((count,), dtype=torch.float32, device=device),
            torch.empty((count,), dtype=torch.int16, device=device),
            torch.empty((count, 3), dtype=torch.uint8, device=device),
        )
        valid = torch.empty((count,), dtype=torch.bool, device=device)
        prior = torch.empty_like(valid)
        velocity = torch.zeros((*grid, 4), dtype=torch.float32, device=device)
        score = torch.zeros(grid, dtype=torch.int32, device=device)
        mask_ptr = None
        if motion_mask is not None:
            if (tuple(motion_mask.shape) != (cameras, height, width) or
                    motion_mask.dtype != torch.uint8 or motion_mask.device != device):
                raise ValueError("Expected uint8 CUDA motion_mask matching images")
            motion_mask = motion_mask.contiguous()
            mask_ptr = motion_mask.data_ptr()
        buffers = TrackBuffers(*(array.data_ptr() for array in (*tracks, valid, prior, velocity, score)))
        params = (maps.data_ptr(), images.data_ptr(),
                  *(array.ctypes.data for array in (pose, k, raw, lens, times)),
                  *grid, height, width, static_tolerance, dynamic_tolerance, confidence,
                  max_velocity if fit_motion else 0., max_static_span, mask_ptr, ct.byref(buffers))

        def launch(indices):
            stream = torch.cuda.current_stream(device).cuda_stream
            code = self.launch(*params, indices.data_ptr() if indices is not None else None,
                               len(indices) if indices is not None else 0, stream)
            if code:
                raise RuntimeError(f"CUDA subframe triangulation launch failed ({code})")

        with torch.cuda.device(device):
            launch(None)
            if fit_motion:
                pending = torch.nonzero(prior).flatten()
                if len(pending):
                    launch(pending)
            accepted = torch.nonzero(valid).flatten()
            result = Tracks(*(array.index_select(0, accepted) for array in tracks))
            if fit_motion and cameras >= 3 and np.ptp(times) > 0 and not np.any(lens):
                result = _refine_motion_irls(result, pose, k, times, dynamic_tolerance, max_velocity)
            return result


def _refine_motion_irls(tracks: Tracks, pose: np.ndarray, k: np.ndarray, times: np.ndarray,
                        dynamic_tolerance: float, max_velocity: float) -> Tracks:
    """Tikhonov-damped Tukey biweight IRLS on multi-view 2D reprojection residuals."""
    moving_mask = tracks.velocity.norm(dim=1) > 0
    if not bool(moving_mask.any()):
        return tracks
    idx = torch.nonzero(moving_mask).flatten()
    device = tracks.xyz.device
    xyz = tracks.xyz.index_select(0, idx).clone()
    vel = tracks.velocity.index_select(0, idx).clone()
    uv = tracks.uv.index_select(0, idx)
    obs = torch.isfinite(uv).all(dim=-1) & (uv[..., 0] >= 0) & (uv[..., 1] >= 0)

    R = torch.as_tensor(pose[:, :, :3], device=device, dtype=torch.float32)
    T = torch.as_tensor(pose[:, :, 3], device=device, dtype=torch.float32)
    fx = torch.as_tensor(k[:, 0, 0], device=device, dtype=torch.float32)
    fy = torch.as_tensor(k[:, 1, 1], device=device, dtype=torch.float32)
    cx = torch.as_tensor(k[:, 0, 2], device=device, dtype=torch.float32)
    cy = torch.as_tensor(k[:, 1, 2], device=device, dtype=torch.float32)
    t_off = torch.as_tensor(times, device=device, dtype=torch.float32)
    t_span2 = max(1e-6, float(np.ptp(times)) ** 2)
    c_tukey = max(3.0, 2.0 * float(dynamic_tolerance))
    inv_c2 = 1.0 / (c_tukey * c_tukey)

    n = len(idx)
    chunk = 150_000
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        p = xyz[start:stop].clone()
        v = vel[start:stop].clone()
        uv_s = uv[start:stop]
        obs_s = obs[start:stop]
        m = stop - start

        for _ in range(3):
            pt = p[:, None, :] + v[:, None, :] * t_off[None, :, None]
            cam = torch.einsum("cij,mcj->mci", R, pt) + T[None, :, :]
            z = cam[..., 2]
            in_front = obs_s & (z > 1e-4)
            inv_z = z.clamp_min(1e-4).reciprocal()
            inv_z2 = inv_z * inv_z
            ru = cam[..., 0] * inv_z * fx[None, :] + cx[None, :] - uv_s[..., 0]
            rv = cam[..., 1] * inv_z * fy[None, :] + cy[None, :] - uv_s[..., 1]
            e2 = ru * ru + rv * rv
            u_ratio = (e2 * inv_c2).clamp_max(1.0)
            w = torch.where(in_front & (e2 < c_tukey * c_tukey), (1.0 - u_ratio) ** 2, 0.0)

            # Build 2x3 J_p per camera: d_proj/d_cam @ R
            fx_z = fx[None, :] * inv_z
            fy_z = fy[None, :] * inv_z
            gx = -fx[None, :] * cam[..., 0] * inv_z2
            gy = -fy[None, :] * cam[..., 1] * inv_z2
            # d_proj/d_cam rows: [fx_z, 0, gx] and [0, fy_z, gy]
            Jp_u = fx_z[..., None] * R[None, :, 0, :] + gx[..., None] * R[None, :, 2, :]
            Jp_v = fy_z[..., None] * R[None, :, 1, :] + gy[..., None] * R[None, :, 2, :]
            Jv_u = Jp_u * t_off[None, :, None]
            Jv_v = Jp_v * t_off[None, :, None]
            J_u = torch.cat((Jp_u, Jv_u), dim=-1)  # (m, C, 6)
            J_v = torch.cat((Jp_v, Jv_v), dim=-1)  # (m, C, 6)

            wJ_u = w[..., None] * J_u
            wJ_v = w[..., None] * J_v
            H = torch.bmm(wJ_u.transpose(1, 2), J_u) + torch.bmm(wJ_v.transpose(1, 2), J_v)
            g = (wJ_u * ru[..., None] + wJ_v * rv[..., None]).sum(dim=1)

            # Adaptive Tikhonov damping on velocity relative to position Hessian
            pos_diag = H[:, :3, :3].diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1.0)
            lam_p = 1e-4 * pos_diag
            lam_v = 2e-3 * pos_diag * t_span2
            H[:, 0, 0] += lam_p
            H[:, 1, 1] += lam_p
            H[:, 2, 2] += lam_p
            H[:, 3, 3] += lam_v
            H[:, 4, 4] += lam_v
            H[:, 5, 5] += lam_v
            g[:, 3:6] += lam_v[:, None] * v

            delta = torch.linalg.solve(H, -g)
            ok = torch.isfinite(delta).all(dim=1)
            p = torch.where(ok[:, None], p + delta[:, :3], p)
            v = torch.where(ok[:, None], v + delta[:, 3:6], v)

        # Final inlier check: require >= 2 inlier cameras & finite velocity within bound
        pt = p[:, None, :] + v[:, None, :] * t_off[None, :, None]
        cam = torch.einsum("cij,mcj->mci", R, pt) + T[None, :, :]
        z = cam[..., 2]
        inv_z = z.clamp_min(1e-4).reciprocal()
        ru = cam[..., 0] * inv_z * fx[None, :] + cx[None, :] - uv_s[..., 0]
        rv = cam[..., 1] * inv_z * fy[None, :] + cy[None, :] - uv_s[..., 1]
        inliers = obs_s & (z > 1e-4) & ((ru * ru + rv * rv) < c_tukey * c_tukey)
        valid_v = (inliers.sum(dim=1) >= 2) & torch.isfinite(v).all(dim=1) & (v.norm(dim=1) <= max_velocity)
        xyz[start:stop] = torch.where(valid_v[:, None], p, xyz[start:stop])
        vel[start:stop] = torch.where(valid_v[:, None], v, torch.zeros_like(v))

    out_xyz = tracks.xyz.clone()
    out_vel = tracks.velocity.clone()
    out_xyz.index_copy_(0, idx, xyz)
    out_vel.index_copy_(0, idx, vel)
    return Tracks(out_xyz, out_vel, tracks.uv, tracks.error, tracks.observations, tracks.rgb)
