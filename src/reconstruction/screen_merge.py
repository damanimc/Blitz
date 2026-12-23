"""GPU screen/depth-space multi-view and temporal trajectory merging.

Replaces fixed world-space voxelization with camera-space Z-buffered merging
using disparity-space (z^2) depth tolerances and transverse pixel-space motion
gating so distant flat surfaces do not fracture into short-lived moving seeds.
"""

from __future__ import annotations

import math
import numpy as np


def compute_merge_stride(solver_size, num_points, num_cams):
    """Choose an integer screen-grid stride matching the input point density (clamped to [1, 4])."""
    w, h = int(solver_size[0]), int(solver_size[1])
    pts_per_cam = max(1.0, float(num_points) / max(1, int(num_cams)))
    stride = int(round(math.sqrt((w * h) / pts_per_cam) * 0.65))
    return max(1, min(4, stride))


def _scaled_grid_and_intrinsics(solver_size, intrinsics_np, stride):
    w = max(8, int(solver_size[0]) // stride)
    h = max(8, int(solver_size[1]) // stride)
    if stride == 1:
        return (w, h), intrinsics_np
    intr = intrinsics_np.copy()
    inv_s = 1.0 / float(stride)
    intr[:, 0, 0] *= inv_s
    intr[:, 1, 1] *= inv_s
    intr[:, 0, 2] *= inv_s
    intr[:, 1, 2] *= inv_s
    return (w, h), intr


def _to_linear(rgb):
    import torch
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _to_srgb(linear):
    import torch
    return torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear.clamp_min(0.0) ** (1.0 / 2.4) - 0.055,
    ).clamp_(0.0, 1.0)


def _disparity_depth_tol(z, z_med, depth_rel=0.02):
    """Quadratic (disparity-space) depth tolerance clamped to [0.01*z, 0.15*z]."""
    inv_med = 1.0 / max(float(z_med), 1e-4)
    quad = (depth_rel * inv_med) * (z * z)
    return quad.clamp(min=0.01 * z, max=0.15 * z)


def _transverse_pixel_speed(xyz, vel, poses, intrinsics, cam_ids, frame_step):
    """Compute 2D pixel displacement per frame step in each point's observing camera."""
    import torch
    p_cam = torch.bmm(poses[cam_ids, :, :3], xyz.unsqueeze(-1)).squeeze(-1) + poses[cam_ids, :, 3]
    d_cam = torch.bmm(poses[cam_ids, :, :3], (vel * frame_step).unsqueeze(-1)).squeeze(-1)
    z0 = p_cam[:, 2]
    z1 = z0 + d_cam[:, 2]
    valid = (z0 > 1e-4) & (z1 > 1e-4)
    safe_z0 = z0.clamp_min(1e-4)
    safe_z1 = z1.clamp_min(1e-4)
    fx = intrinsics[cam_ids, 0, 0]
    fy = intrinsics[cam_ids, 1, 1]
    du = fx * ((p_cam[:, 0] + d_cam[:, 0]) / safe_z1 - p_cam[:, 0] / safe_z0)
    dv = fy * ((p_cam[:, 1] + d_cam[:, 1]) / safe_z1 - p_cam[:, 1] / safe_z0)
    px_speed = torch.where(valid, torch.sqrt(du * du + dv * dv), torch.zeros_like(z0))
    return px_speed, z0, valid


def _assign_cameras_gpu(xyz, poses, intrinsics, width, height):
    """Assign each point without a camera label to the valid view with smallest positive depth."""
    import torch
    n = len(xyz)
    best_z = torch.full((n,), float("inf"), device=xyz.device, dtype=torch.float32)
    best_c = torch.zeros((n,), device=xyz.device, dtype=torch.long)
    for c in range(len(poses)):
        cam = xyz @ poses[c, :, :3].T + poses[c, :, 3]
        z = cam[:, 2]
        safe = z.clamp_min(1e-4)
        u = intrinsics[c, 0, 0] * cam[:, 0] / safe + intrinsics[c, 0, 2]
        v = intrinsics[c, 1, 1] * cam[:, 1] / safe + intrinsics[c, 1, 2]
        ok = (z > 1e-4) & (u >= 0.0) & (v >= 0.0) & (u < width - 0.5) & (v < height - 0.5) & (z < best_z)
        best_z = torch.where(ok, z, best_z)
        best_c = torch.where(ok, c, best_c)
    return best_c


def _rasterize_frontmost(xyz, pose, intrinsic, width, height):
    """Project 3D points into a camera and return (acc_map [H*W], z_buf [H*W]) for frontmost points."""
    import torch
    hw = height * width
    acc_map = torch.full((hw,), -1, device=xyz.device, dtype=torch.long)
    z_buf = torch.full((hw,), float("inf"), device=xyz.device, dtype=torch.float32)
    if not len(xyz):
        return acc_map, z_buf
    cam = xyz @ pose[:, :3].T + pose[:, 3]
    z = cam[:, 2]
    safe = z.clamp_min(1e-4)
    u = intrinsic[0, 0] * cam[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 1] * cam[:, 1] / safe + intrinsic[1, 2]
    valid = (
        torch.isfinite(z) & (z > 1e-4)
        & torch.isfinite(u) & torch.isfinite(v)
        & (u >= 0.0) & (v >= 0.0) & (u < width - 0.5) & (v < height - 0.5)
    )
    ids = torch.nonzero(valid, as_tuple=True)[0]
    if not len(ids):
        return acc_map, z_buf
    px = u[ids].round().long().clamp_(0, width - 1)
    py = v[ids].round().long().clamp_(0, height - 1)
    keys = py * width + px
    z_sel = z[ids]
    z_buf.scatter_reduce_(0, keys, z_sel, reduce="amin", include_self=True)
    front = z_sel <= z_buf[keys] + 1e-6
    acc_map[keys[front]] = ids[front]
    return acc_map, z_buf


def _match_3x3_vectorized(
    px, py, zc, rgb_sel, mov_sel, vel_sel,
    acc_map, z_buf, acc_last_rgb, acc_anchor_rgb, acc_mov, acc_vel,
    width, height, tol_z, color_tol, vel_scale, step, position_only, d_off,
):
    """Vectorized 3x3 neighborhood match returning (best_target, best_dz)."""
    import torch
    nx = (px[:, None] + d_off[None, :, 0]).clamp_(0, width - 1)
    ny = (py[:, None] + d_off[None, :, 1]).clamp_(0, height - 1)
    lin = ny * width + nx  # (K, 9)
    cand = acc_map[lin]    # (K, 9)
    has = cand >= 0
    cand_safe = cand.clamp_min(0)
    za = z_buf[lin]
    dz = (za - zc[:, None]).abs()

    ok = has & (dz <= tol_z[:, None])
    ok &= (rgb_sel[:, None, :] - acc_last_rgb[cand_safe]).abs().amax(dim=2) <= color_tol
    if acc_anchor_rgb is not None:
        ok &= (rgb_sel[:, None, :] - acc_anchor_rgb[cand_safe]).abs().amax(dim=2) <= color_tol
    ok &= (mov_sel[:, None] == acc_mov[cand_safe])
    if not position_only and mov_sel.any():
        dv = (vel_sel[:, None, :] - acc_vel[cand_safe]).norm(dim=2) * step
        spd_max = torch.maximum(vel_sel.norm(dim=1)[:, None], acc_vel[cand_safe].norm(dim=2)) * step
        vtol = torch.maximum(0.5 * spd_max, vel_scale[:, None])
        ok &= (~mov_sel[:, None]) | (dv <= vtol)

    masked_dz = torch.where(ok, dz, torch.full_like(dz, float("inf")))
    best_dz, best_slot = masked_dz.min(dim=1)
    matched = torch.isfinite(best_dz)
    best_target = torch.where(matched, cand.gather(1, best_slot[:, None]).squeeze(1), torch.full_like(px, -1))
    return best_target, best_dz


def screen_merge_frame(
    frame,
    poses_np,
    intrinsics_np,
    solver_size,
    frame_step,
    *,
    merge_stride=1,
    pixel_motion_threshold=0.75,
    depth_rel=0.02,
    color_tol=20.0 / 255.0,
    position_only=False,
    z_med=None,
):
    """Per-timestep GPU screen/depth-space multi-view merge for one OwnerFrame."""
    import torch
    from trajectory_init import OwnerFrame

    n = len(frame.xyz)
    if n == 0:
        return frame, z_med

    (width, height), scaled_intr_np = _scaled_grid_and_intrinsics(solver_size, intrinsics_np, merge_stride)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        xyz = torch.as_tensor(frame.xyz, device=device, dtype=torch.float32)
        rgb = torch.as_tensor(frame.rgb, device=device, dtype=torch.float32).clamp_(0.0, 1.0)
        vel = torch.as_tensor(frame.velocity, device=device, dtype=torch.float32)
        poses = torch.as_tensor(poses_np, device=device, dtype=torch.float32)
        intrinsics_full = torch.as_tensor(intrinsics_np, device=device, dtype=torch.float32)
        intrinsics = torch.as_tensor(scaled_intr_np, device=device, dtype=torch.float32)
        known = (
            torch.as_tensor(frame.motion_known, device=device, dtype=torch.bool)
            if frame.motion_known is not None
            else torch.ones(n, device=device, dtype=torch.bool)
        )
        exp = (
            torch.as_tensor(frame.exposure_times, device=device, dtype=torch.float64)
            if frame.exposure_times is not None
            else None
        )
        if frame.camera is not None:
            cam_ids = torch.as_tensor(frame.camera, device=device, dtype=torch.long).clamp_(0, len(poses) - 1)
        else:
            cam_ids = _assign_cameras_gpu(xyz, poses, intrinsics, width, height)

        if position_only:
            moving = torch.zeros(n, device=device, dtype=torch.bool)
            vel.zero_()
            _, z0, valid_z = _transverse_pixel_speed(xyz, vel, poses, intrinsics_full, cam_ids, frame_step)
        else:
            px_speed, z0, valid_z = _transverse_pixel_speed(xyz, vel, poses, intrinsics_full, cam_ids, frame_step)
            moving = known & (px_speed >= pixel_motion_threshold)
            vel = torch.where(moving[:, None], vel, torch.zeros_like(vel))

        if z_med is None:
            valid_depths = z0[valid_z]
            z_med = float(valid_depths.median().item()) if len(valid_depths) else 1.0
            z_med = max(z_med, 1e-3)

        lin_rgb = _to_linear(rgb)

        acc_xyz = torch.empty((0, 3), device=device, dtype=torch.float32)
        acc_lin = torch.empty((0, 3), device=device, dtype=torch.float32)
        acc_rgb = torch.empty((0, 3), device=device, dtype=torch.float32)
        acc_vel = torch.empty((0, 3), device=device, dtype=torch.float32)
        acc_w = torch.empty((0,), device=device, dtype=torch.float32)
        acc_mov = torch.empty((0,), device=device, dtype=torch.bool)
        acc_known = torch.empty((0,), device=device, dtype=torch.bool)
        acc_cam = torch.empty((0,), device=device, dtype=torch.long)
        acc_exp = torch.empty((0,), device=device, dtype=torch.float64) if exp is not None else None

        d_off = torch.tensor(
            [[-1, -1], [0, -1], [1, -1], [-1, 0], [0, 0], [1, 0], [-1, 1], [0, 1], [1, 1]],
            device=device,
            dtype=torch.long,
        )

        for c in range(len(poses)):
            sel = torch.nonzero(cam_ids == c, as_tuple=True)[0]
            if not len(sel):
                continue

            p_c = xyz[sel] @ poses[c, :, :3].T + poses[c, :, 3]
            zc = p_c[:, 2]
            safe_zc = zc.clamp_min(1e-4)
            uc = intrinsics[c, 0, 0] * p_c[:, 0] / safe_zc + intrinsics[c, 0, 2]
            vc = intrinsics[c, 1, 1] * p_c[:, 1] / safe_zc + intrinsics[c, 1, 2]
            in_bounds = (
                (zc > 1e-4) & torch.isfinite(uc) & torch.isfinite(vc)
                & (uc >= 0.0) & (vc >= 0.0) & (uc < width - 0.5) & (vc < height - 0.5)
            )
            sel = sel[in_bounds]
            if not len(sel):
                continue
            zc = zc[in_bounds]
            px = uc[in_bounds].round().long().clamp_(0, width - 1)
            py = vc[in_bounds].round().long().clamp_(0, height - 1)

            keys_c = py * width + px
            z_pix = torch.full((height * width,), float("inf"), device=device, dtype=torch.float32)
            z_pix.scatter_reduce_(0, keys_c, zc, reduce="amin", include_self=True)
            keep_c = zc <= z_pix[keys_c] + 1e-6
            sel = sel[keep_c]
            zc = zc[keep_c]
            px = px[keep_c]
            py = py[keep_c]

            if len(acc_xyz) == 0:
                acc_xyz = xyz[sel]
                acc_lin = lin_rgb[sel]
                acc_rgb = rgb[sel]
                acc_vel = vel[sel]
                acc_w = torch.ones(len(sel), device=device, dtype=torch.float32)
                acc_mov = moving[sel]
                acc_known = known[sel]
                acc_cam = torch.full((len(sel),), c, device=device, dtype=torch.long)
                if exp is not None:
                    acc_exp = exp[sel]
                continue

            acc_map, z_buf = _rasterize_frontmost(acc_xyz, poses[c], intrinsics[c], width, height)
            tol_z = _disparity_depth_tol(zc, z_med, depth_rel)
            vel_scale = 2.0 * zc / max(float(intrinsics[c, 0, 0].item()), 1.0)

            best_target, _ = _match_3x3_vectorized(
                px, py, zc, rgb[sel], moving[sel], vel[sel],
                acc_map, z_buf, acc_rgb, None, acc_mov, acc_vel,
                width, height, tol_z, color_tol, vel_scale, frame_step, position_only, d_off,
            )

            matched_mask = best_target >= 0
            if matched_mask.any():
                m_obs = sel[matched_mask]
                m_tgt = best_target[matched_mask]
                w_sum = acc_w.clone()
                w_sum.index_add_(0, m_tgt, torch.ones(len(m_tgt), device=device, dtype=torch.float32))
                acc_xyz = (acc_xyz * acc_w[:, None]).index_add_(0, m_tgt, xyz[m_obs]) / w_sum[:, None]
                acc_lin = (acc_lin * acc_w[:, None]).index_add_(0, m_tgt, lin_rgb[m_obs]) / w_sum[:, None]
                acc_rgb = _to_srgb(acc_lin)
                acc_vel = (acc_vel * acc_w[:, None]).index_add_(0, m_tgt, vel[m_obs]) / w_sum[:, None]
                acc_known.index_put_((m_tgt,), acc_known[m_tgt] & known[m_obs])
                if exp is not None:
                    acc_exp = (acc_exp * acc_w).index_add_(0, m_tgt, exp[m_obs]) / w_sum.double()
                acc_w = w_sum

            unmatched_mask = ~matched_mask
            if unmatched_mask.any():
                u_obs = sel[unmatched_mask]
                acc_xyz = torch.cat((acc_xyz, xyz[u_obs]), dim=0)
                acc_lin = torch.cat((acc_lin, lin_rgb[u_obs]), dim=0)
                acc_rgb = torch.cat((acc_rgb, rgb[u_obs]), dim=0)
                acc_vel = torch.cat((acc_vel, vel[u_obs]), dim=0)
                acc_w = torch.cat((acc_w, torch.ones(len(u_obs), device=device, dtype=torch.float32)), dim=0)
                acc_mov = torch.cat((acc_mov, moving[u_obs]), dim=0)
                acc_known = torch.cat((acc_known, known[u_obs]), dim=0)
                acc_cam = torch.cat((acc_cam, torch.full((len(u_obs),), c, device=device, dtype=torch.long)), dim=0)
                if exp is not None:
                    acc_exp = torch.cat((acc_exp, exp[u_obs]), dim=0)

        out_frame = OwnerFrame(
            frame.time,
            acc_xyz.cpu().numpy(),
            acc_rgb.cpu().numpy(),
            acc_vel.cpu().numpy(),
            None if acc_exp is None else acc_exp.cpu().numpy(),
            motion_known=acc_known.cpu().numpy(),
            camera=acc_cam.cpu().numpy(),
        )
        return out_frame, z_med


def screen_temporal_merge(
    frames,
    get_group_cameras,
    solver_size,
    step,
    empty_evidence=None,
    *,
    merge_stride=1,
    pixel_motion_threshold=0.75,
    depth_rel=0.02,
    color_tol=15.0 / 255.0,
    min_moving_frames=3,
    position_only=False,
    z_med=None,
):
    """GPU screen/depth-space temporal trajectory merge with disparity-aware matching."""
    import torch
    from trajectory_init import Trajectories

    stamps = np.asarray(
        frames.stamps if hasattr(frames, "stamps") else [f.time for f in frames],
        dtype=np.float64,
    )
    if not len(stamps):
        empty_f3 = np.empty((0, 3), np.float32)
        empty_f1 = np.empty((0,), np.float32)
        return Trajectories(empty_f3, empty_f3, empty_f3, empty_f1, empty_f1, np.empty((0,), np.int32), np.empty((0,), bool))

    first_stamp, final_stamp = float(stamps[0]), float(stamps[-1])
    num_frames = len(stamps)
    min_mov = min(int(min_moving_frames), num_frames)
    min_stat = 2 if num_frames >= 3 else 1
    width = max(8, int(solver_size[0]) // merge_stride)
    height = max(8, int(solver_size[1]) // merge_stride)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d_off = torch.tensor(
        [[dx, dy] for dy in range(-2, 3) for dx in range(-2, 3)],
        device=device,
        dtype=torch.long,
    )

    emitted_chunks = []

    def emit(xyz_t, lin_t, vel_t, first_t, last_t, ref_t, count_t, mov_t):
        if not len(xyz_t):
            return
        rgb_t = _to_srgb(lin_t)
        begin = first_t
        end = last_t
        stamp = (begin + end) * 0.5
        if empty_evidence is None:
            duration = torch.clamp((end - begin + step) * 0.5, min=step * 2.0, max=1.0)
        else:
            variance = ((end - begin + step) * 1.5) ** 2 / (-2.0 * np.log(0.05))
            full = (~mov_t) & (begin <= first_stamp + 1e-6) & (end >= final_stamp - 1e-6) & (count_t >= max(2, num_frames // 2))
            variance = torch.where(full, torch.full_like(variance, 1.5 ** 2 / (-2.0 * np.log(0.99))), variance)
            duration = torch.clamp(torch.sqrt(variance.float()) / 3.0, min=1e-4)
            stamp = (stamp * 3.0).float() / 3.0

        if position_only:
            fitted = xyz_t
        else:
            fitted = torch.where(
                mov_t[:, None],
                (xyz_t + vel_t * (stamp - ref_t)[:, None]).float(),
                xyz_t,
            )
        emitted_chunks.append(
            Trajectories(
                fitted.cpu().numpy().astype(np.float32, copy=False),
                rgb_t.cpu().numpy().astype(np.float32, copy=False),
                vel_t.cpu().numpy().astype(np.float32, copy=False),
                stamp.cpu().numpy().astype(np.float32, copy=False),
                duration.cpu().numpy().astype(np.float32, copy=False),
                count_t.cpu().numpy().astype(np.int32, copy=False),
                (~mov_t).cpu().numpy(),
            )
        )

    with torch.inference_mode():
        a_xyz = torch.empty((0, 3), device=device, dtype=torch.float32)
        a_lin = torch.empty((0, 3), device=device, dtype=torch.float32)
        a_last_rgb = torch.empty((0, 3), device=device, dtype=torch.float32)
        a_anchor_rgb = torch.empty((0, 3), device=device, dtype=torch.float32)
        a_vel = torch.empty((0, 3), device=device, dtype=torch.float32)
        a_first = torch.empty((0,), device=device, dtype=torch.float64)
        a_last = torch.empty((0,), device=device, dtype=torch.float64)
        a_ref = torch.empty((0,), device=device, dtype=torch.float64)
        a_count = torch.empty((0,), device=device, dtype=torch.int32)
        a_mov = torch.empty((0,), device=device, dtype=torch.bool)
        a_known = torch.empty((0,), device=device, dtype=torch.bool)

        previous_time = first_stamp

        for frame_index, frame in enumerate(frames):
            n = len(frame.xyz)
            poses_np, intrinsics_full_np = get_group_cameras(frame_index)
            _, intrinsics_np = _scaled_grid_and_intrinsics(solver_size, intrinsics_full_np, merge_stride)
            poses = torch.as_tensor(poses_np, device=device, dtype=torch.float32)
            intrinsics_full = torch.as_tensor(intrinsics_full_np, device=device, dtype=torch.float32)
            intrinsics = torch.as_tensor(intrinsics_np, device=device, dtype=torch.float32)

            if n > 0:
                xyz_now = torch.as_tensor(frame.xyz, device=device, dtype=torch.float32)
                rgb_now = torch.as_tensor(frame.rgb, device=device, dtype=torch.float32).clamp_(0.0, 1.0)
                lin_now = _to_linear(rgb_now)
                vel_now = torch.as_tensor(frame.velocity, device=device, dtype=torch.float32)
                known_now = (
                    torch.as_tensor(frame.motion_known, device=device, dtype=torch.bool)
                    if frame.motion_known is not None
                    else torch.ones(n, device=device, dtype=torch.bool)
                )
                cam_now = (
                    torch.as_tensor(frame.camera, device=device, dtype=torch.long).clamp_(0, len(poses) - 1)
                    if frame.camera is not None
                    else _assign_cameras_gpu(xyz_now, poses, intrinsics, width, height)
                )
                if position_only:
                    mov_now = torch.zeros(n, device=device, dtype=torch.bool)
                    vel_now.zero_()
                    _, z0_now, vz_now = _transverse_pixel_speed(xyz_now, vel_now, poses, intrinsics_full, cam_now, step)
                else:
                    px_spd, z0_now, vz_now = _transverse_pixel_speed(xyz_now, vel_now, poses, intrinsics_full, cam_now, step)
                    mov_now = known_now & (px_spd >= pixel_motion_threshold)
                    vel_now = torch.where(mov_now[:, None], vel_now, torch.zeros_like(vel_now))

                if z_med is None:
                    vd = z0_now[vz_now]
                    z_med = max(float(vd.median().item()) if len(vd) else 1.0, 1e-3)
            else:
                xyz_now = torch.empty((0, 3), device=device, dtype=torch.float32)
                rgb_now = torch.empty((0, 3), device=device, dtype=torch.float32)
                lin_now = torch.empty((0, 3), device=device, dtype=torch.float32)
                vel_now = torch.empty((0, 3), device=device, dtype=torch.float32)
                known_now = torch.empty((0,), device=device, dtype=torch.bool)
                cam_now = torch.empty((0,), device=device, dtype=torch.long)
                mov_now = torch.empty((0,), device=device, dtype=torch.bool)
                if z_med is None:
                    z_med = 1.0

            first_now = torch.full((n,), frame.time, device=device, dtype=torch.float64)
            last_now = torch.full((n,), frame.time, device=device, dtype=torch.float64)
            ref_now = torch.full((n,), frame.time, device=device, dtype=torch.float64)
            count_now = torch.ones((n,), device=device, dtype=torch.int32)

            if frame_index == 0 or len(a_xyz) == 0:
                if len(a_xyz) == 0 and n > 0:
                    a_xyz, a_lin, a_last_rgb, a_anchor_rgb = xyz_now, lin_now, rgb_now, rgb_now.clone()
                    a_vel, a_first, a_last, a_ref = vel_now, first_now, last_now, ref_now
                    a_count, a_mov, a_known = count_now, mov_now, known_now
                previous_time = frame.time
                continue

            m = len(a_xyz)
            dt_arr = frame.time - a_ref
            pred_xyz = torch.where(a_mov[:, None], a_xyz + (a_vel * dt_arr[:, None]).float(), a_xyz)

            cand_obs = torch.full((m,), -1, device=device, dtype=torch.long)
            cand_dz = torch.full((m,), float("inf"), device=device, dtype=torch.float32)

            obs_maps = []

            for c in range(len(poses)):
                sel = torch.nonzero(cam_now == c, as_tuple=True)[0]
                if not len(sel):
                    obs_maps.append((sel, None, None))
                    continue

                obs_map, obs_z = _rasterize_frontmost(xyz_now[sel], poses[c], intrinsics[c], width, height)
                obs_maps.append((sel, obs_map, obs_z))

                # Project active tracks into Camera c's observation map (no self-shadowing among active tracks)
                p_a = pred_xyz @ poses[c, :, :3].T + poses[c, :, 3]
                za = p_a[:, 2]
                safe_za = za.clamp_min(1e-4)
                ua = intrinsics[c, 0, 0] * p_a[:, 0] / safe_za + intrinsics[c, 0, 2]
                va = intrinsics[c, 1, 1] * p_a[:, 1] / safe_za + intrinsics[c, 1, 2]
                in_b = (
                    (za > 1e-4) & torch.isfinite(ua) & torch.isfinite(va)
                    & (ua >= 0.0) & (va >= 0.0) & (ua < width - 0.5) & (va < height - 0.5)
                )
                act_v = torch.nonzero(in_b, as_tuple=True)[0]
                if len(act_v):
                    za_v = za[act_v]
                    px = ua[act_v].round().long().clamp_(0, width - 1)
                    py = va[act_v].round().long().clamp_(0, height - 1)
                    tol_z = _disparity_depth_tol(za_v, z_med, depth_rel)
                    vel_scale = 2.0 * za_v / max(float(intrinsics[c, 0, 0].item()), 1.0)

                    # Match active tracks against obs_map[c] (checking both last_rgb and anchor_rgb)
                    nx = (px[:, None] + d_off[None, :, 0]).clamp_(0, width - 1)
                    ny = (py[:, None] + d_off[None, :, 1]).clamp_(0, height - 1)
                    lin = ny * width + nx
                    cand = obs_map[lin]
                    has = cand >= 0
                    obs_idx = sel[cand.clamp_min(0)]
                    zo = obs_z[lin]
                    dz = (zo - za_v[:, None]).abs()

                    ok = has & (dz <= tol_z[:, None])
                    rgb_cand = rgb_now[obs_idx]
                    ok &= (rgb_cand - a_last_rgb[act_v, None, :]).abs().amax(dim=2) <= color_tol
                    ok &= (rgb_cand - a_anchor_rgb[act_v, None, :]).abs().amax(dim=2) <= color_tol
                    ok &= (mov_now[obs_idx] == a_mov[act_v, None])
                    if not position_only and a_mov[act_v].any():
                        dv = (vel_now[obs_idx] - a_vel[act_v, None, :]).norm(dim=2) * step
                        spd_max = torch.maximum(vel_now[obs_idx].norm(dim=2), a_vel[act_v].norm(dim=1)[:, None]) * step
                        vtol = torch.maximum(0.5 * spd_max, vel_scale[:, None])
                        ok &= (~a_mov[act_v, None]) | (dv <= vtol)

                    masked_dz = torch.where(ok, dz, torch.full_like(dz, float("inf")))
                    b_dz, b_slot = masked_dz.min(dim=1)
                    b_obs = obs_idx.gather(1, b_slot[:, None]).squeeze(1)
                    better = torch.isfinite(b_dz) & (b_dz < cand_dz[act_v])
                    if better.any():
                        h_rows = act_v[better]
                        cand_dz[h_rows] = b_dz[better]
                        cand_obs[h_rows] = b_obs[better]

            # 1-to-1 claim resolution: prefer higher-count (older) active tracks, then smaller dz
            claimed_by = torch.full((n,), -1, device=device, dtype=torch.long)
            valid_claim = cand_obs >= 0
            absorbed_dup = torch.zeros(m, device=device, dtype=torch.bool)
            if valid_claim.any():
                c_obs = cand_obs[valid_claim]
                c_score = cand_dz[valid_claim] - a_count[valid_claim].float() * 1000.0
                best_obs_score = torch.full((n,), float("inf"), device=device, dtype=torch.float32)
                best_obs_score.scatter_reduce_(0, c_obs, c_score, reduce="amin", include_self=True)
                winners = torch.nonzero(valid_claim, as_tuple=True)[0]
                win_mask = c_score <= best_obs_score[c_obs] + 1e-6
                win_own = winners[win_mask]
                win_obs = c_obs[win_mask]
                claimed_by[win_obs] = win_own
                exact = claimed_by[win_obs] == win_own
                matched_own = win_own[exact]
                matched_obs = win_obs[exact]
                # Static duplicates with count < 3 that hit an already-claimed obs are absorbed
                losers = winners[~win_mask]
                if len(losers):
                    absorbed_dup[losers] = (~a_mov[losers]) & (a_count[losers] < 3)
            else:
                matched_obs = torch.empty((0,), device=device, dtype=torch.long)
                matched_own = torch.empty((0,), device=device, dtype=torch.long)

            obs_accepted = torch.zeros(n, device=device, dtype=torch.bool)
            if len(matched_obs):
                obs_accepted[matched_obs] = True

            if len(matched_own):
                samples = a_count[matched_own].float()[:, None]
                w = 1.0 / (1.0 + samples)
                new_ref = a_ref[matched_own] + (frame.time - a_ref[matched_own]) * w[:, 0]
                a_lin[matched_own] = (a_lin[matched_own] * samples + lin_now[matched_obs]) / (samples + 1.0)
                a_last_rgb[matched_own] = rgb_now[matched_obs]
                a_known[matched_own] &= known_now[matched_obs]
                a_last[matched_own] = frame.time
                a_count[matched_own] += 1

                if position_only:
                    a_xyz[matched_own] = (a_xyz[matched_own] * samples + xyz_now[matched_obs]) / (samples + 1.0)
                else:
                    old_at_new = a_xyz[matched_own] + (a_vel[matched_own] * (new_ref - a_ref[matched_own])[:, None]).float()
                    obs_at_new = xyz_now[matched_obs] + (vel_now[matched_obs] * (new_ref - frame.time)[:, None]).float()
                    a_xyz[matched_own] = (old_at_new * samples + obs_at_new) / (samples + 1.0)
                    a_vel[matched_own] = (a_vel[matched_own] * samples + vel_now[matched_obs]) / (samples + 1.0)
                a_ref[matched_own] = new_ref

            active_matched = torch.zeros(m, device=device, dtype=torch.bool)
            if len(matched_own):
                active_matched[matched_own] = True
            missing = torch.nonzero(~active_matched & ~absorbed_dup, as_tuple=True)[0]

            surviving_missing = torch.empty((0,), device=device, dtype=torch.long)
            if len(missing):
                m_mov = a_mov[missing]
                mov_missing = missing[m_mov]
                surviving_mov = torch.empty((0,), device=device, dtype=torch.long)
                if len(mov_missing):
                    grace = (frame.time - a_last[mov_missing]) <= 1.5 * step
                    surviving_mov = mov_missing[grace]
                    closed_mov = mov_missing[~grace]
                    if len(closed_mov):
                        keep_emit = a_count[closed_mov] >= min_mov
                        if keep_emit.any():
                            e = closed_mov[keep_emit]
                            emit(a_xyz[e], a_lin[e], a_vel[e], a_first[e], a_last[e], a_ref[e], a_count[e], a_mov[e])

                stat_missing = missing[~m_mov]
                if len(stat_missing):
                    if empty_evidence is None:
                        keep_emit = a_count[stat_missing] >= min_stat
                        if keep_emit.any():
                            e = stat_missing[keep_emit]
                            emit(a_xyz[e], a_lin[e], a_vel[e], a_first[e], a_last[e], a_ref[e], a_count[e], a_mov[e])
                    else:
                        changed = torch.zeros(len(stat_missing), device=device, dtype=torch.bool)
                        s_xyz = a_xyz[stat_missing]
                        for c, (sel_v, obs_map, obs_z) in enumerate(obs_maps):
                            if obs_map is None or not len(sel_v):
                                continue
                            cam_p = s_xyz @ poses[c, :, :3].T + poses[c, :, 3]
                            zs = cam_p[:, 2]
                            safe_zs = zs.clamp_min(1e-4)
                            us = intrinsics[c, 0, 0] * cam_p[:, 0] / safe_zs + intrinsics[c, 0, 2]
                            vs = intrinsics[c, 1, 1] * cam_p[:, 1] / safe_zs + intrinsics[c, 1, 2]
                            in_b = (zs > 1e-4) & (us >= 0.0) & (vs >= 0.0) & (us < width - 0.5) & (vs < height - 0.5)
                            if not in_b.any():
                                continue
                            idx_b = torch.nonzero(in_b, as_tuple=True)[0]
                            px = us[in_b].round().long().clamp_(0, width - 1)
                            py = vs[in_b].round().long().clamp_(0, height - 1)
                            hit = obs_map[py * width + px]
                            has_hit = hit >= 0
                            if not has_hit.any():
                                continue
                            idx_h = idx_b[has_hit]
                            obs_idx = sel_v[hit[has_hit]]
                            zo = obs_z[py[has_hit] * width + px[has_hit]]
                            dz = (zo - zs[idx_h]).abs()
                            near = dz <= _disparity_depth_tol(zo, z_med, depth_rel)
                            if near.any():
                                idx_n = idx_h[near]
                                obs_n = obs_idx[near]
                                c_diff = (
                                    ((rgb_now[obs_n] - a_last_rgb[stat_missing[idx_n]]).abs().amax(dim=1) > color_tol)
                                    | ((rgb_now[obs_n] - a_anchor_rgb[stat_missing[idx_n]]).abs().amax(dim=1) > color_tol)
                                )
                                changed[idx_n[c_diff]] = True

                        single_m = a_count[stat_missing] < 2
                        stale_m = (frame.time - a_last[stat_missing]) > 12.0 * step
                        transient_stale = stale_m & (a_count[stat_missing] < max(2, num_frames // 4))
                        need_occ = ~(changed | single_m | transient_stale)
                        empty_m = torch.zeros(len(stat_missing), device=device, dtype=torch.bool)
                        if need_occ.any():
                            occ_idx = stat_missing[need_occ]
                            votes = empty_evidence(frame_index, a_xyz[occ_idx], None, frame.time)
                            empty_m[need_occ] = torch.as_tensor(votes, device=device, dtype=torch.bool)

                        close_stat = empty_m | changed | single_m | transient_stale
                        ended = stat_missing[close_stat]
                        if len(ended):
                            keep_emit = a_count[ended] >= min_stat
                            if keep_emit.any():
                                e = ended[keep_emit]
                                end_t = torch.where(
                                    (single_m | transient_stale)[close_stat][keep_emit],
                                    a_last[e],
                                    torch.full_like(a_last[e], previous_time),
                                )
                                emit(a_xyz[e], a_lin[e], a_vel[e], a_first[e], end_t, a_ref[e], a_count[e], a_mov[e])
                        surviving_missing = stat_missing[~close_stat]
                if len(surviving_mov):
                    surviving_missing = (
                        torch.cat((surviving_missing, surviving_mov))
                        if len(surviving_missing)
                        else surviving_mov
                    )

            keep_active = torch.cat((matched_own, surviving_missing)) if len(surviving_missing) else matched_own
            unmatched_obs = torch.nonzero(~obs_accepted, as_tuple=True)[0]

            if len(unmatched_obs):
                a_xyz = torch.cat((a_xyz[keep_active], xyz_now[unmatched_obs]), dim=0)
                a_lin = torch.cat((a_lin[keep_active], lin_now[unmatched_obs]), dim=0)
                a_last_rgb = torch.cat((a_last_rgb[keep_active], rgb_now[unmatched_obs]), dim=0)
                a_anchor_rgb = torch.cat((a_anchor_rgb[keep_active], rgb_now[unmatched_obs]), dim=0)
                a_vel = torch.cat((a_vel[keep_active], vel_now[unmatched_obs]), dim=0)
                a_first = torch.cat((a_first[keep_active], first_now[unmatched_obs]), dim=0)
                a_last = torch.cat((a_last[keep_active], last_now[unmatched_obs]), dim=0)
                a_ref = torch.cat((a_ref[keep_active], ref_now[unmatched_obs]), dim=0)
                a_count = torch.cat((a_count[keep_active], count_now[unmatched_obs]), dim=0)
                a_mov = torch.cat((a_mov[keep_active], mov_now[unmatched_obs]), dim=0)
                a_known = torch.cat((a_known[keep_active], known_now[unmatched_obs]), dim=0)
            else:
                a_xyz = a_xyz[keep_active]
                a_lin = a_lin[keep_active]
                a_last_rgb = a_last_rgb[keep_active]
                a_anchor_rgb = a_anchor_rgb[keep_active]
                a_vel = a_vel[keep_active]
                a_first = a_first[keep_active]
                a_last = a_last[keep_active]
                a_ref = a_ref[keep_active]
                a_count = a_count[keep_active]
                a_mov = a_mov[keep_active]
                a_known = a_known[keep_active]

            previous_time = frame.time

        if len(a_xyz):
            keep_mov = a_mov & (a_count >= min_mov)
            keep_stat = (~a_mov) & (a_count >= min_stat)
            keep_end = keep_mov | keep_stat
            if keep_end.any():
                e = torch.nonzero(keep_end, as_tuple=True)[0]
                end_t = torch.where(~a_mov[e], torch.full_like(a_last[e], final_stamp), a_last[e])
                emit(a_xyz[e], a_lin[e], a_vel[e], a_first[e], end_t, a_ref[e], a_count[e], a_mov[e])

    if not emitted_chunks:
        raise ValueError("No verified trajectories to merge")
    import gc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    merged_fields = []
    for k in Trajectories.__dataclass_fields__:
        parts = [getattr(c, k) for c in emitted_chunks]
        merged_fields.append(np.concatenate(parts))
        for c in emitted_chunks:
            setattr(c, k, None)
        del parts
        gc.collect()
    emitted_chunks.clear()
    return Trajectories(*merged_fields)
