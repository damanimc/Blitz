"""Connect simultaneous UFM observations to the calibrated 6DoF solver."""

from collections import Counter
from math import prod
from time import perf_counter

import cv2
import numpy as np
import torch

from camera_colors import CameraColors
from pair_graph import camera_pairs
from subframe import SubframeSolver
from trajectory_init import OwnerFrame


def camera_batches(centers):
    """Cover a wide rig with overlapping groups of at most eight cameras."""
    pending = set(range(len(centers)))
    while pending:
        anchor = min(pending)
        near = np.argsort(np.linalg.norm(centers-centers[anchor],axis=1),kind="stable")
        new = [index for index in near if index in pending][:6]
        pending.difference_update(new)
        neighbors = [index for index in near if index not in new]
        yield new + neighbors[:min(8-len(new),max(2,4-len(new)))]


def camera_batches_for_pairs(centers, global_pairs):
    """Cover a wide rig and all global closest-N pairs in overlapping <=8-camera batches."""
    n = len(centers)
    if n <= 8:
        return [(list(range(n)), list(global_pairs))]
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    adj = [set() for _ in range(n)]
    for a, b in global_pairs:
        adj[a].add(b)
        adj[b].add(a)
    uncovered_edges = set(global_pairs)
    uncovered_cams = set(range(n))
    batches = []
    while uncovered_edges or uncovered_cams:
        if uncovered_edges:
            edge_counts = Counter()
            for a, b in uncovered_edges:
                edge_counts[a] += 1
                edge_counts[b] += 1
            anchor = max(edge_counts, key=lambda c: (edge_counts[c], -c))
        else:
            anchor = min(uncovered_cams)
        batch = [anchor]
        batch_set = {anchor}
        # First add direct uncovered-edge neighbors of anchor, closest first.
        direct = sorted(
            [c for c in adj[anchor] if (min(anchor, c), max(anchor, c)) in uncovered_edges],
            key=lambda c: (distances[anchor, c], c),
        )
        for c in direct:
            if len(batch) >= 8:
                break
            if c not in batch_set:
                batch.append(c)
                batch_set.add(c)
        # Fill remaining slots up to 8 prioritizing cameras connected by uncovered edges
        # to the current batch, then spatially closest cameras to anchor.
        near = [int(c) for c in np.argsort(distances[anchor], kind="stable") if int(c) not in batch_set]
        near.sort(key=lambda c: (
            -sum(1 for b in batch if (min(b, c), max(b, c)) in uncovered_edges),
            distances[anchor, c],
            c,
        ))
        for c in near:
            if len(batch) >= 8:
                break
            batch.append(c)
            batch_set.add(c)
        pos = {cam: idx for idx, cam in enumerate(batch)}
        local_pairs = []
        covered_now = []
        for a, b in global_pairs:
            if a in pos and b in pos:
                ia, ib = pos[a], pos[b]
                local_pairs.append((min(ia, ib), max(ia, ib)))
                if (a, b) in uncovered_edges:
                    covered_now.append((a, b))
        for edge in covered_now:
            uncovered_edges.discard(edge)
        uncovered_cams.difference_update(batch_set)
        if local_pairs:
            batches.append((batch, sorted(set(local_pairs))))
    return batches


def voxel_winners(cells, observations, error):
    """Select one track per spatial cell, ordered lexicographically by cell."""
    low = cells.amin(0)
    bounds = torch.stack((low,cells.amax(0))).tolist()
    spans = [last-first+1 for first,last in zip(*bounds)]
    if prod(spans) <= torch.iinfo(torch.int64).max:
        x,y,z = (cells - low).unbind(1)
        keys = (x*spans[1] + y)*spans[2] + z
        unique,inverse = torch.unique(keys,return_inverse=True)
    else:
        unique,inverse = torch.unique(cells,dim=0,return_inverse=True)

    by_error = torch.argsort(error,stable=True)
    order = by_error[torch.argsort(-observations[by_error],stable=True)]
    winners = torch.full((len(unique),),len(order),device=cells.device,dtype=torch.int64)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order),device=cells.device)
    winners.scatter_reduce_(0,inverse,rank,reduce="amin")
    return order[winners]


def changed_pixels(images, previous):
    """Dilated mask of pixels whose 3x3 mean RGB change reaches 10 levels.

    Each camera is reduced independently, so working one camera at a time gives the
    batched result without materializing several float copies of the whole rig.
    """
    masks = torch.empty(images.shape[:3], device=images.device, dtype=torch.uint8)
    for camera in range(images.shape[0]):
        delta = (images[camera].float() - previous[camera].float()).permute(2, 0, 1)[None]
        smooth_diff = torch.nn.functional.avg_pool2d(delta, kernel_size=3, stride=1, padding=1).abs().amax(dim=1, keepdim=True)
        del delta
        changed = (smooth_diff >= 10.0).float()
        del smooth_diff
        masks[camera] = torch.nn.functional.max_pool2d(changed, kernel_size=3, stride=1, padding=1)[0, 0] > 0
    return masks


def first_in_voxel(cells):
    """Keep the first row in each cell, in lexicographic cell order."""
    if not len(cells):
        return np.empty(0,dtype=np.intp)
    low, high = cells.min(axis=0),cells.max(axis=0)
    limit = 1 << 63
    if np.isfinite(low).all() and np.isfinite(high).all():
        first, last = tuple(map(int,low)),tuple(map(int,high))
        spans = [b-a+1 for a,b in zip(first,last)]
        if min(first) >= -limit and max(last) < limit and prod(spans) < limit:
            # Linearized integer keys preserve coordinate order without sorting
            # structured records or changing which batch wins an equal cell.
            keys = cells[:,0].astype(np.int64)-first[0]
            for axis in (1,2):
                keys *= spans[axis]
                keys += cells[:,axis].astype(np.int64)-first[axis]
            return np.unique(keys,return_index=True)[1]
    return np.unique(cells,axis=0,return_index=True)[1]


class SubframeSeeds:
    def __init__(self, fps, interval, stride, confidence, neighbors=0, fit_motion=True,
                 max_exposure_gap=0., *, track_exposure=False, seed_selection="support", depth_edge_relative=0.,
                 source_lenses=None, owner_projection="measured", cross_view_filter=False, verify_depth_color=0,
                 temporal_window=1, depth_resolution=0):
        if interval is None or interval <= 0:
            raise ValueError("Subframe initialization needs a known capture cadence")
        self.clip_seconds = 1 / (fps * interval)
        self.stride = stride
        self.confidence = confidence
        self.neighbors = neighbors
        self.fit_motion = fit_motion
        self.max_exposure_gap = max_exposure_gap
        self.track_exposure = track_exposure or bool(max_exposure_gap)
        self._mask_grid_cache = {}
        self.seed_selection = seed_selection
        self.depth_edge_relative = depth_edge_relative
        self.source_lenses = source_lenses
        self.owner_projection = owner_projection
        self.cross_view_filter = cross_view_filter
        self.verify_depth_color = verify_depth_color
        self.rejected_depth = 0
        self.rejected_color = 0
        self.ray_fallback_recovered = 0
        self.camera_colors = None
        self.collect_colors = False
        self.cross_view_observations_rejected = 0
        self.owned_pixels = 0
        self.raster_pixels = 0
        self.depth_edge_observations_rejected = 0
        self.visible_before_budget = 0
        self.single_view_before_budget = 0
        self.single_view_retained = 0
        self.matched_pairs = 0
        self.temporal_window = int(temporal_window)
        self.depth_resolution = int(depth_resolution)
        self._rolling_next = None
        self._prev_frame_poses = None
        self._prev_frame_images = None
        self._static_ref_thumbs = {}
        self._static_pair_maps = {}
        self.reused_pairs = 0
        self.mapping_seconds = 0.
        self.solver_seconds = 0.
        self.owner_seconds = 0.
        self.saved_tracks = None
        self.cache_tracks = None
        self.capture_timed_frames = False
        self.last_timed_frame = None
        self.solver = SubframeSolver()

    @staticmethod
    def _prepare_timed_grids(rect_stack, masks_list, gw, gh):
        is_list = isinstance(rect_stack, (list, tuple))
        if is_list:
            n = len(rect_stack)
            device = rect_stack[0].device
            height, width = rect_stack[0].shape[:2]
        else:
            n, height, width, _ = rect_stack.shape
            device = rect_stack.device
        if (width, height) == (gw, gh):
            rgb_grid = torch.stack(rect_stack) if is_list else rect_stack
        else:
            # Downsample in small chunks to avoid materializing a full-rig float32 copy (~570 MB for 23x1080p).
            rgb_grid = torch.empty((n, gh, gw, 3), device=device, dtype=torch.uint8)
            chunk = 4
            for start in range(0, n, chunk):
                stop = min(n, start + chunk)
                sub = torch.stack(rect_stack[start:stop]) if is_list else rect_stack[start:stop]
                rgb_grid[start:stop] = (
                    torch.nn.functional.interpolate(
                        sub.permute(0, 3, 1, 2).float(), size=(gh, gw), mode="area"
                    )
                    .round()
                    .clamp_(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                )
        mask_grid = []
        my = ((torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * (height / float(gh))).long().clamp_(0, height - 1)
        mx = ((torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * (width / float(gw))).long().clamp_(0, width - 1)
        for m in masks_list:
            if m is None:
                mask_grid.append(None)
            else:
                mt = m if isinstance(m, torch.Tensor) else torch.as_tensor(m, device=device)
                mt = mt.to(device=device, dtype=torch.bool)
                mask_grid.append(mt if (width, height) == (gw, gh) else mt[my[:, None], mx[None, :]])
        return rgb_grid, mask_grid

    @staticmethod
    def _extract_batch_timed(xyz_t, vel_t, uv_t, poses, phase, gw, gh, width, height, rgb_grid, mask_grid, cam_slots):
        if xyz_t.numel() == 0:
            return None
        device = xyz_t.device
        nc = len(cam_slots)
        u_g = uv_t[:, :, 0] * (gw / float(width))
        v_g = uv_t[:, :, 1] * (gh / float(height))
        gx = torch.floor(u_g).long()
        gy = torch.floor(v_g).long()
        inside = torch.isfinite(uv_t).all(dim=2) & (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
        pz = torch.as_tensor(poses[:, 2, :3], device=device, dtype=torch.float32)
        p3 = torch.as_tensor(poses[:, 2, 3], device=device, dtype=torch.float32)
        ph = torch.as_tensor(phase, device=device, dtype=torch.float32)
        z_cam = xyz_t @ pz.T + (vel_t @ pz.T) * ph[None, :] + p3[None, :]
        inside &= torch.isfinite(z_cam) & (z_cam > 0)
        for c, slot in enumerate(cam_slots):
            mg = mask_grid[slot]
            if mg is not None:
                inside[:, c] &= mg[gy[:, c].clamp(0, gh - 1), gx[:, c].clamp(0, gw - 1)]
        multi = torch.nonzero(inside.sum(dim=1) >= 2).flatten()
        if multi.numel() == 0:
            return None
        xyz_m = xyz_t.index_select(0, multi)
        vel_m = vel_t.index_select(0, multi)
        gx_m = gx.index_select(0, multi)
        gy_m = gy.index_select(0, multi)
        z_m = z_cam.index_select(0, multi)
        ins_m = inside.index_select(0, multi)

        max_i64 = torch.iinfo(torch.int64).max
        owned = []
        area = gh * gw
        for c in range(nc):
            vc = torch.nonzero(ins_m[:, c]).flatten()
            if vc.numel() == 0:
                continue
            pix_c = gy_m[vc, c] * gw + gx_m[vc, c]
            z_bits = z_m[vc, c].contiguous().view(torch.int32).to(torch.int64)
            packed = (z_bits << 32) | vc
            best = torch.full((area,), max_i64, device=device, dtype=torch.int64)
            best.scatter_reduce_(0, pix_c, packed, reduce="amin", include_self=True)
            valid_best = best[best < max_i64]
            if valid_best.numel() > 0:
                owned.append(valid_best & 0xFFFFFFFF)
        if not owned:
            return None
        win = torch.unique(torch.cat(owned))
        xyz_w = xyz_m.index_select(0, win)
        vel_w = vel_m.index_select(0, win)
        gx_w = gx_m.index_select(0, win)
        gy_w = gy_m.index_select(0, win)
        z_w = z_m.index_select(0, win)
        ins_w = ins_m.index_select(0, win)

        rgb_cols = []
        for c, slot in enumerate(cam_slots):
            rgb_cols.append(rgb_grid[slot, gy_w[:, c].clamp(0, gh - 1), gx_w[:, c].clamp(0, gw - 1)])
        rgb_w = torch.stack(rgb_cols, dim=1)  # (M_b, nc, 3) uint8
        rgb_i16 = rgb_w.to(torch.int16)
        ia, ib = torch.triu_indices(nc, nc, offset=1, device=device)
        n_win = len(win)
        has_pair = torch.zeros(n_win, device=device, dtype=torch.bool)
        if ia.numel() > 0:
            chunk = 131_072
            for start in range(0, n_win, chunk):
                stop = min(n_win, start + chunk)
                l1 = (rgb_i16[start:stop, ia] - rgb_i16[start:stop, ib]).abs().sum(dim=-1)
                both_in = ins_w[start:stop, ia] & ins_w[start:stop, ib]
                has_pair[start:stop] = (both_in & (l1 <= 91)).any(dim=1)
        keep_tr = torch.nonzero(has_pair).flatten()
        if keep_tr.numel() == 0:
            return None
        xyz_w = xyz_w.index_select(0, keep_tr)
        vel_w = vel_w.index_select(0, keep_tr)
        gx_w = gx_w.index_select(0, keep_tr)
        gy_w = gy_w.index_select(0, keep_tr)
        z_w = z_w.index_select(0, keep_tr)
        ins_w = ins_w.index_select(0, keep_tr)
        rgb_w = rgb_w.index_select(0, keep_tr)

        order_c = sorted(range(nc), key=lambda c: cam_slots[c])
        if order_c != list(range(nc)):
            oc_t = torch.tensor(order_c, device=device, dtype=torch.long)
            gx_w = gx_w.index_select(1, oc_t)
            gy_w = gy_w.index_select(1, oc_t)
            z_w = z_w.index_select(1, oc_t)
            ins_w = ins_w.index_select(1, oc_t)
            rgb_w = rgb_w.index_select(1, oc_t)
        slots_sorted = torch.tensor([cam_slots[c] for c in order_c], device=device, dtype=torch.uint8)
        tr_idx, c_idx = torch.nonzero(ins_w, as_tuple=True)
        deg = ins_w.sum(dim=1).to(torch.uint8)
        return (
            xyz_w,
            vel_w,
            deg,
            tr_idx,
            slots_sorted[c_idx],
            gx_w[tr_idx, c_idx].to(torch.uint16),
            gy_w[tr_idx, c_idx].to(torch.uint16),
            z_w[tr_idx, c_idx],
            rgb_w[tr_idx, c_idx],
        )

    def fit_colors(self, frames, calibrations, times, load_rgb, model, masks):
        if hasattr(CameraColors, "fit_fast") and not self.saved_tracks and model is not None:
            self.camera_colors = CameraColors.fit_fast(
                frames, calibrations, times, load_rgb, model, self.solver, masks=masks,
                neighbors=self.neighbors, max_exposure_gap=self.max_exposure_gap,
                clip_seconds=self.clip_seconds, confidence=self.confidence,
                source_lenses=self.source_lenses,
            )
            return self.camera_colors
        self.camera_colors = CameraColors(calibrations)
        self.collect_colors = True
        matched,reused = self.matched_pairs,self.reused_pairs
        try:
            count = min(len(frames),5)
            sampled = sorted({i*(len(frames)-1)//max(1,count-1) for i in range(count)})
            self.camera_colors.sampled_groups = sampled
            self.camera_colors.validation_groups = [index for ordinal,index in enumerate(sampled)
                                                    if ordinal%5 == 0]
            for ordinal,index in enumerate(sampled):
                self.camera_colors.validation = ordinal%5 == 0
                self.frame(frames[index],calibrations,times,load_rgb,model,None,masks)
            self.camera_colors.fit(self.solver)
        finally:
            self.collect_colors = False
            self.matched_pairs,self.reused_pairs = matched,reused
        return self.camera_colors

    def prepare_view(self,index,path,load_rgb,model,preloaded=None):
        rectified = preloaded[index] if preloaded is not None and index in preloaded else load_rgb(path)
        raw = load_rgb(self.source_lenses[index][0]) if self.source_lenses is not None else rectified
        return rectified,raw,None if self.saved_tracks else model.prepare(raw)

    def pairs(self, centers, timestamps):
        eligible = None
        if self.max_exposure_gap:
            delta = np.abs(timestamps[:,None]-timestamps[None,:])*self.clip_seconds
            eligible = delta <= self.max_exposure_gap
        return camera_pairs(centers,self.neighbors,eligible)

    @torch.inference_mode()
    def frame(self, frame, calibrations, times, load_rgb, model, budget, masks, depth_output=None, preloaded=None,
              next_frame=None):
        self.last_timed_frame = None
        if (self.temporal_window == 2 and next_frame is not None and not self.collect_colors
                and not self.saved_tracks and self.fit_motion
                and 2 <= len(frame) <= 4 and len(next_frame) == len(frame)):
            return self._solve_two_frame(frame, next_frame, calibrations, times, load_rgb, model, budget, masks,
                                         depth_output=depth_output, preloaded=preloaded)
        if (self.temporal_window == 2 and next_frame is None and self._rolling_next is not None
                and self._rolling_next[0] == tuple(idx for idx, _ in frame)):
            _, curr_shared, curr_raw_gpu, _, curr_spatial_maps = self._rolling_next
            self._rolling_next = None
            pair_cache = {(frame[i][0], frame[j][0]): field for (i, j), field in curr_spatial_maps.items()}
            self.reused_pairs += len(pair_cache) // 2
            return self.solve_batch(
                frame, calibrations, times, load_rgb, model, budget, masks,
                prepare_view=lambda idx, path: curr_shared[idx],
                pair_cache=pair_cache, depth_output=depth_output, all_pairs_cached=True,
                raw_gpu=curr_raw_gpu,
            )
        if len(frame) <= 8:
            return self.solve_batch(frame,calibrations,times,load_rgb,model,budget,masks,
                                    depth_output=depth_output,preloaded=preloaded)
        poses = np.array([calibrations[index][4:] for index,_ in frame]).reshape(-1,3,4)
        centers = -np.einsum("nji,nj->ni",poses[:,:,:3],poses[:,:,3])
        timestamps = np.array([times[index] for index,_ in frame])
        stamp = float(np.median(timestamps))
        global_pairs = self.pairs(centers,timestamps)
        batch_plan = camera_batches_for_pairs(centers,global_pairs)
        if not batch_plan:
            empty = np.empty((0,3),dtype=np.float32)
            exposure = np.empty(0,dtype=np.float64) if self.track_exposure else None
            return OwnerFrame(stamp,empty,empty,empty,exposure)
        batches = [b for b, _ in batch_plan]
        planned = [p for _, p in batch_plan]
        if budget is not None and budget < len(batches):
            raise ValueError("Raise the seed budget to cover every camera group")

        # Prepare every camera once, deduplicating 1080p GPU uploads when the model supports batched GPU prepare.
        shared_frames = {}
        all_prepared = []
        raw_gpu = {}
        rect_gpu = {}
        mask_gpu = {}
        batch_prepare = getattr(model, "prepare_batch_device", None)
        use_batched_gpu_prepare = (batch_prepare is not None and torch.cuda.is_available()
                                   and getattr(model, "resize", "") == "antialias")
        if use_batched_gpu_prepare:
            gpu_device = torch.device("cuda")
            raw_list = []
            rect_list = []
            for view_index, path in frame:
                rectified = preloaded[view_index] if preloaded is not None and view_index in preloaded else load_rgb(path)
                raw = load_rgb(self.source_lenses[view_index][0]) if self.source_lenses is not None else rectified
                raw_t = torch.from_numpy(raw).to(device=gpu_device, non_blocking=True)
                raw_gpu[view_index] = raw_t
                raw_list.append(raw_t)
                rect_list.append((view_index, rectified, raw))
            all_prepared = batch_prepare(raw_list)
            for (view_index, rectified, raw), prep in zip(rect_list, all_prepared):
                shared_frames[view_index] = (rectified, raw, prep)
        else:
            for idx, (view_index, path) in enumerate(frame):
                val = self.prepare_view(view_index, path, load_rgb, model, preloaded=preloaded)
                shared_frames[view_index] = val
                all_prepared.append(val[2])
        raw0 = shared_frames[frame[0][0]][1]
        height, width = raw0.shape[:2]
        model_width, model_height = model.size
        device = torch.device("cuda") if self.saved_tracks else all_prepared[0].pixels.device
        centers_grid = None if self.saved_tracks else torch.as_tensor(model.centers, device=device, dtype=torch.float32)
        scale = torch.tensor([width / model_width, height / model_height], device=device)
        gh, gw = max(1, model_height // self.stride), max(1, model_width // self.stride)

        maps = {}
        events = None
        if device.type == "cuda":
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record()

        # Automatic static-rig pair reuse: if both cameras in a pair have identical
        # calibration and zero smoothed RGB change vs their reference frame, reuse
        # cached (flow, conf) maps with zero quality loss.
        cam_keys = None
        cam_static = None
        pairs_to_run = [] if self.saved_tracks else list(global_pairs)
        if not self.saved_tracks and not self.collect_colors and device.type == "cuda" and len(global_pairs) > 0:
            cam_keys = [tuple(round(float(x), 5) for x in calibrations[idx]) for idx, _ in frame]
            cam_static = [False] * len(frame)
            diff_indices = []
            diff_tensors = []
            for ci, ((view_index, _), ckey) in enumerate(zip(frame, cam_keys)):
                raw_t = raw_gpu.get(view_index)
                if raw_t is None:
                    raw_t = torch.from_numpy(shared_frames[view_index][1]).to(device=device, non_blocking=True)
                    raw_gpu[view_index] = raw_t
                thumb = torch.nn.functional.interpolate(
                    raw_t.permute(2, 0, 1)[None].float(), size=(gh, gw), mode="area"
                )
                ref_key = (ckey, gh, gw)
                ref_thumb = self._static_ref_thumbs.get(ref_key)
                if ref_thumb is None:
                    self._static_ref_thumbs[ref_key] = thumb.to(torch.uint8).cpu()
                else:
                    delta = thumb - ref_thumb.to(device=device, dtype=torch.float32)
                    diff_indices.append(ci)
                    diff_tensors.append(torch.nn.functional.avg_pool2d(delta, kernel_size=3, stride=1, padding=1).abs().amax())
            if diff_tensors:
                for ci, is_st in zip(diff_indices, torch.stack(diff_tensors).lt(8.0).tolist()):
                    cam_static[ci] = bool(is_st)
            pairs_to_run = []
            for first, second in global_pairs:
                pkey = (cam_keys[first], cam_keys[second], gh, gw)
                if cam_static[first] and cam_static[second] and pkey in self._static_pair_maps:
                    ab_cpu, ba_cpu = self._static_pair_maps[pkey]
                    maps[(frame[first][0], frame[second][0])] = ab_cpu.to(device=device, dtype=torch.float32)
                    maps[(frame[second][0], frame[first][0])] = ba_cpu.to(device=device, dtype=torch.float32)
                    self.reused_pairs += 1
                else:
                    pairs_to_run.append((first, second))

        infer_pairs = getattr(model, "iter_pairs_device", None)
        inferred_pairs = None if (infer_pairs is None or not pairs_to_run) else infer_pairs(all_prepared, pairs_to_run)
        for first, second in pairs_to_run:
            self.matched_pairs += 1
            inferred = None if inferred_pairs is None else next(inferred_pairs)
            pair_out = []
            for side, (a, b) in enumerate(((first, second), (second, first))):
                direction = frame[a][0], frame[b][0]
                flow, confidence = inferred[side] if inferred is not None else model.directed_device(all_prepared[a], all_prepared[b])
                field = torch.cat(((centers_grid + flow) * scale, confidence[..., None]), dim=-1)
                packed = field
                if self.stride != 1:
                    sampled = torch.nn.functional.interpolate(
                        field.permute(2, 0, 1)[None], size=(gh, gw), mode="bilinear", align_corners=False)
                    packed = sampled[0].permute(1, 2, 0)
                maps[direction] = packed
                pair_out.append(packed)
            if cam_keys is not None:
                pkey = (cam_keys[first], cam_keys[second], gh, gw)
                if pkey not in self._static_pair_maps and len(self._static_pair_maps) < 256:
                    self._static_pair_maps[pkey] = (
                        pair_out[0].detach().to(dtype=torch.float16, device="cpu"),
                        pair_out[1].detach().to(dtype=torch.float16, device="cpu"),
                    )
        if events:
            events[1].record()
        # Release UFM encoder/U-Net feature tensors before the batched 6DoF solves so
        # 20-24 camera rigs stay inside 8 GB VRAM without WDDM PCIe paging.
        all_prepared.clear()
        inferred_pairs = None
        for idx in list(shared_frames.keys()):
            cv_img, raw_img, _ = shared_frames[idx]
            shared_frames[idx] = (cv_img, raw_img, None)

        pair_uses = Counter(tuple(sorted((frame[batch[a]][0], frame[batch[b]][0])))
                            for batch, pairs in zip(batches, planned) for a, b in pairs)
        self.reused_pairs += sum(len(pairs) for pairs in planned) - len(global_pairs)

        def prepare_view(index, path):
            return shared_frames[index]

        # Pre-upload per-camera RGB & mask tensors ONCE per frame instead of repeating per batch.
        if device.type == "cuda":
            apply_color_gpu = (
                self.camera_colors is not None
                and not self.collect_colors
                and self.source_lenses is None
                and self.camera_colors.tables is not None
            )
            if apply_color_gpu:
                tables_t = getattr(self, "_color_tables_gpu", None)
                if tables_t is None or tables_t[0] is not self.camera_colors.tables or tables_t[1].device != device:
                    tables_t = (self.camera_colors.tables, torch.as_tensor(self.camera_colors.tables, device=device, dtype=torch.uint8))
                    self._color_tables_gpu = tables_t
                lut_gpu = tables_t[1]
                gains_arr = self.camera_colors.gains
                cam_ids_map = self.camera_colors.camera_ids
                for index, _ in frame:
                    raw_t = raw_gpu.get(index)
                    if raw_t is None:
                        raw_t = torch.from_numpy(shared_frames[index][1]).to(device=device, non_blocking=True)
                        raw_gpu[index] = raw_t
                    cid = cam_ids_map[index]
                    if np.all(gains_arr[cid] == 1):
                        rect_gpu[index] = raw_t
                    else:
                        idx_i32 = raw_t.to(torch.int32)
                        c_lut = lut_gpu[cid]
                        rect_gpu[index] = torch.stack((
                            c_lut[0][idx_i32[..., 0]],
                            c_lut[1][idx_i32[..., 1]],
                            c_lut[2][idx_i32[..., 2]],
                        ), dim=-1)
                    m = masks.get(index)
                    if m is not None:
                        mask_gpu[index] = torch.as_tensor(m, device=device)
            else:
                all_cv = [shared_frames[index][0] for index, _ in frame]
                if self.camera_colors is not None and not self.collect_colors:
                    all_cv = self.camera_colors.corrected(frame, all_cv)
                for (index, _), cv_img in zip(frame, all_cv):
                    raw_t = raw_gpu.get(index)
                    if raw_t is None:
                        raw_img = shared_frames[index][1]
                        raw_t = torch.from_numpy(raw_img).to(device=device, non_blocking=True)
                        raw_gpu[index] = raw_t
                    if self.source_lenses is not None or (self.camera_colors is not None and not self.collect_colors):
                        rect_gpu[index] = torch.from_numpy(cv_img).to(device=device, non_blocking=True)
                    else:
                        rect_gpu[index] = raw_t
                    m = masks.get(index)
                    if m is not None:
                        mask_gpu[index] = torch.as_tensor(m, device=device)

        frame_depths_gpu = {} if (depth_output is not None and depth_output.internal and device.type == "cuda") else None
        keep_gpu_parts = (device.type == "cuda" and not self.collect_colors
                          and self.owner_projection == "projected" and not self.depth_edge_relative
                          and (depth_output is None or depth_output.internal))
        want_timed = self.capture_timed_frames and not self.collect_colors and len(frame) <= 255
        timed_rgb_grid = timed_mask_grid = None
        timed_parts = [] if want_timed else None
        timed_gw = gw // 2 if (want_timed and len(frame) > 8 and gw >= 400) else gw
        timed_gh = gh // 2 if (want_timed and len(frame) > 8 and gw >= 400) else gh
        if want_timed:
            if rect_gpu:
                rect_list_timed = [rect_gpu[index] for index, _ in frame]
            else:
                all_cv_cpu = [shared_frames[index][0] for index, _ in frame]
                if self.camera_colors is not None and not self.collect_colors:
                    all_cv_cpu = self.camera_colors.corrected(frame, all_cv_cpu)
                rect_list_timed = torch.from_numpy(np.stack(all_cv_cpu)).to(device=device)
            all_masks = [mask_gpu.get(index) if mask_gpu else masks.get(index) for index, _ in frame]
            timed_rgb_grid, timed_mask_grid = self._prepare_timed_grids(rect_list_timed, all_masks, timed_gw, timed_gh)
            del rect_list_timed
        parts = [self.solve_batch([frame[i] for i in batch],calibrations,times,load_rgb,model,
                                  None if budget is None else budget//len(batches)+(number < budget%len(batches)),masks,
                                  pairs=pairs,prepare_view=prepare_view,pair_uses=pair_uses,pair_cache=maps,
                                  depth_output=depth_output,all_pairs_cached=True,
                                  raw_gpu=raw_gpu,rect_gpu=rect_gpu,mask_gpu=mask_gpu,
                                  frame_depths_gpu=frame_depths_gpu,return_gpu=keep_gpu_parts,
                                  timed_ctx=(batch, timed_rgb_grid, timed_mask_grid, timed_parts) if want_timed else None)
                 for number,(batch,pairs) in enumerate(zip(batches,planned))]
        if want_timed and timed_parts:
            xyz_list, tr_list, cam_list, gx_list, gy_list, z_list, rgb_list, deg_list = [], [], [], [], [], [], [], []
            tr_offset = 0
            for b_stamp, xyz_w, vel_w, deg_w, tr_idx, cam_s, gx_s, gy_s, z_s, rgb_s in timed_parts:
                xyz_list.append(xyz_w + float(stamp - b_stamp) * vel_w)
                deg_list.append(deg_w)
                tr_list.append(tr_idx + tr_offset)
                cam_list.append(cam_s)
                gx_list.append(gx_s)
                gy_list.append(gy_s)
                z_list.append(z_s)
                rgb_list.append(rgb_s)
                tr_offset += len(xyz_w)
            xyz_all = torch.cat(xyz_list, dim=0)
            deg_all = torch.cat(deg_list, dim=0)
            tr_all = torch.cat(tr_list, dim=0)
            cam_all = torch.cat(cam_list, dim=0)
            gx_all = torch.cat(gx_list, dim=0)
            gy_all = torch.cat(gy_list, dim=0)
            z_all = torch.cat(z_list, dim=0)
            rgb_all = torch.cat(rgb_list, dim=0)

            max_i64 = torch.iinfo(torch.int64).max
            total_cells = len(frame) * timed_gh * timed_gw
            flat_pix = cam_all.to(torch.int64) * (timed_gh * timed_gw) + gy_all.to(torch.int64) * timed_gw + gx_all.to(torch.int64)
            z_bits = z_all.contiguous().view(torch.int32).to(torch.int64)
            packed = (z_bits << 32) | tr_all
            best = torch.full((total_cells,), max_i64, device=device, dtype=torch.int64)
            best.scatter_reduce_(0, flat_pix, packed, reduce="amin", include_self=True)
            valid_best = best[best < max_i64]
            if valid_best.numel() > 0:
                win_global = torch.unique(valid_best & 0xFFFFFFFF)
                keep_mask = torch.zeros(len(xyz_all), device=device, dtype=torch.bool)
                keep_mask[win_global] = True
                # CUDA boolean indexing supports signed 16-bit storage; preserve the coordinate bits.
                obs_keep = keep_mask[tr_all]
                self.last_timed_frame = (
                    stamp,
                    int(timed_gw),
                    int(timed_gh),
                    [int(idx) for idx, _ in frame],
                    xyz_all[win_global].cpu().numpy(),
                    deg_all[win_global].cpu().numpy(),
                    cam_all[obs_keep].cpu().numpy(),
                    gx_all.view(torch.int16)[obs_keep].cpu().numpy().view(np.uint16),
                    gy_all.view(torch.int16)[obs_keep].cpu().numpy().view(np.uint16),
                    rgb_all[obs_keep].cpu().numpy(),
                )
            timed_parts.clear()
        timed_rgb_grid = timed_mask_grid = None
        if events:
            events[1].synchronize()
            self.mapping_seconds += events[0].elapsed_time(events[1]) / 1000
        if frame_depths_gpu:
            flush_started = perf_counter()
            dw, dh = self.solver._depth_dims(width, height, self.depth_resolution)
            view_ids = list(frame_depths_gpu.keys())
            stacked = torch.stack([frame_depths_gpu[v] for v in view_ids], dim=0)
            arrs = torch.where(torch.isfinite(stacked), stacked.clamp_min(0.), 0.0).reshape(len(view_ids), dh, dw).cpu().numpy()
            for view_idx, arr in zip(view_ids, arrs):
                depth_output.owners_dense(view_idx, arr)
            frame_depths_gpu.clear()
            self.owner_seconds += perf_counter() - flush_started
        raw_gpu.clear()
        rect_gpu.clear()
        mask_gpu.clear()
        maps.clear()
        shared_frames.clear()
        if keep_gpu_parts:
            non_empty = [p for p in parts if p[1].numel() > 0]
            if not non_empty:
                empty = np.empty((0, 3), dtype=np.float32)
                exposure = np.empty(0, dtype=np.float64) if self.track_exposure else None
                return OwnerFrame(stamp, empty, empty, empty, exposure)
            xyz_t = torch.cat([p[1] + float(stamp - p[0]) * p[3] for p in non_empty], dim=0)
            rgb_t = torch.cat([p[2] for p in non_empty], dim=0)
            vel_t = torch.cat([p[3] for p in non_empty], dim=0)
            exp_t = torch.cat([p[4] for p in non_empty], dim=0) if self.track_exposure else None
            sup_t = torch.cat([p[5] for p in non_empty], dim=0)
            err_t = torch.cat([p[6] for p in non_empty], dim=0)
            err_t = torch.where(torch.isfinite(err_t), err_t, float("inf"))
            span = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
            size = max(float(np.median(span)), 1e-3) * .0001
            cells = torch.floor(xyz_t / size).to(torch.int64)
            keep = voxel_winners(cells, sup_t, err_t)
            # On 20-24 camera rigs, 6 overlapping batches can still leave 5-7M points/frame
            # even though Init voxelizes to ~450k/frame; coarsen pre-dedup gently to ~1.2M
            # (still ~3x finer than Init) to cut dense.bin size and Init I/O by ~5x.
            if keep.numel() > 1_500_000:
                scale_up = (keep.numel() / 1_200_000.0) ** 0.5
                cells2 = torch.floor(xyz_t[keep] / (size * scale_up)).to(torch.int64)
                keep = keep[voxel_winners(cells2, sup_t[keep], err_t[keep])]
            xyz = xyz_t[keep].cpu().numpy()
            rgb = rgb_t[keep].cpu().numpy()
            velocity = vel_t[keep].cpu().numpy()
            exposure = exp_t[keep].cpu().numpy() if exp_t is not None else None
            return OwnerFrame(stamp, xyz, rgb, velocity, exposure)
        xyz = np.concatenate([part.xyz+(stamp-part.time)*part.velocity for part in parts])
        rgb = np.concatenate([part.rgb for part in parts])
        velocity = np.concatenate([part.velocity for part in parts])
        exposure = np.concatenate([part.exposure_times for part in parts]) if self.track_exposure else None
        if len(xyz):
            span = np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
            size = max(float(np.median(span)),1e-3)*.0001
            if device.type == "cuda" and len(xyz) >= 4096:
                xyz_t = torch.as_tensor(xyz, device=device, dtype=torch.float32)
                cells = torch.floor(xyz_t / size).to(torch.int64)
                sup_t = (torch.as_tensor(np.concatenate([part.support for part in parts]), device=device)
                         if all(part.support is not None for part in parts)
                         else torch.ones(len(xyz), device=device, dtype=torch.int32))
                if all(part.error is not None for part in parts):
                    err_np = np.concatenate([part.error for part in parts])
                    err_t = torch.as_tensor(np.where(np.isfinite(err_np), err_np, np.inf), device=device, dtype=torch.float32)
                else:
                    err_t = torch.zeros(len(xyz), device=device, dtype=torch.float32)
                keep = voxel_winners(cells, sup_t, err_t).cpu().numpy()
            else:
                if all(part.support is not None for part in parts):
                    sup = np.concatenate([part.support for part in parts])
                    if all(part.error is not None for part in parts):
                        err = np.concatenate([part.error for part in parts])
                        rank = np.lexsort((np.where(np.isfinite(err), err, np.inf), -sup))
                    else:
                        rank = np.argsort(-sup, kind="stable")
                    xyz, rgb, velocity = xyz[rank], rgb[rank], velocity[rank]
                    if exposure is not None:
                        exposure = exposure[rank]
                keep = first_in_voxel(np.floor(xyz/size))
            xyz,rgb,velocity = xyz[keep],rgb[keep],velocity[keep]
            if exposure is not None:
                exposure = exposure[keep]
        return OwnerFrame(stamp,xyz,rgb,velocity,exposure)

    def _prepare_group_cached(self, group, load_rgb, model, preloaded=None):
        batch_prepare = getattr(model, "prepare_batch_device", None)
        use_batched = batch_prepare is not None and torch.cuda.is_available()
        shared = {}
        raw_gpu = {}
        preps = []
        if use_batched:
            gpu_dev = torch.device("cuda")
            raw_list = []
            items = []
            for idx, path in group:
                rectified = preloaded[idx] if preloaded is not None and idx in preloaded else load_rgb(path)
                raw = load_rgb(self.source_lenses[idx][0]) if self.source_lenses is not None else rectified
                raw_t = torch.from_numpy(raw).to(device=gpu_dev, non_blocking=True)
                raw_gpu[idx] = raw_t
                raw_list.append(raw_t)
                items.append((idx, rectified, raw))
            preps = batch_prepare(raw_list)
            for (idx, rectified, raw), p in zip(items, preps):
                shared[idx] = (rectified, raw, p)
        else:
            for idx, path in group:
                val = self.prepare_view(idx, path, load_rgb, model, preloaded=preloaded)
                shared[idx] = val
                raw_gpu[idx] = torch.from_numpy(val[1]).to(device=val[2].pixels.device)
                preps.append(val[2])
        return shared, raw_gpu, preps

    def _solve_two_frame(self, frame, next_frame, calibrations, times, load_rgb, model, budget, masks,
                         depth_output=None, preloaded=None):
        """Solve t and t+1 jointly (2*nc <= 8 views) with rolling 1-frame feature & spatial-pair reuse."""
        nc = len(frame)
        curr_key = tuple(idx for idx, _ in frame)
        next_key = tuple(idx for idx, _ in next_frame)

        if self._rolling_next is not None and self._rolling_next[0] == curr_key:
            _, curr_shared, curr_raw_gpu, curr_preps, curr_spatial_maps = self._rolling_next
        else:
            curr_shared, curr_raw_gpu, curr_preps = self._prepare_group_cached(frame, load_rgb, model, preloaded=preloaded)
            curr_spatial_maps = None

        next_shared, next_raw_gpu, next_preps = self._prepare_group_cached(next_frame, load_rgb, model, preloaded=None)

        curr_raw0 = curr_shared[frame[0][0]][1]
        height, width = curr_raw0.shape[:2]
        model_width, model_height = model.size
        gh, gw = max(1, model_height // self.stride), max(1, model_width // self.stride)
        device = curr_raw_gpu[frame[0][0]].device

        curr_poses = np.asarray([calibrations[idx][4:] for idx, _ in frame], dtype=np.float64).reshape(nc, 3, 4)
        curr_centers = -np.einsum("nji,nj->ni", curr_poses[:, :, :3], curr_poses[:, :, 3])
        curr_timestamps = np.asarray([times[idx] for idx, _ in frame], dtype=np.float64)
        stamp = float(np.median(curr_timestamps))
        spatial_pairs = self.pairs(curr_centers, curr_timestamps)
        if not spatial_pairs:
            empty = np.empty((0, 3), dtype=np.float32)
            exposure = np.empty(0, dtype=np.float64) if self.track_exposure else None
            return OwnerFrame(stamp, empty, empty, empty, exposure)

        # Match only what isn't cached: next_frame spatial pairs + same-camera temporal pairs (+ curr spatial on frame 0).
        all_preps = list(curr_preps) + list(next_preps)
        to_match = []
        if curr_spatial_maps is None:
            curr_spatial_maps = {}
            for a, b in spatial_pairs:
                to_match.append(("curr", a, b))
        else:
            self.reused_pairs += len(spatial_pairs)
        next_spatial_maps = {}
        for a, b in spatial_pairs:
            to_match.append(("next", nc + a, nc + b))
        for c in range(nc):
            to_match.append(("temp", c, nc + c))

        centers_grid = torch.as_tensor(model.centers, device=device, dtype=torch.float32)
        scale = torch.tensor([width / model_width, height / model_height], device=device, dtype=torch.float32)
        maps = torch.full((2 * nc, 2 * nc, gh, gw, 3), -999.0, device=device, dtype=torch.float32)

        events = None
        if device.type == "cuda":
            events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
            events[0].record()

        infer_pairs = getattr(model, "iter_pairs_device", None)
        pair_indices = [(a, b) for _, a, b in to_match]
        inferred_iter = None if infer_pairs is None else infer_pairs(all_preps, pair_indices)
        for (kind, a, b) in to_match:
            self.matched_pairs += 1
            inferred = None if inferred_iter is None else next(inferred_iter)
            for side, (i, j) in enumerate(((a, b), (b, a))):
                flow, conf = inferred[side] if inferred is not None else model.directed_device(all_preps[i], all_preps[j])
                field = torch.cat(((centers_grid + flow) * scale, conf[..., None]), dim=-1)
                if self.stride != 1:
                    field = torch.nn.functional.interpolate(
                        field.permute(2, 0, 1)[None], size=(gh, gw), mode="bilinear", align_corners=False
                    )[0].permute(1, 2, 0)
                maps[i, j].copy_(field)
                if kind == "curr":
                    curr_spatial_maps[(i, j)] = field
                elif kind == "next":
                    next_spatial_maps[(i - nc, j - nc)] = field

        for (i, j), field in curr_spatial_maps.items():
            maps[i, j].copy_(field)

        if events:
            events[1].record()
        # Free temporary match-pair references before solver.

        # Save rolling cache for frame k+1 (next_frame becomes curr_frame next iteration).
        self._rolling_next = (next_key, next_shared, next_raw_gpu, next_preps, next_spatial_maps)

        group_views = list(frame) + list(next_frame)
        nc2 = 2 * nc
        cameras2 = np.asarray([calibrations[idx] for idx, _ in group_views], dtype=np.float64)
        intrinsics2 = np.repeat(np.eye(3)[None], nc2, axis=0)
        intrinsics2[:, 0, 0], intrinsics2[:, 1, 1], intrinsics2[:, 0, 2], intrinsics2[:, 1, 2] = cameras2[:, :4].T
        poses2 = cameras2[:, 4:].reshape(nc2, 3, 4)
        timestamps2 = np.asarray([times[idx] for idx, _ in group_views], dtype=np.float64)
        offsets2 = (timestamps2 - stamp) * self.clip_seconds
        raw_intrinsics2 = distortion2 = None
        if self.source_lenses is not None:
            raw_intrinsics2, distortion2 = (np.stack(rows) for rows in zip(
                *(self.source_lenses[idx][1:] for idx, _ in group_views)))

        curr_images = torch.stack([curr_raw_gpu[idx] for idx, _ in frame], dim=0)
        next_images = torch.stack([next_raw_gpu[idx] for idx, _ in next_frame], dim=0)
        images2 = torch.cat((curr_images, next_images), dim=0)

        motion_mask2 = None
        if device.type == "cuda":
            if (self._prev_frame_poses is not None and self._prev_frame_images is not None and
                    self._prev_frame_poses.shape == curr_poses.shape and
                    self._prev_frame_images.shape == curr_images.shape and
                    self._prev_frame_images.device == device and
                    np.allclose(curr_poses, self._prev_frame_poses, atol=1e-5)):
                motion_mask2 = changed_pixels(images2, [*self._prev_frame_images, *curr_images])
            self._prev_frame_poses = curr_poses.copy()
            self._prev_frame_images = curr_images.detach()

        if masks:
            for ci, (view_idx, _) in enumerate(group_views):
                m = masks.get(view_idx)
                if m is not None:
                    m_grid = cv2.resize(m.astype(np.uint8), (maps.shape[3], maps.shape[2]), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                    m_t = torch.from_numpy(m_grid).to(device=device)
                    maps[ci, ..., 2].masked_fill_(~m_t, 0.0)

        tracked = self.solver.solve(
            maps, images2, poses2, intrinsics2, offsets2,
            confidence=self.confidence, max_velocity=350.0, fit_motion=True,
            max_static_span=self.max_exposure_gap, raw_intrinsics=raw_intrinsics2,
            distortion=distortion2, motion_mask=motion_mask2,
        )
        if events:
            events[2].record()

        velocity = tracked.velocity * self.clip_seconds
        keep = torch.isfinite(tracked.xyz).all(dim=1) & (velocity.abs() <= 65504.0).all(dim=1)
        ids = torch.nonzero(keep).flatten()
        if ids.numel():
            extent = np.linalg.norm(curr_centers[:, None] - curr_centers[None, :], axis=-1)
            voxel = max(float(np.median(extent)), 1e-3) * 0.0001
            cells = torch.floor(tracked.xyz[ids] / voxel).to(torch.int64)
            ids = ids[voxel_winners(cells, tracked.observations[ids], tracked.error[ids])]

        started = perf_counter()
        points, motion = tracked.xyz[ids], velocity[ids]
        # Reference observations belong to the first nc views (frame t).
        observations = tracked.uv[ids, :nc, :]
        cv_images = [curr_shared[idx][0] for idx, _ in frame]
        valid_masks = [masks.get(idx) for idx, _ in frame]
        gpu_masks = [torch.as_tensor(m, device=device) if m is not None else None for m in valid_masks]
        intrinsics_ref = intrinsics2[:nc]
        phase = curr_timestamps - stamp
        reproject = self.owner_projection == "projected"
        gpu_owners = reproject and not self.depth_edge_relative and (depth_output is None or depth_output.internal)

        rectified = curr_images
        if self.camera_colors is not None:
            cv_images = self.camera_colors.corrected(frame, cv_images)
        if (gpu_owners or self.verify_depth_color or self.capture_timed_frames) and (
                self.source_lenses is not None or self.camera_colors is not None):
            rectified = torch.from_numpy(np.stack(cv_images)).to(device=device)

        if self.capture_timed_frames and keep.any():
            raw_keep_ids = torch.nonzero(keep).flatten()
            t_xyz = tracked.xyz.index_select(0, raw_keep_ids)
            t_vel = velocity.index_select(0, raw_keep_ids)
            t_uv = tracked.uv.index_select(0, raw_keep_ids)[:, :nc, :]
            t_rgb_grid, t_mask_grid = self._prepare_timed_grids(rectified, gpu_masks, gw, gh)
            extracted = self._extract_batch_timed(
                t_xyz, t_vel, t_uv, curr_poses, phase, gw, gh, width, height, t_rgb_grid, t_mask_grid, list(range(nc))
            )
            if extracted is not None:
                xyz_w, _, deg_w, _, cam_s, gx_s, gy_s, _, rgb_s = extracted
                self.last_timed_frame = (
                    stamp, int(gw), int(gh), [int(idx) for idx, _ in frame],
                    xyz_w.cpu().numpy(), deg_w.cpu().numpy(), cam_s.cpu().numpy(),
                    gx_s.cpu().numpy(), gy_s.cpu().numpy(), rgb_s.cpu().numpy(),
                )

        verified_rgb = None
        if self.verify_depth_color and len(ids):
            evidence, rgb = self.solver.verify_track_views(
                points, motion, observations, curr_poses, intrinsics_ref, phase, gpu_masks, rectified, (gw, gh),
                recover_gaps=self.verify_depth_color == 2,
            )
            supported = evidence & 255
            accepted = torch.nonzero(supported).flatten()
            depth_matches = int(torch.count_nonzero(evidence & 256))
            self.rejected_depth += len(ids) - depth_matches
            self.rejected_color += depth_matches - len(accepted)
            if self.verify_depth_color == 2:
                self.ray_fallback_recovered += int(torch.count_nonzero(evidence & 512))
            ids, points, motion = ids[accepted], points[accepted], motion[accepted]
            confirmed = supported[accepted, None] & (1 << torch.arange(nc, device=device))
            observations = observations[accepted].masked_fill_(~confirmed.bool().unsqueeze(-1), float("nan"))
            verified_rgb = rgb[accepted]

        cross_view_mask = None
        if self.cross_view_filter and nc >= 3:
            rect_h, rect_w = cv_images[0].shape[:2]
            cross_view_mask = self.solver.cross_view_mask(
                points, motion, observations, curr_poses, intrinsics_ref, phase, gpu_masks,
                rect_w, rect_h, (gw, gh), on_device=gpu_owners,
            )

        rgb_fallback = verified_rgb if verified_rgb is not None else (tracked.rgb[ids] if reproject else None)
        if depth_output is not None and gpu_owners:
            for camera, depth in enumerate(self.solver.raster_depth(
                    points, motion, curr_poses, intrinsics_ref, phase, gpu_masks, width, height,
                    max_dimension=self.depth_resolution)):
                depth_output.owners_dense(frame[camera][0], depth)

        if gpu_owners:
            keep_vis, total_t, color_t, color_count_t, exposure_t, dropped = self.solver.projected_owners(
                points, motion, observations, curr_poses, intrinsics_ref, phase, gpu_masks, rectified,
                cross_view_mask, self.track_exposure, filter_visible=True, on_device=True,
            )
            xyz_vis = points[keep_vis].cpu().numpy()
            vel_vis = motion[keep_vis].cpu().numpy()
            rgb_vis = color_t / color_count_t.clamp_min(1).unsqueeze(-1)
            if rgb_fallback is not None:
                fb_mask = color_count_t == 0
                if fb_mask.any():
                    rgb_vis = torch.where(fb_mask.unsqueeze(-1), rgb_fallback[keep_vis].float() / 255.0, rgb_vis)
            rgb_vis = rgb_vis.cpu().numpy()
            exposure_vis = exposure_t.cpu().numpy() if exposure_t is not None else None
            self.cross_view_observations_rejected += int(dropped)
            self.visible_before_budget += len(xyz_vis)
            self.owner_seconds += perf_counter() - started
            if events:
                events[2].synchronize()
                self.mapping_seconds += events[0].elapsed_time(events[1]) / 1000.0
                self.solver_seconds += events[1].elapsed_time(events[2]) / 1000.0
            return OwnerFrame(stamp, xyz_vis, rgb_vis, vel_vis, exposure_vis)

        self.owner_seconds += perf_counter() - started
        if events:
            events[2].synchronize()
            self.mapping_seconds += events[0].elapsed_time(events[1]) / 1000.0
            self.solver_seconds += events[1].elapsed_time(events[2]) / 1000.0
        return OwnerFrame(stamp, points.cpu().numpy(),
                          (verified_rgb.float() / 255.0).cpu().numpy() if verified_rgb is not None else (tracked.rgb[ids].float() / 255.0).cpu().numpy(),
                          motion.cpu().numpy(), None)

    def solve_batch(self, frame, calibrations, times, load_rgb, model, budget, masks, *,
                    pairs=None, prepare_view=None, pair_uses=None, pair_cache=None, depth_output=None,
                    preloaded=None, all_pairs_cached=False, raw_gpu=None, rect_gpu=None, mask_gpu=None,
                    frame_depths_gpu=None, return_gpu=False, timed_ctx=None):
        nc = len(frame)
        if not 2 <= nc <= 8:
            raise ValueError("The subframe solver currently supports 2 to 8 training cameras per frame")
        timestamps = np.asarray([times[index] for index,_ in frame])
        stamp = float(np.median(timestamps))
        if pairs is None:
            poses = np.asarray([calibrations[index][4:] for index,_ in frame]).reshape(nc,3,4)
            centers_world = -np.einsum("nji,nj->ni",poses[:,:,:3],poses[:,:,3])
            pairs = self.pairs(centers_world,timestamps)
        if not pairs:
            if return_gpu:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                e3 = torch.empty((0, 3), device=dev, dtype=torch.float32)
                e1 = torch.empty(0, device=dev, dtype=torch.float32)
                ei = torch.empty(0, device=dev, dtype=torch.int32)
                ee = torch.empty(0, device=dev, dtype=torch.float64) if self.track_exposure else None
                return (stamp, e3, e3, e3, ee, ei, e1)
            empty = np.empty((0,3),dtype=np.float32)
            exposure = np.empty(0,dtype=np.float64) if self.track_exposure else None
            return OwnerFrame(stamp,empty,empty,empty,exposure)
        batch_prepare = getattr(model, "prepare_batch_device", None) if (prepare_view is None and raw_gpu is None and not self.saved_tracks) else None
        if batch_prepare is not None and torch.cuda.is_available():
            gpu_dev = torch.device("cuda")
            cv_list, raw_list, raw_t_list = [], [], []
            for index, path in frame:
                rectified = preloaded[index] if preloaded is not None and index in preloaded else load_rgb(path)
                raw = load_rgb(self.source_lenses[index][0]) if self.source_lenses is not None else rectified
                cv_list.append(rectified)
                raw_list.append(raw)
                raw_t_list.append(torch.from_numpy(raw).to(device=gpu_dev, non_blocking=True))
            prepared = tuple(batch_prepare(raw_t_list))
            cv_images, raw_images = tuple(cv_list), tuple(raw_list)
            raw_gpu = {index: t for (index, _), t in zip(frame, raw_t_list)}
        else:
            view_data = (prepare_view(index,path) if prepare_view is not None else
                         self.prepare_view(index,path,load_rgb,model,preloaded=preloaded) for index,path in frame)
            cv_images,raw_images,prepared = zip(*view_data)
        for data in (cv_images,raw_images):
            if any(rgb.shape != data[0].shape for rgb in data):
                raise ValueError("Subframe initialization needs common raw and rectified grids within each rig")
        height, width = raw_images[0].shape[:2]
        cameras = np.asarray([calibrations[index] for index,_ in frame], dtype=np.float64)
        intrinsics = np.repeat(np.eye(3)[None],nc,axis=0)
        intrinsics[:,0,0],intrinsics[:,1,1],intrinsics[:,0,2],intrinsics[:,1,2] = cameras[:,:4].T
        poses = cameras[:,4:].reshape(nc,3,4)
        offsets = (timestamps-stamp)*self.clip_seconds
        raw_intrinsics = distortion = None
        if self.source_lenses is not None:
            raw_intrinsics,distortion = (np.stack(rows) for rows in zip(
                *(self.source_lenses[index][1:] for index,_ in frame)))
        if raw_gpu:
            images = torch.stack([raw_gpu[index] for index, _ in frame])
        else:
            dev = "cuda" if self.saved_tracks else (prepared[0].pixels.device if prepared[0] is not None else "cpu")
            images = torch.from_numpy(np.stack(raw_images)).to(device=dev)
        model_width, model_height = model.size
        device = images.device
        gh, gw = max(1,model_height//self.stride), max(1,model_width//self.stride)
        centers_world = -np.einsum("nji,nj->ni",poses[:,:,:3],poses[:,:,3])
        if self.saved_tracks:
            events = None
            tracked = self.saved_tracks.read(frame, device)
        else:
            centers = torch.as_tensor(model.centers,device=device,dtype=torch.float32)
            scale = torch.tensor([width/model_width,height/model_height],device=device)
            maps = torch.full((nc,nc,gh,gw,3),-999.,device=device,dtype=torch.float32)
            events = None
            if device.type == "cuda":
                events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
                events[0].record()
            work = []
            for first,second in pairs:
                direction = frame[first][0],frame[second][0]
                shared = all_pairs_cached or (pair_uses is not None and pair_uses[tuple(sorted(direction))] > 1)
                reused = pair_cache is not None and direction in pair_cache
                work.append((first,second,shared,reused))
            infer_pairs = getattr(model,"iter_pairs_device",None)
            unreused = [(first,second) for first,second,_,reused in work if not reused]
            inferred_pairs = None if (infer_pairs is None or not unreused) else infer_pairs(prepared,unreused)
            for first,second,shared,reused in work:
                if not all_pairs_cached:
                    self.reused_pairs += int(reused)
                    self.matched_pairs += int(not reused)
                inferred = None if reused or inferred_pairs is None else next(inferred_pairs)
                for side,(a,b) in enumerate(((first,second),(second,first))):
                    direction = frame[a][0],frame[b][0]
                    if reused:
                        packed = pair_cache[direction]
                    else:
                        flow, confidence = inferred[side] if inferred is not None else model.directed_device(prepared[a],prepared[b])
                        field = torch.cat(((centers+flow)*scale,confidence[...,None]),dim=-1)
                        packed = field
                        if self.stride != 1:
                            sampled = torch.nn.functional.interpolate(
                                field.permute(2,0,1)[None],size=(gh,gw),mode="bilinear",align_corners=False)
                            packed = sampled[0].permute(1,2,0)
                        if shared and pair_cache is not None:
                            pair_cache[direction] = packed
                    maps[a,b].copy_(packed)
            if events:
                events[1].record()
            rig_span = float(np.max(np.linalg.norm(centers_world[:,None]-centers_world[None,:],axis=-1))) if nc >= 2 else 1.
            # The solver uses world units per second, not clip displacement.
            # Match the reference reconstruction solver's velocity bound; 2*rig_span
            # incorrectly substituted a displacement bound and rejected fast limbs.
            scene_max_vel = 350.0
            motion_mask = None
            if self.fit_motion and not self.collect_colors and device.type == "cuda":
                if (self._prev_frame_poses is not None and self._prev_frame_images is not None and
                        self._prev_frame_poses.shape == poses.shape and
                        self._prev_frame_images.shape == images.shape and
                        self._prev_frame_images.device == device and
                        np.allclose(poses, self._prev_frame_poses, atol=1e-5)):
                    motion_mask = changed_pixels(images, self._prev_frame_images)
                self._prev_frame_poses = poses.copy()
                self._prev_frame_images = images.detach()
            if masks:
                for ci, (view_idx, _) in enumerate(frame):
                    m = masks.get(view_idx)
                    if m is not None:
                        ckey = (id(m), maps.shape[2], maps.shape[3])
                        m_t = self._mask_grid_cache.get(ckey)
                        if m_t is None:
                            m_grid = cv2.resize(m.astype(np.uint8), (maps.shape[3], maps.shape[2]), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                            m_t = torch.from_numpy(~m_grid).to(device=device)
                            self._mask_grid_cache[ckey] = m_t
                        maps[ci, ..., 2].masked_fill_(m_t, 0.0)
            tracked = self.solver.solve(maps,images,poses,intrinsics,offsets,confidence=self.confidence,
                                        max_velocity=scene_max_vel,fit_motion=self.fit_motion,
                                        max_static_span=self.max_exposure_gap,raw_intrinsics=raw_intrinsics,
                                        distortion=distortion,motion_mask=motion_mask)
            if events:
                events[2].record()
            if self.cache_tracks is not None:
                self.cache_tracks(frame, tracked)
        velocity = tracked.velocity*self.clip_seconds
        keep = torch.isfinite(tracked.xyz).all(dim=1) & (velocity.abs() <= 65504.).all(dim=1)
        ids = torch.nonzero(keep).flatten()
        if ids.numel():
            extent = np.linalg.norm(centers_world[:,None]-centers_world[None,:],axis=-1)
            voxel = max(float(np.median(extent)),1e-3)*.0001
            cells = torch.floor(tracked.xyz[ids]/voxel).to(torch.int64)
            ids = ids[voxel_winners(cells,tracked.observations[ids],tracked.error[ids])]
        reproject = self.owner_projection == "projected"
        started = perf_counter()
        def save_depth(camera, width, height, x, y, z):
            depth_output.owners(frame[camera][0],width,height,x,y,z)

        points, motion, observations = tracked.xyz[ids],velocity[ids],tracked.uv[ids]
        valid_masks = [masks.get(index) for index,_ in frame]
        gpu_masks = [mask_gpu.get(index) if mask_gpu else masks.get(index) for index, _ in frame]
        phase = timestamps-stamp
        gpu_owners = reproject and not self.depth_edge_relative and (depth_output is None or depth_output.internal)
        cross_view_mask = None
        verified_rgb = None
        if rect_gpu:
            rectified = torch.stack([rect_gpu[index] for index, _ in frame])
        else:
            rectified = images
            if self.camera_colors is not None and not self.collect_colors:
                cv_images = self.camera_colors.corrected(frame,cv_images)
            if ((gpu_owners or self.verify_depth_color or self.collect_colors or self.capture_timed_frames) and
                    (self.source_lenses is not None or self.camera_colors is not None)):
                rectified = torch.from_numpy(np.stack(cv_images)).to(device=device)
        if not self.collect_colors and self.capture_timed_frames and keep.any():
            raw_keep_ids = torch.nonzero(keep).flatten()
            t_xyz = tracked.xyz.index_select(0, raw_keep_ids)
            t_vel = velocity.index_select(0, raw_keep_ids)
            t_uv = tracked.uv.index_select(0, raw_keep_ids)
            if timed_ctx is not None:
                batch_slots, t_rgb_grid, t_mask_grid, timed_out = timed_ctx
                tg_h, tg_w = int(t_rgb_grid.shape[1]), int(t_rgb_grid.shape[2])
                extracted = self._extract_batch_timed(
                    t_xyz, t_vel, t_uv, poses, phase, tg_w, tg_h, width, height, t_rgb_grid, t_mask_grid, batch_slots
                )
                if extracted is not None:
                    timed_out.append((stamp, *extracted))
            else:
                t_rgb_grid, t_mask_grid = self._prepare_timed_grids(rectified, gpu_masks, gw, gh)
                extracted = self._extract_batch_timed(
                    t_xyz, t_vel, t_uv, poses, phase, gw, gh, width, height, t_rgb_grid, t_mask_grid, list(range(nc))
                )
                if extracted is not None:
                    xyz_w, _, deg_w, _, cam_s, gx_s, gy_s, _, rgb_s = extracted
                    self.last_timed_frame = (
                        stamp,
                        int(gw),
                        int(gh),
                        [int(idx) for idx, _ in frame],
                        xyz_w.cpu().numpy(),
                        deg_w.cpu().numpy(),
                        cam_s.cpu().numpy(),
                        gx_s.cpu().numpy(),
                        gy_s.cpu().numpy(),
                        rgb_s.cpu().numpy(),
                    )
        if self.collect_colors:
            evidence,_ = self.solver.verify_track_views(
                points,motion,observations,poses,intrinsics,phase,gpu_masks,rectified,(gw,gh),compare_color=False)
            self.camera_colors.observe(frame,cv_images,observations,evidence,
                                       validation=self.camera_colors.validation)
            empty = np.empty((0,3),np.float32)
            clocks = np.empty(0,np.float64) if self.track_exposure else None
            return OwnerFrame(stamp,empty,empty,empty,clocks)
        if self.verify_depth_color and len(ids):
            evidence,rgb = self.solver.verify_track_views(
                points,motion,observations,poses,intrinsics,phase,gpu_masks,rectified,(gw,gh),
                recover_gaps=self.verify_depth_color == 2)
            supported = evidence & 255
            accepted = torch.nonzero(supported).flatten()
            depth_matches = int(torch.count_nonzero(evidence & 256))
            self.rejected_depth += len(ids)-depth_matches
            self.rejected_color += depth_matches-len(accepted)
            if self.verify_depth_color == 2:
                self.ray_fallback_recovered += int(torch.count_nonzero(evidence & 512))
            ids,points,motion = ids[accepted],points[accepted],motion[accepted]
            confirmed = supported[accepted,None] & (1 << torch.arange(nc,device=device))
            observations = observations[accepted].masked_fill_(~confirmed.bool().unsqueeze(-1),float("nan"))
            verified_rgb = rgb[accepted]
        if self.cross_view_filter and nc >= 3:
            rectified_height,rectified_width = cv_images[0].shape[:2]
            cross_view_mask = self.solver.cross_view_mask(points,motion,observations,poses,intrinsics,
                                                        phase,gpu_masks,rectified_width,rectified_height,(gw,gh),
                                                        on_device=gpu_owners)
        error_t = (tracked.error[ids]
                   if all_pairs_cached or (budget is not None and self.seed_selection == "support") else None)
        rgb_fallback = verified_rgb if verified_rgb is not None else (tracked.rgb[ids] if reproject else None)
        if reproject and verified_rgb is None and self.camera_colors is not None:
            # Sample fallback color from a real measured camera after calibration.
            measured = torch.isfinite(observations).all(dim=2)
            camera = measured.to(torch.int32).argmax(dim=1)
            pixels = observations[torch.arange(len(camera),device=device),camera].nan_to_num().long()
            x = pixels[:,0].clamp(0,rectified.shape[2]-1)
            y = pixels[:,1].clamp(0,rectified.shape[1]-1)
            rgb_fallback = rectified[camera,y,x]
        if gpu_owners:
            if depth_output is not None:
                if frame_depths_gpu is not None:
                    self.solver.raster_depth_into(
                        frame_depths_gpu, [index for index, _ in frame],
                        points, motion, poses, intrinsics, phase, gpu_masks, width, height,
                        max_dimension=self.depth_resolution)
                else:
                    for camera,depth in enumerate(self.solver.raster_depth(
                            points,motion,poses,intrinsics,phase,gpu_masks,width,height,
                            max_dimension=self.depth_resolution)):
                        depth_output.owners_dense(frame[camera][0],depth)
            if return_gpu:
                keep_vis,total_t,color_t,color_count_t,exposure_t,dropped = self.solver.projected_owners(
                    points,motion,observations,poses,intrinsics,phase,gpu_masks,rectified,cross_view_mask,
                    self.track_exposure,filter_visible=True,on_device=True)
                raster_size = sum(image.shape[0]*image.shape[1] if mask is None else np.count_nonzero(mask)
                                  for image,mask in zip(cv_images,valid_masks))
                xyz_vis = points[keep_vis]
                vel_vis = motion[keep_vis]
                rgb_vis = color_t / color_count_t.clamp_min(1).unsqueeze(-1)
                if rgb_fallback is not None:
                    fb_mask = color_count_t == 0
                    if fb_mask.any():
                        rgb_vis = torch.where(fb_mask.unsqueeze(-1), rgb_fallback[keep_vis].float() / 255.0, rgb_vis)
                exp_vis = (stamp + exposure_t / total_t.to(torch.float64)) if exposure_t is not None else None
                err_vis = error_t[keep_vis] if error_t is not None else torch.zeros(len(keep_vis), device=device, dtype=torch.float32)
                self.owner_seconds += perf_counter() - started
                self.raster_pixels += raster_size
                self.cross_view_observations_rejected += dropped
                if events:
                    self.mapping_seconds += events[0].elapsed_time(events[1]) / 1000
                    self.solver_seconds += events[1].elapsed_time(events[2]) / 1000
                n_vis = int(keep_vis.numel())
                if n_vis:
                    stats = torch.stack((total_t.sum(), (total_t == 1).sum())).tolist()
                    self.owned_pixels += int(stats[0])
                    n_single_before = int(stats[1])
                else:
                    n_single_before = 0
                if budget is not None and n_vis > budget:
                    if self.seed_selection != "support" or error_t is None:
                        sel = torch.linspace(0, n_vis - 1, budget, device=device, dtype=torch.float64).to(torch.int64)
                    else:
                        interval = (torch.arange(n_vis, device=device, dtype=torch.int64) * budget) // n_vis
                        residual = torch.where(torch.isfinite(err_vis), err_vis, float("inf"))
                        by_err = torch.argsort(residual, stable=True)
                        by_sup = by_err[torch.argsort(-total_t[by_err], stable=True)]
                        rank = torch.empty_like(by_sup)
                        rank[by_sup] = torch.arange(n_vis, device=device, dtype=torch.int64)
                        winners = torch.full((budget,), n_vis, device=device, dtype=torch.int64)
                        winners.scatter_reduce_(0, interval, rank, reduce="amin")
                        sel = by_sup[winners]
                    xyz_vis = xyz_vis[sel]
                    rgb_vis = rgb_vis[sel]
                    vel_vis = vel_vis[sel]
                    if exp_vis is not None:
                        exp_vis = exp_vis[sel]
                    total_t = total_t[sel]
                    err_vis = err_vis[sel]
                    n_single_after = int((total_t == 1).sum().item()) if total_t.numel() else 0
                else:
                    n_single_after = n_single_before
                self.visible_before_budget += n_vis
                self.single_view_before_budget += n_single_before
                self.single_view_retained += n_single_after
                return (stamp, xyz_vis, rgb_vis, vel_vis, exp_vis, total_t, err_vis)
            keep_vis,total,color,color_count,exposure,dropped = self.solver.projected_owners(
                points,motion,observations,poses,intrinsics,phase,gpu_masks,rectified,cross_view_mask,
                self.track_exposure,filter_visible=True)
            raster_size = sum(image.shape[0]*image.shape[1] if mask is None else np.count_nonzero(mask)
                              for image,mask in zip(cv_images,valid_masks))
            vis_fallback = rgb_fallback[keep_vis].cpu().numpy() if rgb_fallback is not None else None
            vis_error = error_t[keep_vis].cpu().numpy() if error_t is not None else None
            visible = OwnerFrame.from_counts(
                stamp,points[keep_vis].cpu().numpy(),motion[keep_vis].cpu().numpy(),total,color,color_count,
                exposure,raster_size,vis_fallback,budget,vis_error,cross_rejected=dropped)
        else:
            fallback = rgb_fallback.cpu().numpy() if rgb_fallback is not None else None
            error = error_t.cpu().numpy() if error_t is not None else None
            visible = OwnerFrame.from_tracks(
                stamp,points.cpu().numpy(),observations.cpu().numpy(),
                motion.cpu().numpy(),cv_images,poses,phase,valid_masks,track_exposure=self.track_exposure,
                budget=budget,error=error,depth_edge_relative=self.depth_edge_relative,
                intrinsics=intrinsics if reproject else None,
                track_rgb=fallback,
                on_depth=save_depth if depth_output is not None else None,cross_view_mask=cross_view_mask)
        self.owner_seconds += perf_counter()-started
        self.owned_pixels += visible.owned_pixels
        self.raster_pixels += visible.raster_pixels
        self.depth_edge_observations_rejected += visible.depth_edge_observations_rejected
        self.cross_view_observations_rejected += visible.cross_view_observations_rejected
        if events:
            self.mapping_seconds += events[0].elapsed_time(events[1])/1000
            self.solver_seconds += events[1].elapsed_time(events[2])/1000
        self.visible_before_budget += visible.visible_candidates
        self.single_view_before_budget += visible.single_view_candidates
        self.single_view_retained += visible.single_view_retained
        return visible
