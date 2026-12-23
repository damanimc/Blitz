"""Collect geometry-confirmed camera colors for the shared native fitter."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from pair_graph import camera_pairs


def _pair_geometry(cal_a, cal_b):
    """Build normalized fundamental matrix and relative pose from two camera tuples."""
    ka = np.array([[cal_a[0], 0.0, cal_a[2]], [0.0, cal_a[1], cal_a[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
    kb = np.array([[cal_b[0], 0.0, cal_b[2]], [0.0, cal_b[1], cal_b[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
    pa = np.asarray(cal_a[4:], dtype=np.float64).reshape(3, 4)
    pb = np.asarray(cal_b[4:], dtype=np.float64).reshape(3, 4)
    ra, ta = pa[:, :3], pa[:, 3]
    rb, tb = pb[:, :3], pb[:, 3]
    r_ba = rb @ ra.T
    t_ba = tb - r_ba @ ta
    tx = np.array([
        [0.0, -t_ba[2], t_ba[1]],
        [t_ba[2], 0.0, -t_ba[0]],
        [-t_ba[1], t_ba[0], 0.0],
    ], dtype=np.float64)
    ka_inv = np.linalg.inv(ka)
    kb_inv = np.linalg.inv(kb)
    f_mat = kb_inv.T @ (tx @ r_ba) @ ka_inv
    norm = np.linalg.norm(f_mat)
    if norm > 1e-12:
        f_mat = f_mat / norm
    return f_mat.astype(np.float32), ka_inv.astype(np.float32), kb_inv.astype(np.float32), r_ba.astype(np.float32), t_ba.astype(np.float32), ka, kb


def _undistort_uv(uv, raw_k, distortion, rect_k):
    pts = np.ascontiguousarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.undistortPoints(pts, np.asarray(raw_k, dtype=np.float64),
                              np.asarray(distortion, dtype=np.float64), P=rect_k)
    return out.reshape(-1, 2).astype(np.float32)


def _component_zero_pairs(pairs, frame, camera_ids):
    """Keep only pairs in camera 0's connected component (matching color.cpp)."""
    root = next((i for i, (view_idx, _) in enumerate(frame) if camera_ids[view_idx] == 0), None)
    if root is None:
        return pairs
    adj = {}
    for a, b in pairs:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if root not in adj:
        return pairs
    visited = {root}
    queue = [root]
    for node in queue:
        for nb in adj[node]:
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
    return [(a, b) for a, b in pairs if a in visited and b in visited]


def _spanning_tree_pairs(pairs, cam_centers):
    """Select a minimum-distance spanning forest covering every camera in pairs."""
    if len(pairs) <= 1:
        return pairs
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    ordered = sorted(pairs, key=lambda p: (float(np.linalg.norm(cam_centers[p[0]] - cam_centers[p[1]])), p[0], p[1]))
    tree = []
    for a, b in ordered:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            tree.append((a, b))
    return sorted(tree)


class CameraColors:
    def __init__(self, calibrations):
        cameras = {}
        self.camera_ids = {}
        self.references = []
        for index, calibration in sorted(calibrations.items()):
            pose = tuple(calibration[4:])
            if pose not in cameras:
                cameras[pose] = len(cameras)
                self.references.append(index)
            self.camera_ids[index] = cameras[pose]
        self.pairs = []
        self.samples = []
        self.held_out = []
        self.validation = False
        self.sampled_groups = []
        self.validation_groups = []
        self.gains = self.tables = self.metrics = None

    def observe(self, frame, images, uv, verified, validation=False):
        for a,b in combinations(range(len(frame)),2):
            first,second = (self.camera_ids[frame[i][0]] for i in (a,b))
            if first == second:
                continue
            pair = (1 << a) | (1 << b)
            rows = torch.nonzero((verified & pair) == pair).flatten()
            count = min(len(rows),256)
            if not count:
                continue
            chosen = rows[torch.arange(count,device=rows.device)*len(rows)//count]
            x1,y1 = uv[chosen,a].cpu().numpy().astype(np.intp).T
            x2,y2 = uv[chosen,b].cpu().numpy().astype(np.intp).T
            self.pairs.append(np.repeat([[first,second]],count,axis=0))
            self.samples.append(np.column_stack((images[a][y1,x1],images[b][y2,x2])))
            self.held_out.append(np.full(count,validation,dtype=np.uint8))

    def fit(self, solver):
        pairs = np.concatenate(self.pairs) if self.pairs else np.empty((0,2),dtype=np.uint32)
        samples = np.concatenate(self.samples) if self.samples else np.empty((0,6),dtype=np.uint8)
        held_out = np.concatenate(self.held_out) if self.held_out else np.empty(0,dtype=np.uint8)
        self.gains,self.tables,self.metrics = solver.fit_camera_colors(len(self.references),pairs,samples,held_out)
        self.pairs.clear()
        self.samples.clear()
        self.held_out.clear()

    @classmethod
    @torch.inference_mode()
    def fit_fast(cls, frames, calibrations, times, load_rgb, model, solver, masks=None,
                 neighbors=0, max_exposure_gap=0.0, clip_seconds=1.0, *,
                 confidence=0.05, source_lenses=None, max_workers=8,
                 cycle_tolerance=2.0, sampson_tolerance=2.0, max_samples_per_pair=256):
        """Fast GPU color calibration via bidirectional flow cycle-consistency and epipolar verification.

        Skips the 6DoF solver, voxel dedup, and track-view verification while collecting
        geometry-confirmed RGB correspondences across a compact set of frames.
        """
        colors = cls(calibrations)
        if not frames or len(colors.references) < 2:
            colors.fit(solver)
            return colors

        masks = masks or {}
        max_cams = max((len(f) for f in frames), default=0)
        target_frames = min(len(frames), 2 if max_cams >= 8 else 3)
        full_frames = [i for i, f in enumerate(frames) if len(f) == max_cams]
        pool_indices = full_frames if len(full_frames) >= target_frames else list(range(len(frames)))
        # Sample interior timestamps (e.g. 1/4 and 3/4 for 2 frames) to avoid
        # clip-boundary camera drops or auto-exposure transients.
        n_pool = len(pool_indices)
        sampled = sorted({
            pool_indices[((2 * i + 1) * n_pool) // (2 * target_frames)]
            for i in range(target_frames)
        })
        colors.sampled_groups = sampled
        split_within_frame = len(sampled) < 2
        colors.validation_groups = [] if split_within_frame else [sampled[0]]

        model_width, model_height = model.size
        cycle_tol2 = float(cycle_tolerance) ** 2
        sampson_tol2 = float(sampson_tolerance) ** 2
        async_sampson_tol2 = max(sampson_tol2 * 4.0, 16.0)
        infer_pairs = getattr(model, "iter_pairs_device", None)
        batch_prepare = getattr(model, "prepare_batch_device", None)
        use_cuda = torch.cuda.is_available()
        centers_cache = {}
        geom_cache = {}

        def _get_geom(va, vb, cid_a, cid_b, device):
            gkey = (cid_a, cid_b, device)
            geom = geom_cache.get(gkey)
            if geom is None:
                f_np, kai_np, kbi_np, rba_np, tba_np, ka_np, kb_np = _pair_geometry(
                    calibrations[va], calibrations[vb]
                )
                geom = (
                    torch.as_tensor(f_np, device=device),
                    torch.as_tensor(kai_np, device=device),
                    torch.as_tensor(kbi_np, device=device),
                    torch.as_tensor(rba_np, device=device),
                    torch.as_tensor(tba_np, device=device),
                    ka_np,
                    kb_np,
                )
                geom_cache[gkey] = geom
            return geom

        try:
            with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), max_cams or 1))) as pool:
                for ordinal, frame_index in enumerate(sampled):
                    frame = frames[frame_index]
                    nc = len(frame)
                    if nc < 2:
                        continue
                    is_validation = (ordinal == 0) and not split_within_frame

                    poses = np.asarray([calibrations[idx][4:] for idx, _ in frame], dtype=np.float64).reshape(nc, 3, 4)
                    cam_centers = -np.einsum("nji,nj->ni", poses[:, :, :3], poses[:, :, 3])
                    timestamps = np.asarray([times[idx] for idx, _ in frame], dtype=np.float64)
                    eligible = None
                    if max_exposure_gap:
                        delta = np.abs(timestamps[:, None] - timestamps[None, :]) * clip_seconds
                        eligible = delta <= max_exposure_gap
                    raw_pairs = camera_pairs(cam_centers, neighbors, eligible)
                    pairs = [
                        (a, b) for a, b in raw_pairs
                        if colors.camera_ids[frame[a][0]] != colors.camera_ids[frame[b][0]]
                    ]
                    if not pairs:
                        continue
                    pairs = _component_zero_pairs(pairs, frame, colors.camera_ids)
                    if is_validation:
                        pairs = _spanning_tree_pairs(pairs, cam_centers)
                    if not pairs:
                        continue

                    active = sorted({i for p in pairs for i in p})
                    local_of = {orig: loc for loc, orig in enumerate(active)}
                    local_pairs = [(local_of[a], local_of[b]) for a, b in pairs]
                    active_views = [frame[i] for i in active]

                    # Parallel image decode on CPU (cv2.imdecode releases the GIL).
                    if source_lenses is not None:
                        raw_paths = [source_lenses[idx][0] for idx, _ in active_views]
                        rect_paths = [path for _, path in active_views]
                        raw_futs = [pool.submit(load_rgb, p) for p in raw_paths]
                        rect_futs = [pool.submit(load_rgb, p) for p in rect_paths]
                        raw_images = [f.result() for f in raw_futs]
                        rect_images = [f.result() for f in rect_futs]
                    else:
                        rect_images = list(pool.map(load_rgb, (path for _, path in active_views)))
                        raw_images = rect_images

                    height, width = raw_images[0].shape[:2]
                    rect_h, rect_w = rect_images[0].shape[:2]

                    # Prepare matcher inputs, deduplicating GPU uploads when supported.
                    raw_gpu = None
                    if batch_prepare is not None and use_cuda:
                        gpu_dev = torch.device("cuda")
                        raw_gpu = [torch.from_numpy(img).to(device=gpu_dev, non_blocking=True) for img in raw_images]
                        prepared = batch_prepare(raw_gpu)
                        device = gpu_dev
                    else:
                        prepared = [model.prepare(img) for img in raw_images]
                        pix0 = prepared[0].pixels
                        device = pix0.device if isinstance(pix0, torch.Tensor) else torch.device("cpu")
                        if source_lenses is None and device.type == "cuda":
                            raw_gpu = [torch.from_numpy(img).to(device=device, non_blocking=True) for img in rect_images]

                    centers_grid = centers_cache.get(device)
                    if centers_grid is None:
                        centers_grid = torch.as_tensor(model.centers, device=device, dtype=torch.float32)
                        centers_cache[device] = centers_grid
                    scale = torch.tensor([width / float(model_width), height / float(model_height)],
                                         device=device, dtype=torch.float32)

                    mask_gpu = {}
                    if source_lenses is None:
                        for loc, (view_idx, _) in enumerate(active_views):
                            m = masks.get(view_idx)
                            if m is not None:
                                mask_gpu[loc] = torch.as_tensor(m, device=device, dtype=torch.bool)

                    inferred_pairs = None if infer_pairs is None else infer_pairs(prepared, local_pairs)
                    inv_w = 2.0 / float(model_width)
                    inv_h = 2.0 / float(model_height)

                    for la, lb in local_pairs:
                        va, _ = active_views[la]
                        vb, _ = active_views[lb]
                        cid_a = colors.camera_ids[va]
                        cid_b = colors.camera_ids[vb]
                        inferred = None if inferred_pairs is None else next(inferred_pairs)
                        if inferred is not None:
                            (flow_ab, conf_ab), (flow_ba, conf_ba) = inferred
                        else:
                            flow_ab, conf_ab = model.directed_device(prepared[la], prepared[lb])
                            flow_ba, conf_ba = model.directed_device(prepared[lb], prepared[la])

                        p_ab = centers_grid + flow_ab
                        p_ba = centers_grid + flow_ba
                        valid = (
                            (conf_ab >= confidence)
                            & torch.isfinite(p_ab).all(dim=-1)
                            & (p_ab[..., 0] >= 0.0) & (p_ab[..., 0] < model_width)
                            & (p_ab[..., 1] >= 0.0) & (p_ab[..., 1] < model_height)
                        )
                        # Bidirectional cycle-consistency via single bilinear grid_sample.
                        ba_packed = torch.cat((p_ba, conf_ba.unsqueeze(-1)), dim=-1).permute(2, 0, 1).unsqueeze(0)
                        norm_grid = torch.stack((p_ab[..., 0] * inv_w - 1.0, p_ab[..., 1] * inv_h - 1.0), dim=-1).unsqueeze(0)
                        sampled_ba = F.grid_sample(ba_packed, norm_grid, mode="bilinear",
                                                   padding_mode="zeros", align_corners=False)[0]
                        back_xy = sampled_ba[:2].permute(1, 2, 0)
                        back_conf = sampled_ba[2]
                        cycle_diff = (back_xy - centers_grid) * scale
                        cycle_err2 = cycle_diff[..., 0] * cycle_diff[..., 0] + cycle_diff[..., 1] * cycle_diff[..., 1]
                        valid &= (back_conf >= confidence) & (cycle_err2 <= cycle_tol2)

                        uv_a = centers_grid * scale
                        uv_b = p_ab * scale
                        dt = abs(float(times[va]) - float(times[vb])) * clip_seconds
                        f_t, kai_t, kbi_t, rba_t, tba_t, ka_np, kb_np = _get_geom(va, vb, cid_a, cid_b, device)

                        if source_lenses is None:
                            xa = uv_a[..., 0].long().clamp_(0, rect_w - 1)
                            ya = uv_a[..., 1].long().clamp_(0, rect_h - 1)
                            xb = uv_b[..., 0].long().clamp_(0, rect_w - 1)
                            yb = uv_b[..., 1].long().clamp_(0, rect_h - 1)
                            ma = mask_gpu.get(la)
                            mb = mask_gpu.get(lb)
                            if ma is not None:
                                valid &= ma[ya, xa]
                            if mb is not None:
                                valid &= mb[yb, xb]

                            rows = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
                            if rows.numel() == 0:
                                continue
                            uv_a_flat = uv_a.reshape(-1, 2)[rows]
                            uv_b_flat = uv_b.reshape(-1, 2)[rows]
                            keep_mask = cls._epipolar_filter(
                                uv_a_flat, uv_b_flat, f_t, kai_t, kbi_t, rba_t, tba_t,
                                sampson_tol2, dt > 1e-4, async_sampson_tol2,
                            )
                            keep = rows[keep_mask]
                            count = min(int(keep.numel()), max_samples_per_pair)
                            if count == 0:
                                continue
                            chosen = keep[torch.arange(count, device=device) * keep.numel() // count]
                            x1 = xa.reshape(-1)[chosen]
                            y1 = ya.reshape(-1)[chosen]
                            x2 = xb.reshape(-1)[chosen]
                            y2 = yb.reshape(-1)[chosen]
                            if raw_gpu is not None:
                                rgb_pair = torch.cat((raw_gpu[la][y1, x1], raw_gpu[lb][y2, x2]), dim=1).cpu().numpy()
                            else:
                                x1_np, y1_np = x1.cpu().numpy(), y1.cpu().numpy()
                                x2_np, y2_np = x2.cpu().numpy(), y2.cpu().numpy()
                                rgb_pair = np.column_stack((rect_images[la][y1_np, x1_np], rect_images[lb][y2_np, x2_np]))
                        else:
                            rows = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
                            if rows.numel() == 0:
                                continue
                            cand = min(int(rows.numel()), max_samples_per_pair * 8)
                            sub = rows[torch.arange(cand, device=device) * rows.numel() // cand]
                            raw_a = uv_a.reshape(-1, 2)[sub].cpu().numpy()
                            raw_b = uv_b.reshape(-1, 2)[sub].cpu().numpy()
                            rect_a = _undistort_uv(raw_a, source_lenses[va][1], source_lenses[va][2], ka_np)
                            rect_b = _undistort_uv(raw_b, source_lenses[vb][1], source_lenses[vb][2], kb_np)
                            in_rect = (
                                np.isfinite(rect_a).all(axis=1) & np.isfinite(rect_b).all(axis=1)
                                & (rect_a[:, 0] >= 0) & (rect_a[:, 0] < rect_w)
                                & (rect_a[:, 1] >= 0) & (rect_a[:, 1] < rect_h)
                                & (rect_b[:, 0] >= 0) & (rect_b[:, 0] < rect_w)
                                & (rect_b[:, 1] >= 0) & (rect_b[:, 1] < rect_h)
                            )
                            if not in_rect.any():
                                continue
                            rect_a, rect_b = rect_a[in_rect], rect_b[in_rect]
                            x1_np = rect_a[:, 0].astype(np.intp)
                            y1_np = rect_a[:, 1].astype(np.intp)
                            x2_np = rect_b[:, 0].astype(np.intp)
                            y2_np = rect_b[:, 1].astype(np.intp)
                            m_ok = np.ones(len(rect_a), dtype=bool)
                            ma = masks.get(va)
                            mb = masks.get(vb)
                            if ma is not None:
                                m_ok &= ma[y1_np, x1_np]
                            if mb is not None:
                                m_ok &= mb[y2_np, x2_np]
                            if not m_ok.any():
                                continue
                            rect_a, rect_b = rect_a[m_ok], rect_b[m_ok]
                            x1_np, y1_np = x1_np[m_ok], y1_np[m_ok]
                            x2_np, y2_np = x2_np[m_ok], y2_np[m_ok]
                            keep_mask = cls._epipolar_filter(
                                torch.as_tensor(rect_a, device=device),
                                torch.as_tensor(rect_b, device=device),
                                f_t, kai_t, kbi_t, rba_t, tba_t,
                                sampson_tol2, dt > 1e-4, async_sampson_tol2,
                            ).cpu().numpy()
                            idx = np.flatnonzero(keep_mask)
                            count = min(len(idx), max_samples_per_pair)
                            if count == 0:
                                continue
                            pick = idx[np.arange(count) * len(idx) // count]
                            rgb_pair = np.column_stack((
                                rect_images[la][y1_np[pick], x1_np[pick]],
                                rect_images[lb][y2_np[pick], x2_np[pick]],
                            ))

                        colors.pairs.append(np.repeat([[cid_a, cid_b]], count, axis=0))
                        colors.samples.append(rgb_pair)
                        if split_within_frame:
                            colors.held_out.append(((np.arange(count) % 5) == 0).astype(np.uint8))
                        else:
                            colors.held_out.append(np.full(count, is_validation, dtype=np.uint8))

                    # Release frame GPU tensors immediately so peak VRAM stays low.
                    inferred_pairs = None
                    prepared = None
                    raw_gpu = None
                    mask_gpu.clear()
        finally:
            centers_cache.clear()
            geom_cache.clear()
            # Evict calibration-only matcher features so they do not occupy VRAM during dense reconstruction.
            for cache_obj in (
                getattr(model, "cache", None),
                getattr(getattr(model, "model", None), "feature_cache", None),
                getattr(getattr(model, "base", None), "cache", None),
                getattr(getattr(getattr(model, "base", None), "model", None), "feature_cache", None),
            ):
                if cache_obj is not None and hasattr(cache_obj, "values") and hasattr(cache_obj, "remove"):
                    while cache_obj.values:
                        cache_obj.remove(next(iter(cache_obj.values)))
            if use_cuda:
                torch.cuda.empty_cache()

        colors.fit(solver)
        return colors

    @staticmethod
    def _epipolar_filter(uv_a, uv_b, f_t, kai_t, kbi_t, rba_t, tba_t,
                         sampson_tol2, is_async, async_sampson_tol2):
        u1, v1 = uv_a[:, 0], uv_a[:, 1]
        u2, v2 = uv_b[:, 0], uv_b[:, 1]
        lb0 = f_t[0, 0] * u1 + f_t[0, 1] * v1 + f_t[0, 2]
        lb1 = f_t[1, 0] * u1 + f_t[1, 1] * v1 + f_t[1, 2]
        lb2 = f_t[2, 0] * u1 + f_t[2, 1] * v1 + f_t[2, 2]
        la0 = f_t[0, 0] * u2 + f_t[1, 0] * v2 + f_t[2, 0]
        la1 = f_t[0, 1] * u2 + f_t[1, 1] * v2 + f_t[2, 1]
        num = u2 * lb0 + v2 * lb1 + lb2
        denom = (lb0 * lb0 + lb1 * lb1 + la0 * la0 + la1 * la1).clamp_min(1e-12)
        sampson2 = (num * num) / denom

        # Positive-depth cheirality check via closest-point ray triangulation.
        ones = torch.ones_like(u1)
        h1 = torch.stack((u1, v1, ones), dim=-1)
        h2 = torch.stack((u2, v2, ones), dim=-1)
        d1 = (h1 @ kai_t.T) @ rba_t.T
        d2 = h2 @ kbi_t.T
        a11 = (d1 * d1).sum(dim=-1)
        a22 = (d2 * d2).sum(dim=-1)
        a12 = (d1 * d2).sum(dim=-1)
        b1 = d1 @ tba_t
        b2 = d2 @ tba_t
        det = a11 * a22 - a12 * a12
        z1 = (a12 * b2 - a22 * b1) / det.clamp_min(1e-8)
        z2 = (a11 * b2 - a12 * b1) / det.clamp_min(1e-8)
        front = (det > 1e-8) & (z1 > 0.0) & (z2 > 0.0)

        keep = (sampson2 <= sampson_tol2) & front
        if is_async and int(keep.sum().item()) < 32:
            keep = (sampson2 <= async_sampson_tol2) & front
        return keep

    def corrected(self, frame, images):
        out = []
        for (index, _), image in zip(frame, images):
            cid = self.camera_ids[index]
            if np.all(self.gains[cid] == 1):
                out.append(image)
            else:
                lut = np.ascontiguousarray(self.tables[cid].T)[None, :, :]
                out.append(cv2.LUT(image, lut))
        return tuple(out)

    def apply_saved(self, source, solver):
        from dense_archive import load_dataset_header

        gains = np.ones((len(self.references),3),np.float32)
        used = set()
        doc, _, _ = load_dataset_header(source, include_records=False)
        saved_entries = list(doc.get("camera_gains", []))
        if not saved_entries:
            for idx, v in enumerate(doc.get("views", [])):
                if v.get("camera_gain"):
                    g = v["camera_gain"]
                    saved_entries.append([idx, g[0], g[1], g[2]])
        for entry in saved_entries:
            if len(entry) != 4 or int(entry[0]) not in self.camera_ids:
                raise ValueError("Invalid saved camera color gain")
            camera = self.camera_ids[int(entry[0])]
            gain = np.asarray(entry[1:], dtype=np.float32)
            if camera in used or not ((gain >= .7) & (gain <= 1.4)).all():
                raise ValueError("Invalid or duplicate saved camera color gain")
            used.add(camera)
            gains[camera] = gain
        if not used:
            return False
        self.gains = gains
        self.tables = solver.camera_color_tables(gains)
        self.metrics = np.zeros(8,dtype=np.float64)
        return True

    def records(self):
        for index, gain in zip(self.references,self.gains):
            if np.any(gain != 1):
                yield f"camera_gain {index} " + " ".join(f"{value:.9g}" for value in gain)

    def audit(self):
        return dict(fitted_samples=int(self.metrics[0]),validation_samples=int(self.metrics[1]),
                    before_mae=self.metrics[2:5].tolist(),after_mae=self.metrics[5:].tolist(),
                    corrected_cameras=int(np.any(self.gains != 1,axis=1).sum()),
                    sampled_groups=self.sampled_groups,validation_groups=self.validation_groups)
