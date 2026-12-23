"""Generate calibrated training matches using upstream dense correspondence models."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, zip_longest
import io
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from typing import NamedTuple
import time

import cv2
import numpy as np


if __name__ == "__main__":
    # Embedded Python runtimes can omit the script directory from sys.path.
    sys.path.insert(0,str(Path(__file__).resolve().parent))

from dense_matchers import Roma,Ufm,UfmRomaRefiner,grid
from depth_output import DEFAULT_DEPTH_EDGE_RELATIVE, DepthOutput



def report_stage(label, operation, *args, **kwargs):
    """Report long operations without implying a heartbeat measures progress."""
    started = time.perf_counter()
    finished = Event()
    print(f"Init: {label}...", flush=True)

    def heartbeat():
        while not finished.wait(30):
            elapsed = time.perf_counter() - started
            print(f"Init: {label} still running ({elapsed:.0f} s elapsed; progress unavailable)", flush=True)

    thread = Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        result = operation(*args, **kwargs)
    finally:
        finished.set()
        thread.join()
    print(f"Init: {label} complete ({time.perf_counter()-started:.1f} s)", flush=True)
    return result


def reciprocal_matches(forward, reverse, threshold, cycle, stride, limit, mask_a=None, mask_b=None):
    warp, score = forward
    back, back_score = reverse
    height, width = score.shape
    target_h, target_w = back_score.shape
    if mask_a is not None:
        ma = cv2.resize(mask_a.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        score = np.where(ma, score, 0.0)
    if mask_b is not None:
        mb = cv2.resize(mask_b.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        back_score = np.where(mb, back_score, 0.0)
    offset = stride // 2
    y, x = np.mgrid[offset:height:stride, offset:width:stride]
    start = np.stack((x.ravel() + .5, y.ravel() + .5), axis=-1).astype(np.float32)
    end = warp[y.ravel(), x.ravel()]
    valid = (score[y.ravel(), x.ravel()] >= threshold) & np.isfinite(end).all(axis=1)
    valid &= (end[:, 0] >= .5) & (end[:, 0] <= target_w - .5)
    valid &= (end[:, 1] >= .5) & (end[:, 1] <= target_h - .5)
    start, end = start[valid], end[valid]
    if not len(start):
        return start, end
    # remap requires map dimensions below SHRT_MAX.
    keep = []
    for a, b in zip(np.array_split(start, math.ceil(len(start) / 16000)),
                    np.array_split(end, math.ceil(len(end) / 16000))):
        mx, my = (b - .5).T[..., None]
        round_trip = cv2.remap(back, mx, my, cv2.INTER_LINEAR)[:, 0]
        covisible = cv2.remap(back_score, mx, my, cv2.INTER_LINEAR)[:, 0]
        keep.append((covisible >= threshold) & (np.linalg.norm(round_trip - a, axis=1) <= cycle))
    valid = np.flatnonzero(np.concatenate(keep))
    if len(valid) > limit:
        valid = valid[np.linspace(0, len(valid), limit, endpoint=False, dtype=int)]
    start, end = start[valid], end[valid]
    return start / (width, height), end / (target_w, target_h)


VIEW = re.compile(r'\s*view\s+"((?:[^"\\]|\\.)*)"\s+(\S+)\s+([01])(?:\s|$)')


def cadence_groups(cameras, interval):
    sequences = [sorted(samples) for samples in cameras.values()]
    start = min(samples[0][0] for samples in sequences)
    stop = max(samples[-1][0] for samples in sequences)
    count = int(math.floor((stop-start)/interval+1e-6))+1
    groups = [[] for _ in range(max(0, count))]
    for samples in sequences:
        times = [entry[0] for entry in samples]
        previous = -1
        for frame, group in enumerate(groups):
            nominal = start + interval*frame
            after = bisect_left(times, nominal)
            candidates = (i for i in (after-1,after) if previous < i < len(samples))
            selected = min(candidates, key=lambda i: abs(times[i]-nominal), default=None)
            if selected is not None and abs(times[selected]-nominal) <= .5*interval+1e-7:
                _, index, path = samples[selected]
                group.append((index,path))
                previous = selected
    return [group for group in groups if len(group) >= 2]


def synchronized_views(manifest, distinct_exposures=False, exposure_selection="nearest"):
    from dense_archive import load_dataset_header

    doc, _, _ = load_dataset_header(manifest, include_records=False)
    frames = defaultdict(list)
    frame_interval = doc.get("frame_interval")
    calibrations = {}
    times = {}
    cameras = defaultdict(list)
    for view_index, v in enumerate(doc.get("views", [])):
        if not bool(v.get("held_out", False)):
            path = Path(manifest).parent / v["image"]
            at = float(v["time"])
            if not math.isfinite(at) or not 0 <= at <= 1:
                raise ValueError(f"Invalid capture time for view {view_index}")
            calibration = tuple(float(x) for x in (*v["intrinsics"], *v["world_to_camera"]))
            samples = cameras[calibration]
            if exposure_selection == "frame-index" or not distinct_exposures or not samples or samples[-1][0] != at:
                frames[at].append((view_index, path))
                calibrations[view_index] = calibration
                times[view_index] = at
                samples.append((at, view_index, path))
    timestamps = sorted(frames)
    groups = [frames[t] for t in timestamps if len(frames[t]) >= 2]
    if frame_interval is not None and not 0 < frame_interval <= 1:
        raise ValueError("Invalid capture cadence")
    if exposure_selection == "frame-index":
        sequences = [[(index,path) if i == 0 or at != samples[i-1][0] else None
                      for i,(at,index,path) in enumerate(samples)] for samples in cameras.values()]
        groups = [[view for view in group if view is not None] for group in zip_longest(*sequences)]
        groups = [group for group in groups if len(group) >= 2]
        if frame_interval is None:
            gaps = [b[0]-a[0] for samples in cameras.values() for a,b in zip(samples,samples[1:]) if b[0] > a[0]]
            frame_interval = float(np.median(gaps)) if gaps else None
    elif frame_interval is not None and len(cameras) >= 2 and len(timestamps) > 1 and (
        min(np.diff(timestamps)) < .75*frame_interval
    ):
        groups = cadence_groups(cameras,frame_interval)
    if frame_interval is None and len(timestamps) > 1:
        frame_interval = float(np.median(np.diff(timestamps)))
    return groups, frame_interval, calibrations, times


def _fnv1a_mask_edit_path(mask_folder: Path, image_path: Path) -> Path:
    abs_img = Path(os.path.normpath(str(image_path.resolve())))
    abs_parent = Path(os.path.normpath(str(mask_folder.resolve().parent)))
    try:
        identity = abs_img.relative_to(abs_parent).as_posix()
    except ValueError:
        identity = abs_img.as_posix()
    key = 14695981039346656037
    for ch in identity.lower():
        key ^= ord(ch) & 0xFFFF
        key = (key * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return mask_folder / f"{key:016x}.png"


def capture_masks(source, frames, mask_edits=None):
    from dense_archive import load_dataset_header

    indexes = {index for frame in frames for index, _ in frame}
    masks, cache = {}, {}
    doc, _, _ = load_dataset_header(source, include_records=False)
    views = doc.get("views", [])
    for idx, v in enumerate(views):
        m_rel = v.get("mask")
        if m_rel and idx in indexes:
            path = Path(source).parent / m_rel
            if path not in cache:
                rgb = load_rgb(path)
                cache[path] = (rgb == 255).all(axis=2)
            masks[idx] = cache[path]
    for entry in doc.get("masks", []):
        idx, m_rel = int(entry[0]), entry[1]
        if m_rel and idx in indexes:
            path = Path(source).parent / m_rel
            if path not in cache:
                rgb = load_rgb(path)
                cache[path] = (rgb == 255).all(axis=2)
            masks[idx] = cache[path]

    if mask_edits is not None:
        edit_dir = Path(mask_edits)
        if edit_dir.is_dir():
            loaded_edits = 0
            fg_ratios = []
            for idx, v in enumerate(views):
                if idx not in indexes:
                    continue
                rel = v.get("image")
                if not rel:
                    continue
                img_path = Path(source).parent / rel
                mpath = _fnv1a_mask_edit_path(edit_dir, img_path)
                if not mpath.is_file():
                    continue
                if mpath not in cache:
                    gray = cv2.imdecode(np.fromfile(mpath, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    if gray is None:
                        continue
                    cache[mpath] = gray >= 128
                em = cache[mpath]
                loaded_edits += 1
                fg_ratios.append(float(np.mean(em)))
                if idx in masks:
                    base_m = masks[idx]
                    if em.shape != base_m.shape:
                        em = cv2.resize(em.astype(np.uint8), (base_m.shape[1], base_m.shape[0]),
                                        interpolation=cv2.INTER_NEAREST_EXACT) > 0
                    masks[idx] = base_m & em
                else:
                    masks[idx] = em
            if loaded_edits:
                avg_fg = 100.0 * float(np.mean(fg_ratios))
                print(f"Dense masks: applied {loaded_edits}/{len(indexes)} foreground masks "
                      f"(avg {avg_fg:.1f}% foreground kept, ~{100.0 - avg_fg:.1f}% background skipped)", flush=True)
    return masks


def load_rgb(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_rgb_reduced(path, denom):
    flag = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    if Path(path).suffix.lower() in (".jpg", ".jpeg"):
        if denom >= 4:
            flag = cv2.IMREAD_REDUCED_COLOR_4 | cv2.IMREAD_IGNORE_ORIENTATION
        elif denom >= 2:
            flag = cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def subframe_grid(frames, calibrations, lenses, masks, max_dim=1920):
    """Express each camera in the common pixel grid required by the batched CUDA solver."""
    from PIL import Image

    sizes = {}
    def size(path, camera):
        if camera not in sizes:
            with Image.open(path) as image:
                sizes[camera] = image.size
        return sizes[camera]

    rect_sizes, raw_sizes = {}, {}
    for frame in frames:
        for index, path in frame:
            camera = calibrations[index]
            rect_sizes[index] = size(path, camera)
            if lenses is not None:
                raw_sizes[index] = size(lenses[index][0], ("raw", camera))
    distinct = set(rect_sizes.values()) | set(raw_sizes.values())

    # Use a real camera grid near the median pixel count, capped to max_dim so 4K/5K
    # rigs do not waste VRAM and bandwidth on pixels far finer than the dense matcher.
    camera_sizes = sorted((v for k, v in sizes.items() if k[0] != "raw"), key=lambda v: v[0]*v[1])
    width, height = camera_sizes[len(camera_sizes)//2]
    if max_dim and max(width, height) > max_dim:
        scale = max_dim / max(width, height)
        width = max(2, int(round(width * scale)))
        height = max(2, int(round(height * scale)))
    if len(distinct) == 1 and next(iter(distinct)) == (width, height):
        return load_rgb, (width, height)

    min_src_w = min(w for w, _ in distinct)
    min_src_h = min(h for _, h in distinct)
    decode_denom = 4 if (min_src_w >= 4 * width and min_src_h >= 4 * height) else (
        2 if (min_src_w >= 2 * width and min_src_h >= 2 * height) else 1
    )

    resized_masks = {}
    for index, (w, h) in rect_sizes.items():
        sx, sy = width/w, height/h
        fx, fy, cx, cy, *pose = calibrations[index]
        calibrations[index] = (sx*fx, sy*fy, sx*cx, sy*cy, *pose)
        if index in masks and (w,h) != (width,height):
            mask = masks[index]
            key = id(mask)
            if key not in resized_masks:
                resized_masks[key] = cv2.resize(mask.astype(np.uint8), (width,height),
                                                interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            masks[index] = resized_masks[key]
        if lenses is not None:
            path, k, distortion = lenses[index]
            rw, rh = raw_sizes[index]
            lenses[index] = path, np.diag([width/rw, height/rh, 1.]) @ k, distortion

    def read(path):
        rgb = load_rgb_reduced(path, decode_denom) if decode_denom > 1 else load_rgb(path)
        if rgb.shape[:2] == (height, width):
            return rgb
        interp = cv2.INTER_AREA if rgb.shape[1] > width and rgb.shape[0] > height else cv2.INTER_LINEAR
        return cv2.resize(rgb, (width,height), interpolation=interp)
    print(f"Subframe solver grid {width}x{height} for {len(distinct)} input sizes", flush=True)
    return read, (width,height)


class ImageView(NamedTuple):
    index: int
    size: tuple
    matcher_input: object


class MotionLink(NamedTuple):
    endpoint: ImageView
    forward: tuple
    reverse: tuple


def prepare_frame(model, frame):
    if len(frame) > 1:
        with ThreadPoolExecutor(max_workers=min(len(frame), os.cpu_count() or 4)) as pool:
            rgbs = list(pool.map(load_rgb, (path for _, path in frame)))
    else:
        rgbs = [load_rgb(path) for _, path in frame]
    return [ImageView(index, (rgb.shape[1], rgb.shape[0]), model.prepare(rgb))
            for (index, _), rgb in zip(frame, rgbs)]


def sample_field(field, coordinates):
    parts = np.array_split(coordinates - .5, math.ceil(len(coordinates) / 16000))
    return np.concatenate([cv2.remap(field, x[:, None], y[:, None], cv2.INTER_LINEAR)[:, 0]
                           for x, y in (part.astype(np.float32).T for part in parts)])


def transport(points, link, confidence, cycle):
    warp, score = link.forward
    reverse, reverse_score = link.reverse
    if not len(points):
        return points, np.empty(0, dtype=bool)
    source = points * np.array(score.shape[::-1], dtype=np.float32)
    destination = sample_field(warp, source)
    size = np.array(reverse_score.shape[::-1], dtype=np.float32)
    valid = np.isfinite(destination).all(axis=1)
    valid &= ((destination >= .5) & (destination <= size - .5)).all(axis=1)
    valid &= sample_field(score, source) >= confidence
    if valid.any():
        end = destination[valid]
        keep = sample_field(reverse_score, end) >= confidence
        keep &= np.linalg.norm(sample_field(reverse, end) - source[valid], axis=1) <= cycle
        valid[valid] = keep
    return destination / size, valid


def temporal_links(model, images, indices, following, calibrations):
    target_by_camera = defaultdict(list)
    source_counts = defaultdict(int)
    for image in images:
        source_counts[calibrations[image.index], image.size] += 1
    for image in following:
        target_by_camera[calibrations[image.index], image.size].append(image)
    links = {}
    for i in sorted(indices):
        image = images[i]
        key = calibrations[image.index], image.size
        candidates = target_by_camera[key]
        if source_counts[key] == 1 and len(candidates) == 1:
            target = candidates[0]
            forward, reverse = model.pair(image.matcher_input, target.matcher_input)
            links[image.index] = MotionLink(target, forward, reverse)
    return links


def write_fusion(out, groups, duration, times):
    fused = 0
    for anchor, edges in groups.items():
        if len(edges) == 1:
            out.write(edges[0][2])
            continue
        primary = [anchor] + [edge[0] for edge in edges[:63]]
        future = {}
        for _, endpoints, _ in edges[:63]:
            for point in endpoints:
                future[point[0]] = point
        secondary = list(future.values())
        if secondary:
            source = [times[item[0]] for item in primary]
            target = [times[item[0]] for item in secondary]
            if not (max(source)+1e-5 <= min(target) or max(target)+1e-5 <= min(source)):
                secondary = []
        measurements = " ".join(f"{index} {x} {y}" for index,x,y in primary + secondary)
        out.write(f"fuse {duration:.9g} {len(primary)} {len(secondary)} {measurements}\n")
        for _,_,line in edges[63:]:
            out.write(line)
        fused += 1
    return fused


def future_pixels(first, second, uv, xy, links, args, times):
    link_a, link_b = links.get(first.index), links.get(second.index)
    primary = sorted((times[first.index],times[second.index]))
    if link_a is not None and link_b is not None:
        target = sorted((times[link_a.endpoint.index],times[link_b.endpoint.index]))
        if not (primary[1]+1e-5 <= target[0] or target[1]+1e-5 <= primary[0]):
            link_a = None
    if link_a is None or link_b is None:
        return None,None,np.zeros(len(uv),dtype=bool)
    future_a,valid_a = transport(uv,link_a,args.confidence,args.cycle)
    future_b,valid_b = transport(xy,link_b,args.confidence,args.cycle)
    return future_a*link_a.endpoint.size,future_b*link_b.endpoint.size,valid_a & valid_b


def write_pair(out, first, second, uv, xy, duration, links, args, times, groups):
    future_a,future_b,motion = future_pixels(first,second,uv,xy,links,args,times)
    primary = sorted((times[first.index],times[second.index]))
    uv *= first.size
    xy *= second.size
    for i, ((u, v), (x, y)) in enumerate(zip(uv, xy)):
        anchor = first.index, f"{u:.5f}", f"{v:.5f}"
        other = second.index, f"{x:.5f}", f"{y:.5f}"
        record = f"{anchor[0]} {other[0]} {anchor[1]} {anchor[2]} {other[1]} {other[2]} {duration:.9g}"
        endpoints = ()
        if motion[i]:
            ua, va = future_a[i]
            ub, vb = future_b[i]
            endpoints = ((links[first.index].endpoint.index, f"{ua:.5f}", f"{va:.5f}"),
                         (links[second.index].endpoint.index, f"{ub:.5f}", f"{vb:.5f}"))
            line = (f"track {record} {endpoints[0][0]} {endpoints[1][0]} "
                    f"{endpoints[0][1]} {endpoints[0][2]} {endpoints[1][1]} {endpoints[1][2]}\n")
        else:
            spread = primary[1]-primary[0]
            tolerance = f" {min(1.,spread+1e-6):.9g}" if spread > 1e-5 else ""
            line = f"match {record}{tolerance}\n"
        if groups is None:
            out.write(line)
        else:
            groups[anchor].append((other,endpoints,line))
    return int(motion.sum())


def depth_endpoints(seeds, images, links, args, times):
    if not links:
        return None,0
    images = {image.index:image for image in images}
    suffixes = [""]*len(seeds)
    tracked = 0
    for a,b in np.unique(np.column_stack((seeds["source"],seeds["partner"])),axis=0):
        ids = np.flatnonzero((seeds["source"]==a) & (seeds["partner"]==b))
        first,second = images[a],images[b]
        uv,xy = seeds["uv"][ids]/first.size,seeds["xy"][ids]/second.size
        future_a,future_b,valid = future_pixels(first,second,uv,xy,links,args,times)
        if not valid.any():
            continue
        target_a,target_b = links[a].endpoint.index,links[b].endpoint.index
        for i in np.flatnonzero(valid):
            x,y = future_a[i]
            u,v = future_b[i]
            suffixes[ids[i]] = f" {target_a} {target_b} {x:.7g} {y:.7g} {u:.7g} {v:.7g}"
        tracked += int(valid.sum())
    return suffixes,tracked


def source_lenses(path,manifest,frames):
    if path is None:
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    lookup = {(manifest.parent / name).resolve(): row for name,row in rows.items()}
    lenses = {}
    for index,image in {pair for frame in frames for pair in frame}:
        row = lookup.get(image.resolve())
        if row is None:
            raise ValueError(f"Missing original lens for {image.name}")
        raw = (path.parent / row["source"]).resolve()
        values = np.asarray(row["intrinsics"],dtype=np.float64)
        lens = np.asarray(row["distortion"],dtype=np.float64)
        if (not raw.is_file() or values.shape != (4,) or lens.shape != (5,) or
                not np.isfinite(values).all() or not np.isfinite(lens).all() or np.any(values[:2] <= 0)):
            raise ValueError(f"Invalid original frame or lens for {image.name}")
        fx,fy,cx,cy = values
        lenses[index] = (raw,np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]),lens)
    return lenses


FILTER_CAPTURE_OPTIONS = ("method", "subframe_fps", "frame_step", "exposure_selection", "max_exposure_groups",
                          "max_matches", "stride", "subframe_motion", "spatial_neighbors", "max_exposure_gap_ms",
                          "seed_selection", "save_depth")


def run(args, model_factory):
    source, output = args.dataset.resolve(), args.output.resolve()
    overwrite = bool(getattr(args, "overwrite", False))
    if output.parent != source.parent or (output.exists() and not overwrite):
        raise ValueError("Choose a new output manifest beside the input manifest")
    from_raw = getattr(args, "from_dense", None) or getattr(args, "from_raw_owners", None)
    selection = getattr(args,"exposure_selection","nearest")
    frames, interval, calibrations, times = synchronized_views(
        source, bool(getattr(args,"subframe_fps",None)) or (from_raw is not None), selection)
    if not frames:
        raise ValueError("Dense reconstruction needs simultaneous training views")
    measured_depth = args.method == "depth"
    if measured_depth and interval and len(frames) > 1:
        stamps = [np.median([times[index] for index,_ in frame]) for frame in frames]
        if not np.allclose(np.diff(stamps),interval,atol=.35*interval+1e-6,rtol=0):
            raise ValueError("Depth import requires consecutive synchronized frame groups")
    frame_numbers = list(range(args.depth_first_frame,args.depth_first_frame+len(frames),args.frame_step))
    frames = frames[::args.frame_step]
    group_limit = getattr(args,"max_exposure_groups",0)
    if group_limit and len(frames) > group_limit:
        selected = np.linspace(0,len(frames)-1,group_limit,dtype=np.intp)
        frames = [frames[i] for i in selected]
    if args.max_matches and len(frames) > args.max_matches:
        indices = np.linspace(0, len(frames), args.max_matches, endpoint=False, dtype=int)
        frames = [frames[i] for i in indices]
        frame_numbers = [frame_numbers[i] for i in indices]
    verifier = None
    if measured_depth or args.generate_depth:
        from depth_seeds import DepthVerifier,write_seeds
        verifier = DepthVerifier(args.depth_backend)
    if args.generate_depth:
        from depth_reconstruction import FrameDepth,spread
    voxel_multiplier = float(getattr(args, "voxel_multiplier", 1.0))
    started = time.perf_counter()
    model = None if (measured_depth or from_raw is not None) else model_factory()
    model_seconds = time.perf_counter()-started
    save_depth = getattr(args,"save_depth",False)
    occupancy_retirement = bool(getattr(args,"occupancy_retirement",False))
    stationary_backbone = bool(getattr(args,"stationary_backbone",False))
    if stationary_backbone and not occupancy_retirement:
        raise ValueError("Stationary backbone requires occupancy retirement and measured depth")
    mask_edits = getattr(args, "mask_edits", None)
    masks = capture_masks(source, frames, mask_edits=mask_edits) if (
        getattr(args, "subframe_fps", None) or save_depth or mask_edits is not None
    ) else {}
    read_rgb = load_rgb
    raw_only = False
    raw_writer = None
    subframe = owner_frames = depth_output = None
    pending_owner = None
    fitted_colors = None
    color_seconds = 0.
    edge_relative = getattr(args,"depth_edge_relative",None)
    if edge_relative is None:
        edge_relative = DEFAULT_DEPTH_EDGE_RELATIVE
    if getattr(args,"subframe_fps",None) or from_raw is not None:
        from subframe_seeds import SubframeSeeds
        from trajectory_init import InitSettings, OwnerFrame, aggregate_owner_voxels, apply_knn_after, estimate_voxel, infer_temporal_velocity, limit_trajectories, merge
        from trajectory_store import OwnerFrames, merge_spooled
        init_settings = InitSettings(**json.loads(getattr(args, "init_settings", "{}")))
        motion_mode = getattr(args,"subframe_motion","6dof")
        if from_raw is None and len(frames) < 2 and (getattr(args,"knn_after",True) or motion_mode == "temporal-knn"):
            raise ValueError("Velocity matching needs at least two sampled exposures")
        max_cams = max(map(len, frames))
        neighbors = getattr(args,"spatial_neighbors",None)
        if neighbors is None:
            if args.method == "ufm" and max_cams > 12:
                neighbors = 2
            elif args.method == "ufm" and max_cams > 8:
                neighbors = 3
            else:
                neighbors = 0
        stride = args.stride
        if stride == 1 and args.method in ("ufm", "roma") and max_cams > 12 and not getattr(args, "_stride_explicit", False):
            stride = 2
        exposure_gap = getattr(args,"max_exposure_gap_ms",0.)
        lenses = source_lenses(getattr(args,"source_lenses",None),source,frames)
        read_rgb, solver_size = subframe_grid(frames, calibrations, lenses, masks)
        subframe = None if from_raw is not None else SubframeSeeds(args.subframe_fps,interval,stride,args.confidence,neighbors,
                                 motion_mode == "6dof",exposure_gap*.001,
                                 track_exposure=motion_mode == "temporal-knn",
                                 seed_selection=getattr(args,"seed_selection","support"),
                                 depth_edge_relative=edge_relative,
                                 source_lenses=lenses,
                                 owner_projection=getattr(args,"owner_projection","measured"),
                                 cross_view_filter=bool(getattr(args,"cross_view_filter",False)),
                                 verify_depth_color=getattr(args,"verify_depth_color",0),
                                 temporal_window=getattr(args,"temporal_window",1),
                                 depth_resolution=getattr(args,"depth_resolution",504))
        if subframe is not None and getattr(args, "filter_cloud", None):
            subframe.saved_tracks = model
        from camera_colors import CameraColors
        if subframe is not None:
            saved_colors = CameraColors(calibrations)
            if saved_colors.apply_saved(source,subframe.solver):
                subframe.camera_colors = saved_colors
            elif getattr(args,"calibrate_colors",False):
                color_started = time.perf_counter()
                fitted_colors = subframe.fit_colors(frames,calibrations,times,read_rgb,model,masks)
                color_seconds = time.perf_counter()-color_started
                print(f"Camera color calibration: {fitted_colors.audit()} ({color_seconds:.2f} s)",flush=True)
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        limit = getattr(args,"max_trajectories",0)
        memory_limit = getattr(args,"trajectory_memory_mib",4096)*1024**2
        raw_only = bool(getattr(args, "dense_only", False) or getattr(args, "raw_owners_only", False))
        owner_frames = None if raw_only else OwnerFrames(output.parent,memory_limit)
        dense_out_arg = getattr(args, "dense_output", None) or getattr(args, "raw_owners_manifest", None)
        if dense_out_arg is not None:
            from dense_archive import DenseReconstructionWriter
            raw_writer = DenseReconstructionWriter(source, dense_out_arg.resolve())
            if subframe is not None:
                subframe.capture_timed_frames = not subframe.saved_tracks
                if raw_only and not subframe.saved_tracks and not lenses:
                    raw_writer.filter_settings = {key: getattr(args, key, None) for key in FILTER_CAPTURE_OPTIONS}
                    raw_writer.filter_settings["grid"] = list(model.size)
                    subframe.cache_tracks = raw_writer.write_filter_batch
        if subframe is not None and not subframe.saved_tracks and occupancy_retirement:
            subframe.capture_timed_frames = True
        preview = None
        if getattr(args,"stage_preview",None) is not None:
            from stage_preview import StagePreview
            preview = StagePreview(source,args.stage_preview)
        matching_seconds = owner_store_seconds = 0.
        owner_voxel = None
        owner_aggregation_seconds = 0.
        screen_z_med = None
        screen_merge_stride = None

        def _group_cameras(group_index):
            group = [index for index, _ in frames[group_index]]
            cam = np.asarray([calibrations[index] for index in group], np.float64)
            intr = np.repeat(np.eye(3, dtype=np.float64)[None], len(group), axis=0)
            intr[:, 0, 0], intr[:, 1, 1], intr[:, 0, 2], intr[:, 1, 2] = cam[:, :4].T
            poses = cam[:, 4:].reshape(-1, 3, 4)
            return poses, intr

        def voxelize(owners):
            nonlocal owner_voxel
            if owner_voxel is None:
                owner_voxel = estimate_voxel([owners], 200000) * voxel_multiplier
            grid_scale = owner_voxel if motion_mode == "static" else owner_voxel*args.dynamic_voxel_scale
            bound = (1 << 20)*grid_scale
            keep = np.all((owners.xyz >= -bound) & (owners.xyz < bound), axis=1)
            if not keep.all():
                def subset(values):
                    return values[keep] if values is not None else None
                owners = OwnerFrame(owners.time, owners.xyz[keep], owners.rgb[keep], owners.velocity[keep],
                                    subset(owners.exposure_times), motion_known=subset(owners.motion_known),
                                    camera=subset(owners.camera))
            if init_settings.matching == "voxel":
                owners.velocity = np.zeros_like(owners.xyz)
                owners.motion_known = None
            return aggregate_owner_voxels(owners, owner_voxel, interval * args.frame_step,
                                          args.dynamic_voxel_scale, args.static_voxel_scale, motion_mode == "static",
                                          init_settings.static_color_tolerance)
        knn = bool(getattr(args,"knn_after",True))
        pending_owner = None
        knn_after_seconds = 0.
        corrected_pre = 0

        def commit_owner(num, owners, next_owners=None):
            nonlocal owner_voxel, owner_aggregation_seconds, owner_store_seconds, knn_after_seconds, corrected_pre, screen_z_med, screen_merge_stride
            if knn and motion_mode == "6dof" and init_settings.matching != "voxel" and next_owners is not None and len(owners.xyz) and len(next_owners.xyz):
                k_start = time.perf_counter()
                if owner_voxel is None:
                    owner_voxel = estimate_voxel([owners], 200000) * voxel_multiplier
                dt_k = next_owners.time - owners.time
                if dt_k > 0:
                    from trajectory_init import correct_owner_velocity_fast
                    support = np.ones(len(owners.xyz), dtype=bool)
                    next_support = np.ones(len(next_owners.xyz), dtype=bool)
                    corrected, changed = correct_owner_velocity_fast(
                        owners.xyz, owners.velocity * dt_k, owners.rgb, support,
                        next_owners.xyz, next_owners.rgb, next_support,
                        scale=owner_voxel / .651134)
                    vel_new = corrected / dt_k
                    valid_k = changed & np.all(np.isfinite(vel_new) & (np.abs(vel_new) <= 65504), axis=1)
                    if valid_k.any():
                        owners.velocity[valid_k] = vel_new[valid_k]
                        if owners.motion_known is not None:
                            owners.motion_known[valid_k] = True
                        corrected_pre += int(valid_k.sum())
                knn_after_seconds += time.perf_counter() - k_start
            started = time.perf_counter()
            if occupancy_retirement and len(owners.xyz):
                if init_settings.matching == "screen":
                    from screen_merge import compute_merge_stride, screen_merge_frame
                    if owner_voxel is None:
                        owner_voxel = estimate_voxel([owners], 200000) * voxel_multiplier
                    poses, intr = _group_cameras(num - 1)
                    if screen_merge_stride is None:
                        screen_merge_stride = compute_merge_stride(solver_size, len(owners.xyz), len(poses))
                    owners, screen_z_med = screen_merge_frame(
                        owners, poses, intr, solver_size, interval * args.frame_step,
                        merge_stride=screen_merge_stride,
                        pixel_motion_threshold=init_settings.pixel_motion_threshold,
                        depth_rel=init_settings.empty_relative,
                        color_tol=init_settings.color_tolerance,
                        position_only=(motion_mode == "static"),
                        z_med=screen_z_med,
                    )
                else:
                    owners = voxelize(owners)
                if preview is not None:
                    moving = np.linalg.norm(owners.velocity*interval*args.frame_step,axis=1) >= .25*owner_voxel
                    preview.capture(1,"Fine dynamic voxel grid",owners,moving=moving,frame_number=num-1)
                    preview.capture(2,"Coarse static voxel grid",owners,moving=~moving,frame_number=num-1)
                    preview.capture(3,"Combined owner grids",owners,frame_number=num-1)
            owner_aggregation_seconds += time.perf_counter() - started
            started = time.perf_counter()
            owner_frames.append(owners)
            owner_store_seconds += time.perf_counter() - started
            if from_raw is not None:
                kind_label = "screen-merged tracks" if init_settings.matching == "screen" else "voxelized tracks"
                print(f"Init frame {num}: {len(owners.xyz)} {kind_label}", flush=True)
            else:
                print(f"Subframe {num}/{len(frames)}: {len(owners.xyz)} visible tracks", flush=True)
    duration = min(1., interval * args.frame_step * 2) if interval else 1.
    pending = None
    total = tracked = fused = verified = 0
    following = None
    reverse_links = {}
    published = False
    depth_prefetch_pool = None
    try:
        raw_depths = {}
        saved_depth_blocks = {}
        saved_camera_gains = []
        external_depth_records = None
        external_depth_name = None
        if from_raw is not None:
            from dense_archive import read_dense_header
            _, _, saved_depth_blocks, saved_camera_gains = read_dense_header(from_raw)
        need_internal_depth = (
            (save_depth and (from_raw is None or not saved_depth_blocks))
            or (occupancy_retirement and from_raw is None)
        )
        if need_internal_depth:
            # Keep DepthOutput internal during GPU matching so frame_depths_gpu stays on-device.
            depth_output = DepthOutput(output,masks,internal=True)
        with NamedTemporaryFile(mode="w", dir=output.parent, prefix=".dense-", suffix=".pending",
                                encoding="utf-8", newline="\n", delete=False) as pending_txt:
            pending = Path(pending_txt.name)
            legacy_text_out = (
                not (subframe or from_raw is not None)
                and output.suffix.lower() == ".blitzdata"
            )
            out = pending_txt if legacy_text_out else io.StringIO()
            if legacy_text_out:
                with source.open(encoding="utf-8") as original:
                    for line in original:
                        if VIEW.match(line):
                            out.write("# blitz-dense 1\n")
                            out.write(line)
                            break
                        out.write(line)
                    for line in original:
                        if not save_depth or not line.lstrip().startswith("depth "):
                            out.write(line)
                out.write("\n")
                if fitted_colors is not None:
                    for record in fitted_colors.records():
                        out.write(record+"\n")
            prefetch_workers = min(len(frames[0]), max(4, min(8, os.cpu_count() or 4))) if frames else 8
            prefetch_pool = ThreadPoolExecutor(max_workers=prefetch_workers) if subframe and len(frames) > 1 else None
            def _submit_group(group):
                return [(index, prefetch_pool.submit(read_rgb, path)) for index, path in group]
            next_futures = _submit_group(frames[0]) if prefetch_pool is not None else None
            if from_raw is not None:
                from dense_archive import iter_dense_frames, iter_timed_frames
                from occupancy_visibility import rasterize_raw_depth_group
                timed_iter = None
                timed_row = None
                img_hw = None
                need_raster_depth = (not saved_depth_blocks) and (occupancy_retirement or save_depth)
                if need_raster_depth and frames and frames[0]:
                    img_hw = solver_size[::-1]
                group_times = np.asarray([np.median([times[index] for index, _ in group])
                                          for group in frames])
                for number, (stamp, xyz, rgb, vel, exposure, known, camera) in enumerate(iter_dense_frames(from_raw,exposure=True,evidence=True), 1):
                    if motion_mode == "temporal-knn" or (motion_mode == "static" and not occupancy_retirement):
                        vel = np.zeros_like(vel)
                    if need_raster_depth and occupancy_retirement and img_hw is not None and (number - 1) < len(frames) and len(xyz):
                        group = [index for index, _ in frames[number - 1]]
                        if len(group) >= 2:
                            cams_arr = np.asarray([calibrations[i] for i in group], np.float32)
                            raw_depths[number - 1] = rasterize_raw_depth_group(xyz, cams_arr, img_hw)
                    if need_raster_depth and save_depth and depth_output is not None and img_hw is not None and len(xyz):
                        slot = int(np.argmin(np.abs(group_times - stamp)))
                        if abs(group_times[slot] - stamp) <= interval * .5:
                            group = [index for index, _ in frames[slot]]
                            cams_arr = np.asarray([calibrations[i] for i in group], np.float32)
                            offsets = np.asarray([times[i] - stamp for i in group], np.float32)
                            depth_maps, _ = rasterize_raw_depth_group(
                                xyz, cams_arr, img_hw, args.depth_resolution, velocity=vel, offsets=offsets)
                            for index, depth in zip(group, depth_maps):
                                if index in masks:
                                    h, w = depth.shape
                                    valid = cv2.resize(masks[index].astype(np.uint8), (w, h),
                                                       interpolation=cv2.INTER_NEAREST)
                                    depth[valid == 0] = 0
                                depth_output.owners_dense(index, depth)
                    owners = OwnerFrame(stamp, xyz, rgb, vel, exposure, motion_known=known, camera=camera)
                    started = time.perf_counter()
                    if occupancy_retirement and owners.camera is None:
                        if timed_iter is None:
                            timed_iter = iter_timed_frames(from_raw)
                            timed_row = next(timed_iter, None)
                        while timed_row is not None and timed_row[0] < number - 1:
                            timed_row = next(timed_iter, None)
                        if timed_row is not None and timed_row[0] == number - 1:
                            owners = owners.with_camera_observations(timed_row[1:], calibrations, times)
                            timed_row = next(timed_iter, None)
                    if pending_owner is not None:
                        commit_owner(pending_owner[0], pending_owner[1], owners)
                    pending_owner = (number, owners)
            try:
              for number, frame in (enumerate(frames, 1) if from_raw is None else ()):
                count = 0
                frame_budget = (args.max_matches//len(frames) + (number <= args.max_matches % len(frames))
                                if args.max_matches else None)
                if measured_depth:
                    cache = args.depth_cache/f"{frame_numbers[number-1]:06d}.npz"
                    width = min(.49,duration) if interval else duration
                    accepted = verifier.write_frame(out,cache,frame,calibrations,load_rgb,args.stride,frame_budget,
                                                    width,args.depth_normals,depth_output=depth_output)
                    total += accepted
                    verified += accepted
                    print(f"Depth frame {number}/{len(frames)}: {accepted} verified seeds", flush=True)
                    continue
                if subframe:
                    started = time.perf_counter()
                    preloaded = {index: fut.result() for index, fut in next_futures} if next_futures is not None else None
                    if prefetch_pool is not None and number < len(frames):
                        next_futures = _submit_group(frames[number])
                    else:
                        next_futures = None
                    next_frame = frames[number] if number < len(frames) else None
                    owners = subframe.frame(frame,calibrations,times,read_rgb,model,frame_budget,masks,
                                            depth_output=depth_output,preloaded=preloaded,next_frame=next_frame)
                    timed = subframe.last_timed_frame
                    if raw_writer is not None:
                        raw_writer.write_frame(number-1, owners)
                        if subframe.last_timed_frame is not None:
                            raw_writer.write_timed_frame(number-1, *subframe.last_timed_frame)
                            subframe.last_timed_frame = None
                    if raw_only:
                        print(f"Dense frame {number}/{len(frames)}: {len(owners.xyz)} points", flush=True)
                        total += len(owners.xyz)
                        continue
                    if preview is not None:
                        preview.capture(0,"Raw UFM owners",owners,frame_number=number-1)
                    matching_seconds += time.perf_counter()-started
                    if occupancy_retirement and len(owners.xyz) and timed is not None:
                        owners = owners.with_camera_observations(timed, calibrations, times)
                    if pending_owner is not None:
                        commit_owner(pending_owner[0], pending_owner[1], owners)
                    pending_owner = (number, owners)
                    continue
                pairs = list(combinations(range(len(frame)), 2))
                if len(pairs) > frame_budget:
                    indices = np.linspace(0, len(pairs), frame_budget, endpoint=False, dtype=int)
                    pairs = [pairs[i] for i in indices]
                pair_budget = min(args.matches_per_pair, frame_budget//len(pairs))
                images = following if following is not None else prepare_frame(model, frame)
                following = None
                links = {}
                if args.motion_init:
                    if number < len(frames):
                        following = prepare_frame(model, frames[number])
                        used = {i for pair in pairs for i in pair}
                        reverse_links.clear()
                        links = temporal_links(model, images, used, following, calibrations)
                        if number == len(frames) - 1:
                            for image in images:
                                link = links.get(image.index)
                                if link is not None:
                                    reverse_links[link.endpoint.index] = MotionLink(image, link.reverse, link.forward)
                    else:
                        links = reverse_links
                groups = defaultdict(list) if args.multi_view_fusion else None
                generated = FrameDepth(images,calibrations,args.depth_resolution) if args.generate_depth else None
                fallback = []
                for i, j in pairs:
                    first, second = images[i], images[j]
                    forward, reverse = model.pair(first.matcher_input, second.matcher_input)
                    if generated:
                        stride = args.depth_match_stride
                        limit = int(np.prod(generated.size))
                    else:
                        stride,limit = args.stride,pair_budget
                    uv,xy = reciprocal_matches(forward,reverse,args.confidence,args.cycle,stride,limit,
                                               mask_a=masks.get(first.index),mask_b=masks.get(second.index))
                    if generated:
                        generated.add_pair(first.index,second.index,uv,xy)
                        sparse = spread(len(uv),args.matches_per_pair)
                        fallback.append((first,second,uv[sparse],xy[sparse]))
                    else:
                        tracked += write_pair(out,first,second,uv,xy,duration,links,args,times,groups)
                        count += len(uv)
                if generated:
                    normals = np.empty((frame_budget,3),np.float32) if args.depth_normals else None
                    depth = generated.select(verifier,frame_budget,normals)
                    if depth_output is not None:
                        depth_output.measured(generated.views.values())
                    endpoints,moving = depth_endpoints(depth,images,links,args,times)
                    write_seeds(out,depth,min(.49,duration) if interval else duration,endpoints,normals)
                    tracked += moving
                    verified += len(depth)
                    remaining = frame_budget-len(depth)
                    if remaining:
                        fallback = list(generated.uncovered_matches(depth,fallback))
                        chosen = spread(sum(len(row[2]) for row in fallback),remaining)
                        offset = 0
                        for first,second,uv,xy in fallback:
                            ids = chosen[(chosen>=offset) & (chosen<offset+len(uv))]-offset
                            offset += len(uv)
                            if len(ids):
                                tracked += write_pair(out,first,second,uv[ids],xy[ids],duration,links,args,times,groups)
                                count += len(ids)
                    print(f"Generated depth frame {number}/{len(frames)}: {len(depth)} verified seeds, "
                          f"{count} fallback matches",flush=True)
                    count += len(depth)
                if groups is not None:
                    fused += write_fusion(out,groups,duration,times)
                total += count
                if not generated:
                    print(f"Dense frame {number}/{len(frames)}: {count} reciprocal matches", flush=True)
            finally:
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait=False)
            if not (subframe or from_raw is not None):
                if legacy_text_out:
                    if save_depth:
                        depth_output.persist_all()
                        depth_output.records(out, 0. if measured_depth else edge_relative)
                else:
                    from dense_archive import clone_dataset_metadata, encode_depth_block, load_dataset_header
                    from depth_output import depth_edge_mask

                    src_doc, _, _ = load_dataset_header(source, include_records=True)
                    gain_recs = list(fitted_colors.records()) if fitted_colors is not None else None
                    static_doc = clone_dataset_metadata(
                        src_doc, camera_gain_records=gain_recs, clear_depths=bool(save_depth)
                    )
                    emitted_lines = [
                        ln.strip() for ln in out.getvalue().splitlines() if ln.strip() and not ln.lstrip().startswith("#")
                    ]
                    prior_records = list(src_doc.get("records", []))
                    static_doc["records"] = prior_records + emitted_lines
                    inline_blobs = []
                    if save_depth and depth_output is not None:
                        if output.suffix.lower() == ".bin":
                            rel_off = 0
                            dblocks = []
                            eff_edge = 0.0 if measured_depth else edge_relative
                            for vi in sorted(depth_output.views):
                                arr = np.asarray(depth_output.mapped(vi), dtype=np.float32)
                                if eff_edge:
                                    arr = arr.copy()
                                    arr[depth_edge_mask(arr, eff_edge)] = 0.0
                                if not arr.any():
                                    continue
                                dblob, dw, dh = encode_depth_block(arr)
                                inline_blobs.append(dblob)
                                dblocks.append([int(vi), "", int(rel_off), len(dblob), int(dw), int(dh)])
                                rel_off += len(dblob)
                            if not dblocks:
                                raise ValueError("No depth pixels survived calibration, masks and filtering")
                            static_doc["depth_blocks"] = dblocks
                        else:
                            depth_output.persist_all()
                            depth_buf = io.StringIO()
                            depth_output.records(depth_buf, 0. if measured_depth else edge_relative)
                            d_re = re.compile(r'^\s*depth\s+(\d+)\s+"((?:[^"\\]|\\.)*)"')
                            for dline in depth_buf.getvalue().splitlines():
                                dm = d_re.match(dline)
                                if dm:
                                    static_doc["views"][int(dm.group(1))]["depth"] = re.sub(r"\\(.)", r"\1", dm.group(2))
                    pending_txt.close()
                    if inline_blobs:
                        hdr_bytes = json.dumps(static_doc, indent=2, ensure_ascii=False).encode("utf-8") + b"\n\x00"
                        with pending.open("wb") as bin_out:
                            bin_out.write(hdr_bytes)
                            for b in inline_blobs:
                                bin_out.write(b)
                    else:
                        pending.write_text(json.dumps(static_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if raw_writer is not None:
                if raw_only and total == 0:
                    raise ValueError("Dense reconstruction produced no points")
                if save_depth and depth_output is not None:
                    raw_writer.write_depths(depth_output, edge_relative, max_dimension=getattr(args,"depth_resolution",504))
                gain_recs = list(fitted_colors.records()) if fitted_colors is not None else None
                external_depth_records = raw_writer.finish(camera_gain_records=gain_recs, overwrite=True)
                external_depth_name = raw_writer.output.name
                if raw_only:
                    print(f"Dense reconstruction: {total} points saved to {raw_writer.output}", flush=True)
                    return total,0,0,0
                raw_writer = None
            if pending_owner is not None:
                commit_owner(pending_owner[0], pending_owner[1], None)
                pending_owner = None
            if subframe or from_raw is not None:
                stage_label = "Frame screen-space merge complete" if init_settings.matching == "screen" else "Frame voxelization complete"
                print(f"Init: {stage_label} (KNN pre-refinement: {knn_after_seconds:.2f} s, {corrected_pre} updated); preparing trajectory merge...", flush=True)
                # Release UFM/TRT engines from VRAM before CUDA occupancy voting.
                model_size = list(model.size) if model is not None else [0, 0]
                model_resize = getattr(model, "resize", "area") if (model is not None and args.method == "ufm") else None
                model = None
                try:
                    import gc, torch
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                started = time.perf_counter()
                voxel = owner_voxel if owner_voxel is not None else estimate_voxel(owner_frames)
                temporal_owners = 0
                if motion_mode == "temporal-knn":
                    persist = owner_frames.write if owner_frames.directory is not None else None
                    temporal_owners = report_stage("Estimating temporal velocities", infer_temporal_velocity, owner_frames,voxel,persist)
                knn = bool(getattr(args,"knn_after",True))
                step = interval*args.frame_step
                empty_evidence = None
                occupancy_audit = dict(tested=0,confirmed_empty=0,seconds=0.)
                occupancy_timeline = None
                occupancy_vote = None
                if occupancy_retirement:
                    from collections import OrderedDict
                    from occupancy_visibility import OccupancyTimeline, observed_empty_prepared, prepare_depth_group
                    depth_cache = OrderedDict()
                    depth_cache_max = 64
                    depth_prefetch_pool = (
                        ThreadPoolExecutor(max_workers=2)
                        if (from_raw is not None and saved_depth_blocks) else None
                    )
                    depth_prefetch = {}
                    def _load_saved_depth_cpu(gidx):
                        from dense_archive import read_dense_depth_group
                        grp = [index for index, _ in frames[gidx] if index in saved_depth_blocks]
                        if len(grp) < 2:
                            return None, None
                        return grp, read_dense_depth_group(saved_depth_blocks, grp)
                    def _schedule_depth_prefetch(gidx):
                        if (depth_prefetch_pool is not None and gidx < len(frames)
                                and gidx not in depth_cache and gidx not in depth_prefetch):
                            depth_prefetch[gidx] = depth_prefetch_pool.submit(_load_saved_depth_cpu, gidx)
                    def empty_evidence(group_index,xyz,velocity,stamp):
                        began = time.perf_counter()
                        occupancy_audit["tested"] += len(xyz)
                        if not len(xyz):
                            occupancy_audit["seconds"] += time.perf_counter()-began
                            return np.zeros(len(xyz),bool)
                        if group_index in depth_cache:
                            prepared = depth_cache[group_index]
                            depth_cache.move_to_end(group_index)
                        else:
                            prepared = None
                            if from_raw is not None:
                                if saved_depth_blocks and group_index < len(frames):
                                    fut = depth_prefetch.pop(group_index, None)
                                    group, depth = fut.result() if fut is not None else _load_saved_depth_cpu(group_index)
                                    if depth is not None:
                                        h_d, w_d = depth.shape[1], depth.shape[2]
                                        camera = np.asarray([calibrations[index] for index in group], np.float64)
                                        sx, sy = w_d / solver_size[0], h_d / solver_size[1]
                                        intrinsics = np.repeat(np.eye(3, dtype=np.float64)[None], len(group), axis=0)
                                        intrinsics[:, 0, 0] = camera[:, 0] * sx
                                        intrinsics[:, 1, 1] = camera[:, 1] * sy
                                        intrinsics[:, 0, 2] = camera[:, 2] * sx
                                        intrinsics[:, 1, 2] = camera[:, 3] * sy
                                        poses = camera[:, 4:].reshape(-1, 3, 4)
                                        offsets = np.asarray([times[index] - stamp for index in group], np.float64)
                                        prepared = prepare_depth_group(depth, poses, intrinsics, offsets)
                                elif group_index in raw_depths and group_index < len(frames):
                                    depth, scale = raw_depths[group_index]
                                    group = [index for index, _ in frames[group_index]]
                                    if len(group) >= 2:
                                        camera = np.asarray([calibrations[index] for index in group], np.float64)
                                        intrinsics = np.repeat(np.eye(3, dtype=np.float64)[None], len(group), axis=0)
                                        intrinsics[:, 0, 0] = camera[:, 0] * scale
                                        intrinsics[:, 1, 1] = camera[:, 1] * scale
                                        intrinsics[:, 0, 2] = camera[:, 2] * scale
                                        intrinsics[:, 1, 2] = camera[:, 3] * scale
                                        poses = camera[:, 4:].reshape(-1, 3, 4)
                                        offsets = np.asarray([times[index] - stamp for index in group], np.float64)
                                        prepared = prepare_depth_group(depth, poses, intrinsics, offsets)
                            else:
                                group = [index for index,_ in frames[group_index] if index in depth_output.views]
                                if len(group) >= 2:
                                    depth = np.stack([np.asarray(depth_output.mapped(index)) for index in group])
                                    camera = np.asarray([calibrations[index] for index in group],np.float64)
                                    intrinsics = np.repeat(np.eye(3,dtype=np.float64)[None],len(group),axis=0)
                                    intrinsics[:,0,0],intrinsics[:,1,1],intrinsics[:,0,2],intrinsics[:,1,2] = camera[:,:4].T
                                    poses = camera[:,4:].reshape(-1,3,4)
                                    offsets = np.asarray([times[index]-stamp for index in group],np.float64)
                                    prepared = prepare_depth_group(depth,poses,intrinsics,offsets)
                            depth_cache[group_index] = prepared
                            while len(depth_cache) > depth_cache_max:
                                depth_cache.popitem(last=False)
                        _schedule_depth_prefetch(group_index + 1)
                        _schedule_depth_prefetch(group_index + 2)
                        if prepared is None:
                            occupancy_audit["seconds"] += time.perf_counter()-began
                            return np.zeros(len(xyz),bool)
                        clearance_scale = min(1., float(args.dynamic_voxel_scale), float(args.static_voxel_scale)) if motion_mode != "static" else 1.
                        votes = observed_empty_prepared(xyz,velocity,prepared,voxel,
                            minimum_cameras=init_settings.empty_votes, relative=init_settings.empty_relative,
                            clearance_voxels=init_settings.empty_voxels*clearance_scale, edge_relative=init_settings.empty_edge)
                        occupancy_audit["confirmed_empty"] += int(votes.sum())
                        occupancy_audit["seconds"] += time.perf_counter()-began
                        return votes
                    if init_settings.matching == "screen":
                        occupancy_vote = empty_evidence
                    else:
                        occ_voxel = voxel * min(1., float(args.static_voxel_scale), float(args.dynamic_voxel_scale)) if motion_mode != "static" else voxel
                        occupancy_timeline = report_stage("Preparing occupancy timeline", OccupancyTimeline, owner_frames,occ_voxel,step,empty_evidence)
                        occupancy_audit["static_voxels"] = len(occupancy_timeline.keys)
                        occupancy_vote = empty_evidence
                        empty_evidence = occupancy_timeline
                if init_settings.matching == "screen":
                    from screen_merge import screen_temporal_merge
                    cloud = report_stage(
                        "Merging trajectories (screen-space)",
                        screen_temporal_merge,
                        owner_frames, _group_cameras, solver_size, step, empty_evidence,
                        merge_stride=screen_merge_stride or 1,
                        pixel_motion_threshold=init_settings.pixel_motion_threshold,
                        depth_rel=init_settings.empty_relative,
                        color_tol=init_settings.color_tolerance,
                        min_moving_frames=init_settings.min_moving_frames,
                        position_only=(motion_mode == "static"),
                        z_med=screen_z_med,
                    )
                    if preview is not None:
                        preview.capture_all(4,"Temporal run merge",cloud)
                    merge_seconds = time.perf_counter()-started
                    print(f"Merged {len(cloud.xyz)} trajectories in {merge_seconds:.2f} s "
                          f"(occupancy: {occupancy_audit['seconds']:.2f} s)", flush=True)
                    verified = fused = corrected_pre
                    merged = len(cloud.xyz)
                    moving_before_limit = int(np.any(cloud.velocity != 0, axis=1).sum())
                elif owner_frames.directory is not None:
                    if preview is not None:
                        raise ValueError("Stage preview needs owner frames in memory; raise --trajectory-memory-mib")
                    estimate_seconds = time.perf_counter()-started
                    # Studio merges clip-long static runs before choosing the
                    # training population. Keep a bounded surplus so that
                    # static collapse cannot leave the model below its cap.
                    merge_limit = max(2*limit,limit+250000) if occupancy_retirement and limit else limit
                    cloud,merged,moving_before_limit,verified,fused,merge_seconds,_ = report_stage("Merging trajectories and selecting seeds", merge_spooled,
                        owner_frames,voxel,step,merge_limit,False,empty_evidence,
                        args.dynamic_voxel_scale,args.static_voxel_scale,motion_mode == "static",init_settings)
                    verified = fused = corrected_pre
                    merge_seconds += estimate_seconds
                else:
                    cloud = report_stage("Merging trajectories", merge, owner_frames,voxel,step,empty_evidence,
                                  args.dynamic_voxel_scale,args.static_voxel_scale,motion_mode == "static",init_settings)
                    if preview is not None:
                        preview.capture_all(4,"Temporal run merge",cloud)
                    merge_seconds = time.perf_counter()-started
                    print(f"Merged {len(cloud.xyz)} trajectories in {merge_seconds:.2f} s "
                          f"(occupancy: {occupancy_audit['seconds']:.2f} s)", flush=True)
                    verified = fused = corrected_pre
                    if preview is not None:
                        preview.capture_all(5,"Dynamic-only KNN-after",cloud)
                    print(f"KNN-pre: {knn_after_seconds:.2f} s ({corrected_pre} updated)", flush=True)
                    merged = len(cloud.xyz)
                    moving_before_limit = int((np.linalg.norm(cloud.velocity*step,axis=1) >= .4*voxel).sum()
                                              if occupancy_retirement else np.any(cloud.velocity != 0,axis=1).sum())
                    if not occupancy_retirement:
                        cloud = limit_trajectories(cloud,limit)
                if occupancy_timeline is not None:
                    occupancy_audit["backdated_static"] = occupancy_timeline.backdated
                started = time.perf_counter()
                static_merge_seconds = 0.
                static_merge_audit = None
                backbone_seconds = 0.
                backbone_audit = None
                if occupancy_retirement:
                    from static_merge import merge_clip_static
                    static_started = time.perf_counter()
                    if init_settings.static_merge:
                        cloud,static_merge_audit = report_stage("Merging static tracks", merge_clip_static,
                            cloud,owner_frames.stamps,voxel,occupancy_vote,
                            static_voxel_scale=args.static_voxel_scale if motion_mode != "static" else 1.,
                            tolerance=init_settings.static_color_tolerance, radius_multiplier=init_settings.static_radius)
                    if preview is not None:
                        preview.capture_all(6,"Clip-long static merge",cloud)
                    static_merge_seconds = time.perf_counter()-static_started
                    if stationary_backbone and from_raw is None:
                        from stationary_backbone import candidates,validate,attach
                        backbone_started = time.perf_counter()
                        xyz,rgb = candidates(owner_frames,voxel*args.static_voxel_scale)
                        sampled = np.unique(np.rint(np.linspace(
                            0,len(frames)-1,min(11,len(frames)))).astype(int))
                        def observations():
                            from concurrent.futures import ThreadPoolExecutor
                            with ThreadPoolExecutor(max_workers=8) as pool:
                                for group_index in sampled:
                                    group = [(index,path) for index,path in frames[int(group_index)]
                                             if index in depth_output.views]
                                    depth = [np.asarray(depth_output.mapped(index)) for index,_ in group]
                                    images = list(pool.map(read_rgb, (path for _,path in group)))
                                    if subframe.camera_colors is not None:
                                        images = subframe.camera_colors.corrected(group,images)
                                    cameras = [np.asarray(calibrations[index],np.float32)
                                               for index,_ in group]
                                    yield depth,images,cameras
                        accepted,backbone_audit = validate(xyz,rgb,observations(),len(sampled))
                        cloud,attachment = attach(cloud,xyz[accepted],rgb[accepted],
                                                  owner_frames.stamps,limit,voxel)
                        if preview is not None:
                            preview.capture_all(7,"Validated backbone and seed budget",cloud)
                        backbone_audit.update(attachment)
                        backbone_seconds = time.perf_counter()-backbone_started
                    else:
                        cloud = limit_trajectories(cloud,limit,step,voxel)
                scale_seconds = 0.
                scales = None
                if occupancy_retirement:
                    from spatial_scales import frame_scales
                    scale_started = time.perf_counter()
                    scales = report_stage("Calculating point scales", frame_scales, cloud,owner_frames.stamps, voxel)
                    scale_seconds = time.perf_counter()-scale_started
                write_started = time.perf_counter()
                print(f"Init: Writing {len(cloud.xyz)} trajectories...", flush=True)
                from dense_archive import (
                    clone_dataset_metadata,
                    encode_depth_block,
                    encode_trajectory_block,
                    load_dataset_header,
                )
                from depth_output import depth_edge_mask
                model_velocity = cloud.velocity
                if occupancy_retirement and motion_mode != "static":
                    frame_velocity = (model_velocity*step).astype(np.float32)
                    model_velocity = (frame_velocity * np.float32(1/(3*step))) * 3
                xyz_f32 = np.ascontiguousarray(cloud.xyz, np.float32)
                rgb_arr = cloud.rgb
                time_f32 = np.ascontiguousarray(cloud.time, np.float32)
                dur_f32 = np.ascontiguousarray(cloud.duration, np.float32)
                vel_f32 = np.ascontiguousarray(model_velocity, np.float32)
                scales_f32 = None if scales is None else np.ascontiguousarray(scales, np.float32)
                traj_chunk = 524_288
                if len(xyz_f32) > traj_chunk:
                    slices = [(s, min(len(xyz_f32), s + traj_chunk)) for s in range(0, len(xyz_f32), traj_chunk)]
                    def _enc_slice(bounds):
                        s, e = bounds
                        return encode_trajectory_block(
                            xyz_f32[s:e], rgb_arr[s:e], time_f32[s:e], dur_f32[s:e], vel_f32[s:e],
                            None if scales_f32 is None else scales_f32[s:e],
                        )
                    with ThreadPoolExecutor(max_workers=min(len(slices), os.cpu_count() or 4, 8)) as enc_pool:
                        traj_blocks_encoded = list(enc_pool.map(_enc_slice, slices))
                else:
                    traj_blocks_encoded = [encode_trajectory_block(xyz_f32, rgb_arr, time_f32, dur_f32, vel_f32, scales_f32)]
                inline_depth_blobs = []
                inline_depth_meta = []
                inline_rel_off = 0
                if save_depth and external_depth_records is None and not saved_depth_blocks and depth_output is not None:
                    for view_idx in sorted(depth_output.views):
                        arr = np.asarray(depth_output.mapped(view_idx), dtype=np.float32)
                        if edge_relative:
                            arr = arr.copy()
                            arr[depth_edge_mask(arr, edge_relative)] = 0.0
                        if not arr.any():
                            continue
                        dblob, dw, dh = encode_depth_block(arr)
                        inline_depth_blobs.append(dblob)
                        inline_depth_meta.append((view_idx, inline_rel_off, len(dblob), dw, dh))
                        inline_rel_off += len(dblob)
                traj_rel_off = inline_rel_off
                total = len(cloud.xyz)
                tracked = int((np.linalg.norm(cloud.velocity*step,axis=1) >= .4*voxel).sum()
                              if occupancy_retirement else (cloud.velocity != 0).any(axis=1).sum())
                if subframe is not None:
                    spans_ms = [1000*subframe.clip_seconds*np.ptp([times[index] for index,_ in group])
                                for group in frames]
                    audit = dict(exposure_groups=len(owner_frames), spatial_neighbors=neighbors,
                                 matcher=args.method, solver_grid=model_size,
                                 confidence_threshold=args.confidence, solver_grid_stride=args.stride,
                                 match_image_space="original" if subframe.source_lenses is not None else "rectified",
                                 owner_projection=subframe.owner_projection,
                                 owned_pixels=subframe.owned_pixels, raster_pixels=subframe.raster_pixels,
                                 depth_edge_relative=subframe.depth_edge_relative,
                                 depth_edge_observations_rejected=subframe.depth_edge_observations_rejected,
                                 cross_view_filter=subframe.cross_view_filter,
                                 verify_depth_color=subframe.verify_depth_color,
                                 verification_depth_rejected=subframe.rejected_depth,
                                 verification_color_rejected=subframe.rejected_color,
                                 verification_ray_recovered=subframe.ray_fallback_recovered,
                                 camera_colors=subframe.camera_colors.audit() if subframe.camera_colors else None,
                                 color_calibration_seconds=color_seconds,
                                 cross_view_observations_rejected=subframe.cross_view_observations_rejected,
                                 median_group_span_ms=float(np.median(spans_ms)), max_group_span_ms=float(max(spans_ms)),
                                 spatial_pairs=subframe.matched_pairs, reused_spatial_pairs=subframe.reused_pairs,
                                 candidate_budget=args.max_matches,visible_before_budget=subframe.visible_before_budget,
                                 seed_selection=subframe.seed_selection,
                                 single_view_before_budget=subframe.single_view_before_budget,
                                 single_view_retained_before_batch_merge=subframe.single_view_retained,
                                 visible_tracks=owner_frames.points,
                                 trajectory_storage="disk" if owner_frames.directory is not None else "memory",
                                 merged_trajectories=merged,moving_before_limit=moving_before_limit,
                                 trajectories=total,moving_trajectories=tracked,
                                 exposure_selection=selection, subframe_motion=motion_mode, max_exposure_gap_ms=exposure_gap, temporal_knn_owners=temporal_owners,
                                 knn_after=bool(getattr(args,"knn_after",True)),
                                 occupancy_retirement=occupancy_retirement,
                                 occupancy_votes=occupancy_audit,
                                 static_merge=static_merge_audit, initialization_settings=vars(init_settings),
                                 stationary_backbone=backbone_audit,
                                 occupancy_voxel_size=owner_voxel,
                                 voxel_multiplier=voxel_multiplier,
                                 dynamic_voxel_scale=args.dynamic_voxel_scale,
                                 static_voxel_scale=args.static_voxel_scale,
                                 point_exposure_times=subframe.track_exposure,
                                 matcher_backend="tensorrt" if getattr(args,"ufm_trt_cache",None) else "torch",
                                 ufm_resize=model_resize,
                                 corrected_owners=verified,attached_velocities=fused,
                                 stage_seconds=dict(model_load=model_seconds,matching_and_6dof=matching_seconds,
                                                    flow_and_pack_gpu=subframe.mapping_seconds,
                                                    triangulation_gpu=subframe.solver_seconds,
                                                    owner_raster_and_transfer=subframe.owner_seconds,
                                                    owner_voxel_aggregation=owner_aggregation_seconds,
                                                    owner_storage=owner_store_seconds,
                                                    trajectory_merge=merge_seconds,knn_after=knn_after_seconds,
                                                    static_merge=static_merge_seconds,
                                                    stationary_backbone=backbone_seconds,
                                                    spatial_scales=scale_seconds,
                                                    write_trajectories=time.perf_counter()-write_started))
                else:
                    audit = dict(exposure_groups=len(owner_frames), from_dense=str(from_raw),
                                 visible_tracks=owner_frames.points, merged_trajectories=merged,
                                 trajectories=total, moving_trajectories=tracked,
                                 occupancy_voxel_size=owner_voxel, voxel_multiplier=voxel_multiplier,
                                 dynamic_voxel_scale=args.dynamic_voxel_scale,
                                 static_voxel_scale=args.static_voxel_scale,
                                 static_merge=static_merge_audit, initialization_settings=vars(init_settings),
                                 stage_seconds=dict(owner_voxel_aggregation=owner_aggregation_seconds,
                                                    trajectory_merge=merge_seconds, knn_after=knn_after_seconds,
                                                    static_merge=static_merge_seconds, spatial_scales=scale_seconds,
                                                    write_trajectories=time.perf_counter()-write_started))
                src_doc, _, _ = load_dataset_header(source, include_records=False)
                gain_lines = (
                    list(fitted_colors.records())
                    if fitted_colors is not None
                    else list(saved_camera_gains)
                )
                init_doc = clone_dataset_metadata(src_doc, camera_gain_records=gain_lines, clear_depths=True)
                init_doc["blitz_6dof"] = audit
                dblocks = []
                if external_depth_records:
                    for vi, abs_off, dsz, dw, dh in external_depth_records:
                        dblocks.append([int(vi), external_depth_name, int(abs_off), int(dsz), int(dw), int(dh)])
                elif saved_depth_blocks:
                    for vi in sorted(saved_depth_blocks):
                        arch_p, abs_off, dsz, dw, dh = saved_depth_blocks[vi]
                        rel_arch = os.path.relpath(arch_p, output.parent).replace("\\", "/")
                        dblocks.append([int(vi), rel_arch, int(abs_off), int(dsz), int(dw), int(dh)])
                for vi, rel_off, dsz, dw, dh in inline_depth_meta:
                    dblocks.append([int(vi), "", int(rel_off), int(dsz), int(dw), int(dh)])
                if dblocks:
                    init_doc["depth_blocks"] = dblocks
                if total > 0:
                    tb_meta = []
                    tb_off = int(traj_rel_off)
                    for tblob, st_c, mv_c in traj_blocks_encoded:
                        if tblob:
                            tb_meta.append([int(st_c), int(mv_c), tb_off, len(tblob)])
                            tb_off += len(tblob)
                    init_doc["trajectory_blocks"] = tb_meta
                init_header_bytes = json.dumps(init_doc, indent=2, ensure_ascii=False).encode("utf-8") + b"\n\x00"
                pending_txt.close()
                with pending.open("wb") as bin_out:
                    bin_out.write(init_header_bytes)
                    for dblob in inline_depth_blobs:
                        bin_out.write(dblob)
                    if total > 0:
                        for tblob, _, _ in traj_blocks_encoded:
                            if tblob:
                                bin_out.write(tblob)
        if total == 0:
            raise ValueError("No verified depth seeds" if measured_depth else "No reciprocal matches survived confidence and cycle checks")
        if overwrite:
            for attempt in range(20):
                try:
                    os.replace(pending, output)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.15)
        else:
            os.link(pending, output)
        published = True
        stale_knn = output.with_name("init.knn.bin")
        if stale_knn != output and stale_knn.is_file():
            stale_knn.unlink(missing_ok=True)
    finally:
        if depth_prefetch_pool is not None:
            depth_prefetch_pool.shutdown(wait=False)
        if raw_writer is not None:
            raw_writer.discard()
        if depth_output is not None and (depth_output.internal or not published):
            depth_output.discard()
        if verifier:
            verifier.close()
        if owner_frames is not None:
            owner_frames.close()
        if pending is not None:
            pending.unlink(missing_ok=True)
    return total, tracked, fused, verified


def parse_capture_fps(value):
    return value if value == "auto" else float(value)


def manifest_capture_fps(dataset):
    from dense_archive import load_dataset_header

    doc, _, _ = load_dataset_header(dataset, include_records=False)
    fps = doc.get("capture_fps")
    if fps is not None:
        return float(fps)
    raise ValueError("No capture FPS in the manifest. Prepare with --capture-clock 1 or supply FPS explicitly.")


def discover_ufm_trt_cache(ufm_weights):
    candidates = []
    env_cache = os.environ.get("BLITZ_UFM_TRT_CACHE")
    if env_cache:
        candidates.append(Path(env_cache))
    if ufm_weights:
        weights_dir = Path(ufm_weights)
        candidates.extend([
            weights_dir / "trt-cache",
            weights_dir.parent / "ufm-trt-cache",
            weights_dir.parent / "trt-cache",
        ])
    else:
        appdata = os.environ.get("BLITZ_APPDATA") or (
            str(Path(os.environ["LOCALAPPDATA"]) / "Blitz") if os.environ.get("LOCALAPPDATA") else None
        )
        if appdata:
            candidates.append(Path(appdata) / "trt-cache")
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.engine")):
            return candidate
    if os.environ.get("BLITZ_UFM_TRT_AUTO_BUILD", "1") != "0" and candidates:
        try:
            import importlib.util
            has_trt = (importlib.util.find_spec("tensorrt") is not None or
                       importlib.util.find_spec("tensorrt_bindings") is not None)
            if has_trt and importlib.util.find_spec("onnx") is not None:
                return candidates[-1]
        except Exception:
            pass
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("ufm", "roma", "depth"), default="ufm")
    parser.add_argument("--roma-setting", choices=("turbo", "fast", "base", "precise"), default="precise")
    parser.add_argument("--roma-refine", type=int, choices=(0, 1), default=0,
                        help="Refine UFM dense correspondences with RoMa v2 ConvNet refiners")
    parser.add_argument("--depth-cache", type=Path, help="Studio depth/refined directory")
    parser.add_argument("--save-depth", type=int, choices=(0,1), default=None,
                        help="Save per-view filtered depth maps beside the output manifest (default 1 for timed)")
    parser.add_argument("--depth-normals", type=int, choices=(0,1), default=0,
                        help="Attach verified depth-normal orientations to the seed records")
    parser.add_argument("--depth-backend", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--generate-depth", type=int, choices=(0,1), default=0,
                        help="Build in-memory verified depth with UFM or RoMa and use stereo fallback in gaps")
    parser.add_argument("--depth-resolution", type=int, default=504, help="Maximum generated depth-grid dimension")
    parser.add_argument("--depth-match-stride", type=int, default=2, help="Match stride when building the depth grid")
    parser.add_argument("--depth-first-frame", type=int, default=0, help="Cache frame for the first synchronized group")
    parser.add_argument("--preset", choices=("560", "980"), default="560")
    parser.add_argument("--ufm-weights", help="Local UFM checkpoint directory")
    parser.add_argument("--ufm-trt-cache", type=Path, help="Use cached UFM TensorRT engines for timed reconstruction")
    parser.add_argument("--ufm-trt-resize", choices=("area","antialias"),
                        help="Choose UFM TensorRT input resizing (default antialias)")
    parser.add_argument("--native-refine", type=int, choices=(0,1),
                        help="CUDA UFM flow refinement (default on for bundled 6DoF)")
    parser.add_argument("--feature-cache-mib", type=int, default=512,
                        help="Maximum GPU memory for dense image feature reuse; zero disables it")
    parser.add_argument("--subframe-fps", type=parse_capture_fps,
                        help="Use same-exposure CUDA 6DoF. Set FPS or use auto for a measured capture manifest")
    parser.add_argument("--spatial-neighbors", type=int, choices=range(8), metavar="0-7",
                        help="6DoF UFM neighbors (default 3 for wide rigs, 0 for exhaustive)")
    parser.add_argument("--exposure-selection", choices=("nearest","frame-index"),
                        help="Choose nearby times or corresponding source frames (frame-index for timed capture)")
    parser.add_argument("--max-exposure-groups", type=int, default=0, help="Evenly sample this many exposure groups")
    parser.add_argument("--max-exposure-gap-ms", type=float, default=0.,
                        help="Use only camera pairs within this exposure span for position-only modes")
    parser.add_argument("--subframe-motion", choices=("6dof","static","temporal-knn"), default="6dof",
                        help="Triplet motion fits, static positions, or static positions with cross-frame KNN velocity")
    parser.add_argument("--temporal-window", type=int, choices=(1, 2), default=1,
                        help="Consecutive frames solved jointly in 6DoF (2 = t and t+1 together for <=4 cameras)")
    parser.add_argument("--knn-after", type=int, choices=(0,1), default=None,
                        help="Owner-verified velocity correction after 6DoF trajectory merge (default on)")
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--stride", type=int,
                        help="Correspondence sampling stride (default 1 for timed UFM; 8 otherwise)")
    parser.add_argument("--source-lenses", type=Path,
                        help="JSON mapping prepared views to original frames and Brown lens calibration")
    parser.add_argument("--owner-projection", choices=("measured","projected"), default=None,
                        help="Rasterize measured correspondences or reproject fitted motion into every view (default projected for timed)")
    parser.add_argument("--depth-edge-relative", type=float,
                        help="Relative depth-edge threshold for timed owners and new depth maps (default 0; 0.04 enables the Studio threshold)")
    parser.add_argument("--calibrate-colors", type=int, choices=(0,1), default=None,
                        help="Fit camera RGB gains from geometry-confirmed tracks before timed reconstruction (default 1 for timed)")
    parser.add_argument("--verify-depth-color", type=int, choices=(0,1,2), default=None,
                        help="Verify timed depth and RGB (0 off, 1 measured depth [default for timed], 2 with missing-depth ray recovery)")
    parser.add_argument("--cross-view-filter", type=int, choices=(0,1), default=0,
                        help="Reject timed owner observations contradicted by smooth depth in two other cameras")
    parser.add_argument("--occupancy-retirement", type=int, choices=(0,1), default=None,
                        help="Retire unmatched trajectory runs only after two measured empty-space votes (default 1 for timed)")
    parser.add_argument("--stationary-backbone", type=int, choices=(0,1), default=0,
                        help="Validate stationary background in two cameras across distributed frames")
    parser.add_argument("--matches-per-pair", type=int, default=512)
    parser.add_argument("--max-matches", type=int, default=None,
                        help="Visible observation budget before merging timed trajectories; 0 = unlimited (default for timed UFM/RoMa)")
    parser.add_argument("--seed-selection", choices=("support","uniform"), default="support",
                        help="Budget timed UFM points by visible camera support and residual within spatial intervals")
    parser.add_argument("--trajectory-memory-mib", type=int, default=4096,
                        help="Owner cache threshold for capped timed reconstruction; 0 spills immediately")
    parser.add_argument("--stage-preview", type=Path,
                        help="Write labeled diagnostic point images at each reconstruction merge stage")
    parser.add_argument("--dense-output", "--raw-owners-manifest", dest="dense_output", type=Path,
                        help="Save compact single-file dense reconstruction (depth + per-frame points)")
    parser.add_argument("--dense-only", "--raw-owners-only", dest="dense_only", type=int, choices=(0,1), default=0,
                        help="Stop after saving the dense reconstruction file without building init trajectories")
    parser.add_argument("--mask-edits", type=Path, default=None,
                        help="Optional Blitz mask folder (FNV-1a PNGs) to exclude background from dense matching, depth, and init")
    parser.add_argument("--from-dense", "--from-raw-owners", dest="from_dense", type=Path,
                        help="Rebuild init trajectories directly from a saved dense.bin file (skips matcher)")
    parser.add_argument("--overwrite", type=int, choices=(0,1), default=0,
                        help="Atomically replace the output manifest if it already exists")
    parser.add_argument("--voxel-multiplier", type=float, default=1.0,
                        help="Scale factor on the scene-calibrated base voxel size (span/256)")
    parser.add_argument("--dynamic-voxel-scale", type=float, default=1.0,
                        help="Moving-owner grid scale relative to the estimated voxel")
    parser.add_argument("--init-settings", default="{}", help="JSON matching, static merge and occupancy settings")
    parser.add_argument("--static-voxel-scale", type=float, default=5.0,
                        help="Static-owner grid scale relative to the estimated voxel")
    parser.add_argument("--max-trajectories", type=int, default=0,
                        help="Optional output limit after motion estimation and temporal merge")
    parser.add_argument("--motion-init", type=int, choices=(0,1), default=0,
                        help="Initialize seed velocity from reciprocal temporal tracks")
    parser.add_argument("--multi-view-fusion", type=int, choices=(0,1), default=0,
                        help="Fuse stereo matches that share an anchor pixel")
    parser.add_argument("--confidence", type=float, help="Match cutoff (0.05 for 6DoF, 0.5 otherwise)")
    parser.add_argument("--cycle", type=float, default=1.5)
    parser.add_argument("--filter-cloud", type=Path, help="Reapply filters to cached triangulated tracks")
    args = parser.parse_args()
    replay = None
    if args.filter_cloud:
        from dense_archive import SavedTracks
        if args.filter_cloud.resolve() == args.output.resolve():
            parser.error("Save the filtered cloud separately from the original")
        try:
            from dense_archive import load_dataset_header
            if not load_dataset_header(args.filter_cloud)[0].get("filter_batches"):
                from cloud_filters import filter_archived_edges
                filter_archived_edges(args.filter_cloud, args.output, args.depth_edge_relative or 0.)
                return
            replay = SavedTracks(args.filter_cloud)
            for key in FILTER_CAPTURE_OPTIONS:
                setattr(args, key, replay.settings[key])
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        args.dataset = args.filter_cloud
        args.dense_only = 1
        args.dense_output = args.output
        args.overwrite = 1
        args.calibrate_colors = 0

    timed = args.subframe_fps is not None or args.from_dense is not None
    if args.exposure_selection is None:
        args.exposure_selection = "frame-index" if timed else "nearest"
    if args.subframe_fps == "auto":
        try:
            args.subframe_fps = manifest_capture_fps(args.dataset)
        except (OSError,ValueError) as error:
            parser.error(str(error))
    if args.stride is None:
        args.stride = 1 if timed else 8
    if args.max_matches is None:
        args.max_matches = 0 if timed else 300_000
    if args.owner_projection is None:
        args.owner_projection = "projected" if timed else "measured"
    if args.calibrate_colors is None:
        args.calibrate_colors = 1 if timed else 0
    if args.verify_depth_color is None:
        args.verify_depth_color = 1 if timed else 0
    if args.occupancy_retirement is None:
        args.occupancy_retirement = 1 if timed else 0
    if args.save_depth is None:
        args.save_depth = 1 if (args.subframe_fps is not None) else 0
    if min(args.frame_step, args.stride, args.matches_per_pair) < 1 or args.max_matches < 0:
        parser.error("Frame step, stride and pair budget must be positive; the observation budget must be nonnegative")
    if args.source_lenses is not None and not timed:
        parser.error("Original frame lens calibration requires timed UFM or RoMa")
    if args.owner_projection == "projected" and not timed:
        parser.error("Track reprojected ownership requires timed UFM or RoMa")
    if not args.max_matches and not timed:
        parser.error("An uncapped observation budget requires timed UFM or RoMa")
    if args.calibrate_colors and not timed:
        parser.error("Reconstruction color calibration requires timed UFM or RoMa")
    if args.verify_depth_color and not timed:
        parser.error("Depth and color verification requires timed UFM or RoMa")
    if args.cross_view_filter and not timed:
        parser.error("Cross-view depth filtering requires timed UFM or RoMa")
    if args.occupancy_retirement and not timed:
        parser.error("Occupancy retirement requires timed UFM or RoMa")
    if args.depth_edge_relative is not None:
        if not math.isfinite(args.depth_edge_relative) or args.depth_edge_relative < 0:
            parser.error("The relative depth-edge threshold must be finite and nonnegative")
        if not timed and not (args.generate_depth and args.save_depth):
            parser.error("The relative depth-edge threshold applies to timed reconstruction or new depth map export")
    if args.trajectory_memory_mib < 0:
        parser.error("Trajectory memory threshold must be nonnegative")
    if args.stage_preview is not None and (not timed or args.stage_preview.exists()):
        parser.error("--stage-preview needs timed reconstruction and a new output directory")
    if args.dense_only and (not args.subframe_fps or args.dense_output is None):
        parser.error("--dense-only needs timed reconstruction and --dense-output")
    if args.dense_output is not None and (
        args.dense_output.parent.resolve() != args.dataset.parent.resolve()):
        parser.error("Save dense reconstruction beside its source images")
    if any(not math.isfinite(value) or not .1 <= value <= 10.
           for value in (args.dynamic_voxel_scale,args.static_voxel_scale,args.voxel_multiplier)):
        parser.error("Voxel multiplier and dynamic/static voxel scales must be finite and between 0.1 and 10")
    if args.max_trajectories < 0 or (args.max_trajectories and not timed):
        parser.error("The trajectory limit requires timed reconstruction and a positive count")
    if args.confidence is None:
        args.confidence = .05 if timed else .5
    if not 0 <= args.confidence <= 1 or not math.isfinite(args.cycle) or args.cycle <= 0:
        parser.error("Confidence must be in [0, 1] and cycle error must be finite and positive")
    if args.generate_depth and (args.method == "depth" or args.depth_resolution < 8 or args.depth_match_stride < 1):
        parser.error("Depth generation needs UFM or RoMa, a positive match stride and a depth grid of at least 8 pixels")
    if args.save_depth and not (args.method == "depth" or args.generate_depth or args.subframe_fps or args.from_dense):
        parser.error("--save-depth requires timed reconstruction, --generate-depth or imported depth")
    if args.method == "depth" and (args.depth_cache is None or args.depth_first_frame < 0):
        parser.error("Depth import needs --depth-cache and a nonnegative first frame")
    if not 0 <= args.feature_cache_mib <= 8192:
        parser.error("Feature cache must be between 0 and 8192 MiB")
    if args.subframe_fps is not None and (
        not math.isfinite(args.subframe_fps) or args.subframe_fps <= 0 or args.method == "depth"
        or args.motion_init or args.multi_view_fusion or args.generate_depth or args.depth_normals
    ):
        parser.error("Subframe FPS requires UFM or RoMa and replaces cross-frame motion, fusion and depth modes")
    if args.spatial_neighbors and not timed:
        parser.error("--spatial-neighbors requires --subframe-fps")
    if args.knn_after is not None and not timed:
        parser.error("--knn-after requires --subframe-fps")
    if args.max_exposure_groups < 0 or (not timed and
            (args.max_exposure_groups or args.exposure_selection != "nearest")):
        parser.error("Exposure selection and group sampling require --subframe-fps")
    if not math.isfinite(args.max_exposure_gap_ms) or args.max_exposure_gap_ms < 0:
        parser.error("Exposure span must be nonnegative and finite")
    if args.max_exposure_gap_ms and args.subframe_motion == "6dof":
        parser.error("--max-exposure-gap-ms requires static or temporal-knn motion")
    if args.subframe_motion != "6dof" and not timed:
        parser.error("--subframe-motion requires --subframe-fps")
    if args.knn_after and args.subframe_motion != "6dof":
        parser.error("KNN-after requires the 6DoF velocity baseline")
    if args.knn_after is None:
        args.knn_after = args.subframe_motion == "6dof"
    started = time.perf_counter()
    if args.native_refine is None:
        args.native_refine = bool(args.method == "ufm" and args.subframe_fps and
                                  Path(__file__).with_name("blitz_ufm_refine.dll").is_file())
    if args.native_refine and args.method != "ufm":
        parser.error("--native-refine requires the UFM matcher")
    auto_trt = False
    if (args.ufm_trt_cache is None and args.subframe_fps and
            args.native_refine and args.method == "ufm"):
        discovered = discover_ufm_trt_cache(args.ufm_weights)
        if discovered is not None:
            args.ufm_trt_cache = discovered
            auto_trt = True
    if args.ufm_trt_resize and not args.ufm_trt_cache:
        parser.error("--ufm-trt-resize requires --ufm-trt-cache")
    if args.ufm_trt_cache and (not args.subframe_fps or not args.native_refine):
        parser.error("--ufm-trt-cache requires timed UFM reconstruction with CUDA refinement")
    if args.ufm_trt_cache:
        def factory():
            from ufm_trt import UfmTensorRt

            model_ref = args.ufm_weights or ("infinity1096/UFM-Refine" + ("-980" if args.preset == "980" else ""))
            try:
                return UfmTensorRt(args.preset,model_ref,args.ufm_trt_cache,args.feature_cache_mib,
                                   args.ufm_trt_resize or "antialias")
            except (ImportError,OSError,RuntimeError,ValueError) as error:
                print(f"UFM TensorRT cache unavailable ({error}); falling back to PyTorch UFM", flush=True)
                args.ufm_trt_cache = None
                return Ufm(args.preset,args.ufm_weights,args.feature_cache_mib,bool(args.native_refine))
    elif args.method == "roma":
        factory = lambda: Roma(args.feature_cache_mib,timed=args.subframe_fps is not None,
                               setting=args.roma_setting)
    else:
        factory = lambda: Ufm(args.preset,args.ufm_weights,args.feature_cache_mib,bool(args.native_refine))
    if args.method == "ufm" and args.roma_refine:
        base_factory = factory
        factory = lambda: UfmRomaRefiner(base_factory(), args.feature_cache_mib)
    try:
        matches, tracked, fused, verified = run(args, (lambda: replay) if replay is not None else factory)
    except (ImportError, ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Dense reconstruction failed: {error}\n")
    if args.dense_only:
        print(f"Saved {matches} dense points in {time.perf_counter()-started:.2f} s")
        return
    if args.subframe_fps or args.from_dense:
        knn = (f"; KNN-after corrected {verified} owners and attached {fused} velocities"
               if args.knn_after else "")
        mode = {"6dof": "6DoF", "static": "position-only", "temporal-knn": "temporal KNN"}[args.subframe_motion]
        print(f"{matches} merged {mode} trajectories, {tracked} with motion{knn}, in {time.perf_counter()-started:.2f} s")
        return
    if args.method == "depth":
        print(f"{matches} depth seeds verified in {time.perf_counter() - started:.2f} s")
        return
    if args.generate_depth:
        print(f"{verified} verified depth seeds and {matches-verified} fallback matches; "
              f"{tracked} temporal tracks, {fused} multi-view groups, in {time.perf_counter() - started:.2f} s")
        return
    print(f"{matches} reciprocal stereo matches, {tracked} with temporal tracks, "
          f"{fused} multi-view groups, in {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()

