"""LoMa-B128 features and geometric verification in one COLMAP database worker."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import NamedTuple

import cv2
import numpy as np


class Features(NamedTuple):
    points: object
    position_features: object
    descriptor_features: object
    width: int
    height: int


class Loma:
    def __init__(self, count, weights, trt_cache=None):
        import torch
        from loma import LoMa,LoMaB128
        from loma.loma import amp_dtype,filter_matches,to_pixel_coords

        if not torch.cuda.is_available():
            raise RuntimeError("LoMa pose estimation needs CUDA")
        self.torch = torch
        self.filter = filter_matches
        self.pixel_coords = to_pixel_coords
        self.amp_dtype = amp_dtype
        self.count = count
        torch.set_num_threads(min(4,torch.get_num_threads()))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if weights:
            if not Path(weights).is_file():
                raise FileNotFoundError(
                    f"LoMa-B128 weights not found at '{weights}'.\n"
                    "Source: https://github.com/davnords/LoMa\n"
                    "License: MIT (LoMa) + Apache-2.0 (LightGlue)\n"
                    "Download command: python tools/download_models.py loma-b128"
                )
            from unittest.mock import patch
            orig_load_sd = torch.nn.Module.load_state_dict

            def _skip_empty_sd(mod, state_dict, *a, **kw):
                if isinstance(state_dict, dict) and not state_dict:
                    return torch.nn.modules.module._IncompatibleKeys([], [])
                return orig_load_sd(mod, state_dict, *a, **kw)

            # Avoid loading separate DaD/DeDoDe/DINOv2 checkpoints when the full LoMa
            # checkpoint is about to overwrite every parameter immediately after.
            with patch.object(torch.hub, "load_state_dict_from_url", lambda *a, **kw: {}), \
                 patch.object(torch.nn.Module, "load_state_dict", _skip_empty_sd):
                self.model = LoMa(LoMaB128(num_keypoints=count,compile=False,weights_url=None)).eval()
            self.model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True,mmap=True))
        else:
            try:
                self.model = LoMa(LoMaB128(num_keypoints=count,compile=False)).eval()
            except Exception as error:
                raise RuntimeError(
                    f"Unable to load LoMa-B128 weights ({error}).\n"
                    "Source: https://github.com/davnords/LoMa\n"
                    "License: MIT (LoMa) + Apache-2.0 (LightGlue)\n"
                    "Download command: python tools/download_models.py loma-b128"
                ) from error
        self.engine = None
        if trt_cache is not None:
            try:
                from trt_engine import TensorRt, engine_signature

                self.trt = TensorRt()
                digest = engine_signature(self.model.parameters())
                filename = f"loma-match-k{count}-d128-b1-fp16-{self.trt.tag}-{digest}.engine"
                self.engine = self.trt.engine(trt_cache/filename,("kpts0","kpts1","desc0","desc1"),("scores",))
                self.workspace = torch.empty(max(1,self.engine.workspace_bytes),device="cuda",dtype=torch.uint8)
                self.engine.set_workspace(self.workspace)
                print(f"LoMa cached TensorRT matcher ({count} keypoints)",flush=True)
            except (ImportError, OSError, RuntimeError) as error:
                self.engine = None
                print(f"LoMa TensorRT cache unavailable ({error}); using PyTorch",flush=True)
        if self.engine is None:
            self.model.cuda()
        else:
            self.model._detector.cuda()
            self.model._descriptor.cuda()
        free,_ = torch.cuda.mem_get_info()
        self.remaining = min(free//8,256*1024**2)

    def tensor(self, image, size):
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image,size,interpolation=cv2.INTER_LINEAR)
        return self.torch.from_numpy(image).cuda().permute(2,0,1).float().div_(255.)[None]

    def decode(self, path):
        image = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Cannot decode pose image {path}")
        rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        detector = self.model._detector
        dw = dh = detector.resize
        if detector.keep_aspect_ratio:
            ratio = detector.resize/max(width,height)
            dw,dh = (max(8,int(value*ratio//8)*8) for value in (width,height))
        det_rgb = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
        desc_rgb = cv2.resize(rgb, (784, 784), interpolation=cv2.INTER_LINEAR)
        return det_rgb, desc_rgb, width, height

    def extract(self, path, prepared=None):
        if prepared is None:
            det_rgb, desc_rgb, width, height = self.decode(path)
        elif isinstance(prepared, tuple):
            det_rgb, desc_rgb, width, height = prepared
        else:
            rgb = prepared
            height, width = rgb.shape[:2]
            detector = self.model._detector
            dw = dh = detector.resize
            if detector.keep_aspect_ratio:
                ratio = detector.resize/max(width,height)
                dw,dh = (max(8,int(value*ratio//8)*8) for value in (width,height))
            det_rgb = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
            desc_rgb = cv2.resize(rgb, (784, 784), interpolation=cv2.INTER_LINEAR)
        detector = self.model._detector
        with self.torch.inference_mode():
            det_t = self.torch.from_numpy(det_rgb).cuda().permute(2,0,1).float().div_(255.)[None]
            desc_t = self.torch.from_numpy(desc_rgb).cuda().permute(2,0,1).float().div_(255.)[None]
            keypoints = detector.detect(det_t,num_keypoints=self.count)["keypoints"].contiguous()
            descriptors = self.model._descriptor.describe_keypoints(desc_t,keypoints)[
                "descriptions"].contiguous()
            points = self.pixel_coords(keypoints[0],height,width).float()
            first,second = keypoints,descriptors
            if self.engine is None:
                with self.torch.autocast("cuda",dtype=self.amp_dtype,enabled=self.model.cfg.mp):
                    first = self.model.posenc(keypoints)
                    second = self.model.input_proj(descriptors)
            size = sum(tensor.numel()*tensor.element_size() for tensor in (first,second))
            if size <= self.remaining:
                self.remaining -= size
            else:
                first,second = first.cpu(),second.cpu()
        return Features(points,first,second,width,height)

    def match(self, first, second):
        with self.torch.inference_mode():
            if not len(first.points) or not len(second.points):
                return np.empty((0,2),np.uint32)
            a,b = first.descriptor_features.cuda(),second.descriptor_features.cuda()
            ea,eb = first.position_features.cuda(),second.position_features.cuda()
            if self.engine is not None:
                scores, = self.engine(ea,eb,a,b)
            else:
                with self.torch.autocast("cuda",dtype=self.amp_dtype,enabled=self.model.cfg.mp):
                    for layer in self.model.transformers:
                        a,b = layer(a,b,ea,eb)
                    scores,_ = self.model.log_assignment[-1](a,b)
            mate = self.filter(scores,self.model.cfg.filter_threshold)[0][0]
            ids = self.torch.where(mate >= 0)[0]
            return self.torch.stack((ids,mate[ids]),dim=1).cpu().numpy().astype(np.uint32)

    def match_pairs(self, pair_list, features, batch_size=16):
        """Yield (i, j, matches) using batched PyTorch inference when tensor shapes match."""
        pairs_arr = list(pair_list)
        if not pairs_arr:
            return
        if self.engine is not None:
            # Overlap TRT pair execution on GPU and defer CPU readback in chunks to avoid per-pair sync stalls.
            pending = []
            with self.torch.inference_mode():
                for i, j in pairs_arr:
                    fi, fj = features[i], features[j]
                    if not len(fi.points) or not len(fj.points):
                        pending.append((i, j, None))
                        continue
                    a = fi.descriptor_features.cuda(non_blocking=True)
                    b = fj.descriptor_features.cuda(non_blocking=True)
                    ea = fi.position_features.cuda(non_blocking=True)
                    eb = fj.position_features.cuda(non_blocking=True)
                    scores, = self.engine(ea, eb, a, b)
                    mate = self.filter(scores, self.model.cfg.filter_threshold)[0][0]
                    pending.append((i, j, mate))
                    if len(pending) >= max(4, batch_size):
                        for pi, pj, pm in pending:
                            if pm is None:
                                yield pi, pj, np.empty((0, 2), np.uint32)
                            else:
                                m_cpu = pm.cpu().numpy()
                                ids = np.flatnonzero(m_cpu >= 0).astype(np.uint32)
                                yield pi, pj, np.column_stack((ids, m_cpu[ids].astype(np.uint32)))
                        pending.clear()
                for pi, pj, pm in pending:
                    if pm is None:
                        yield pi, pj, np.empty((0, 2), np.uint32)
                    else:
                        m_cpu = pm.cpu().numpy()
                        ids = np.flatnonzero(m_cpu >= 0).astype(np.uint32)
                        yield pi, pj, np.column_stack((ids, m_cpu[ids].astype(np.uint32)))
            return
        if batch_size <= 1:
            for i, j in pairs_arr:
                yield i, j, self.match(features[i], features[j])
            return
        buckets = {}
        for idx, (i, j) in enumerate(pairs_arr):
            fi, fj = features[i], features[j]
            key = (len(fi.points), len(fj.points))
            buckets.setdefault(key, []).append((idx, i, j))
        results = [None] * len(pairs_arr)
        with self.torch.inference_mode():
            for (ni, nj), group in buckets.items():
                if ni == 0 or nj == 0:
                    for idx, i, j in group:
                        results[idx] = np.empty((0, 2), np.uint32)
                    continue
                pos = 0
                cur_bs = batch_size
                while pos < len(group):
                    chunk = group[pos:pos + cur_bs]
                    try:
                        a = self.torch.cat([features[i].descriptor_features for _, i, _ in chunk], dim=0).cuda()
                        b = self.torch.cat([features[j].descriptor_features for _, _, j in chunk], dim=0).cuda()
                        ea = self.torch.cat([features[i].position_features for _, i, _ in chunk], dim=0).cuda()
                        eb = self.torch.cat([features[j].position_features for _, _, j in chunk], dim=0).cuda()
                        with self.torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.model.cfg.mp):
                            for layer in self.model.transformers:
                                a, b = layer(a, b, ea, eb)
                            scores, _ = self.model.log_assignment[-1](a, b)
                        mate_batch = self.filter(scores, self.model.cfg.filter_threshold)[0].cpu().numpy()
                        for row_idx, (orig_idx, _, _) in enumerate(chunk):
                            mate = mate_batch[row_idx]
                            ids = np.flatnonzero(mate >= 0).astype(np.uint32)
                            results[orig_idx] = np.column_stack((ids, mate[ids].astype(np.uint32)))
                        pos += len(chunk)
                    except self.torch.cuda.OutOfMemoryError:
                        self.torch.cuda.empty_cache()
                        if cur_bs > 1:
                            cur_bs = max(1, cur_bs // 2)
                        else:
                            _, i, j = chunk[0]
                            results[chunk[0][0]] = self.match(features[i], features[j])
                            pos += 1
        for (i, j), matches in zip(pairs_arr, results):
            yield i, j, matches


def pairs(count, mode):
    if mode == "exhaustive":
        yield from combinations(range(count),2)
    else:
        for first in range(count):
            for second in range(first+1,min(count,first+11)):
                yield first,second


def camera(pycolmap, model, width, height, focal=None):
    prior = focal is not None
    focal = focal if prior else 1.2*max(width,height)
    params = [focal,width/2,height/2,0.] if model == "SIMPLE_RADIAL" else [focal,focal,width/2,height/2]
    if model == "OPENCV":
        params.extend([0.]*4)
    return pycolmap.Camera(model=model,width=width,height=height,params=params,has_prior_focal_length=prior)


class RigKeypoints:
    """Assign a database row on the first match in each half-pixel cell."""
    def __init__(self, points):
        cells = np.rint(points*2).astype(np.int64)
        self.groups = np.unique(cells,axis=0,return_inverse=True)[1]
        self.ids = np.full(len(points),-1,np.int32)
        self.points = points
        self.rows = np.empty_like(points)
        self.count = 0

    def add(self, indices):
        groups = self.groups[indices]
        first = np.unique(groups,return_index=True)[1]
        first = np.sort(first[self.ids[groups[first]] < 0])
        end = self.count+len(first)
        self.rows[self.count:end] = self.points[indices[first]]
        self.ids[groups[first]] = np.arange(self.count,end)
        self.count = end
        return self.ids[groups]


def build_database(images, destination, motion, model, pair_mode, fixed_intrinsics=None,
                   metadata=True, metadata_sources=None):
    import pycolmap

    paths = sorted(path for path in images.rglob("*") if path.is_file()
                   and path.suffix.lower() in (".bmp",".jpeg",".jpg",".png",".ppm",".tif",".tiff",".webp"))
    if len(paths) < 2 or destination.exists():
        raise ValueError("Choose at least two source images and a new database path")
    names = [path.relative_to(images).as_posix() for path in paths]
    if fixed_intrinsics is not None:
        if model != "PINHOLE" or not isinstance(fixed_intrinsics,dict) or fixed_intrinsics.keys() != set(names):
            raise ValueError("Fixed PINHOLE intrinsics must list every input image by its relative name")
        for name,values in fixed_intrinsics.items():
            parameters = np.asarray(values,dtype=np.float64)
            if parameters.shape != (4,) or not np.isfinite(parameters).all() or np.any(parameters[:2] <= 0):
                raise ValueError(f"Invalid fx, fy, cx, cy for {name}")
    from camera_metadata import load_sources, infer_focal
    sources = load_sources(metadata_sources, names) if metadata else {}
    started = time.perf_counter()
    decode = getattr(motion, "decode", None)
    if decode is None:
        features = [motion.extract(path) for path in paths]
    else:
        # Decoding large frames dominates extraction; overlap it with GPU description.
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        workers = min(8, os.cpu_count() or 1)
        features = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # A bounded look-ahead keeps decoded frames from accumulating for large photo sets.
            window = deque()
            upcoming = iter(paths)
            for path in upcoming:
                window.append((path, pool.submit(decode, path)))
                if len(window) >= 2*workers:
                    break
            while window:
                path, future = window.popleft()
                features.append(motion.extract(path, future.result()))
                following = next(upcoming, None)
                if following is not None:
                    window.append((following, pool.submit(decode, following)))
    features = [entry if isinstance(entry.points,np.ndarray)
                else entry._replace(points=entry.points.cpu().numpy()) for entry in features]
    print(f"LoMa feature extraction {time.perf_counter()-started:.3f} s, {len(paths)} images",flush=True)
    groups = [Path(name).parent for name in names]
    rig = bool(metadata_sources) and all(group.name.startswith("camera_") for group in groups)
    options = pycolmap.TwoViewGeometryOptions()
    if rig:
        options.ransac.max_error = 2.
    if fixed_intrinsics is None:
        cameras = []
        audit = []
        cache = {}
        for name, path, entry in zip(names, paths, features):
            focal, record = infer_focal(pycolmap,path,entry.width,entry.height,sources.get(name),cache) if metadata else (None, {"reason": "Metadata disabled"})
            calibration = camera(pycolmap,model,entry.width,entry.height,focal)
            cameras.append(calibration)
            record.update(image=name, model=model, focal_px=float(calibration.params[0]),
                          has_prior_focal_length=focal is not None)
            audit.append(record)
            print(f"Camera {name}: {record['reason']}; focal {record['focal_px']:.2f} px", flush=True)
        destination.with_suffix(".camera-priors.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    else:
        cameras = [pycolmap.Camera(model=model,width=entry.width,height=entry.height,
                                  params=fixed_intrinsics[name],has_prior_focal_length=True)
                   for name,entry in zip(names,features)]
    listed = all(not any(char.isspace() for char in name) for name in names)
    with TemporaryDirectory(prefix=".loma-",dir=destination.parent) as tmp:
        temporary = Path(tmp)
        database = temporary/"database.db"
        pair_list = temporary/"pairs.txt"
        started = time.perf_counter()
        geometry_seconds = 0.
        matched = verified = 0
        db = pycolmap.Database.open(database)
        try:
            with pycolmap.DatabaseTransaction(db):
                ids, shared = [], {}
                keypoints = [RigKeypoints(entry.points) for entry in features] if rig else None
                for name,calibration,entry in zip(names,cameras,features):
                    group = Path(name).parent if rig else name
                    if group not in shared:
                        shared[group] = db.write_camera(calibration)
                    camera_id = shared[group]
                    index = db.write_image(pycolmap.Image(name=name,camera_id=camera_id))
                    if not rig: db.write_keypoints(index,entry.points)
                    ids.append(index)
                with pair_list.open("w",encoding="utf-8") as stream:
                    candidates = pairs(len(paths),pair_mode)
                    if rig:
                        folders = list(dict.fromkeys(groups))
                        shots = [[i for i,g in enumerate(groups) if g == c] for c in folders]
                        candidates = {pair for instant in zip(*shots) for pair in combinations(instant,2)}
                        for sequence in shots[1:]:
                            candidates.update(zip(shots[0][:-1],sequence[1:]))
                        candidates = sorted(candidates)
                        if pair_mode == "sequential":
                            n_cam = len(folders)
                            cam_idx = [folders.index(g) for g in groups]
                            candidates = [
                                (i, j) for i, j in candidates
                                if min(abs(cam_idx[i] - cam_idx[j]), n_cam - abs(cam_idx[i] - cam_idx[j])) <= 10
                            ]
                    matched_iter = (motion.match_pairs(candidates, features) if hasattr(motion, "match_pairs")
                                    else ((i, j, motion.match(features[i], features[j])) for i, j in candidates))
                    for i, j, matches in matched_iter:
                        if rig:
                            if len(matches) < 30:
                                raise ValueError(f"Too few pose correspondences for {names[i]} and {names[j]}: {len(matches)}")
                            matches = np.column_stack((keypoints[i].add(matches[:,0]),keypoints[j].add(matches[:,1]))).astype(np.uint32)
                        if not len(matches):
                            continue
                        db.write_matches(ids[i],ids[j],matches)
                        matched += 1
                        if listed:
                            stream.write(f"{names[i]} {names[j]}\n")
                        else:
                            tick = time.perf_counter()
                            result = pycolmap.estimate_two_view_geometry(cameras[i],keypoints[i].rows[:keypoints[i].count] if rig else features[i].points,cameras[j],
                                                                         keypoints[j].rows[:keypoints[j].count] if rig else features[j].points,matches,options)
                            if len(result.inlier_matches) >= options.min_num_inliers:
                                db.write_two_view_geometry(ids[i],ids[j],result)
                                verified += 1
                            geometry_seconds += time.perf_counter()-tick
                if rig:
                    for image, points in zip(ids,keypoints):
                        db.write_keypoints(image,points.rows[:points.count])
        finally:
            db.close()
        print(f"LoMa pair matching {time.perf_counter()-started-geometry_seconds:.3f} s, {matched} pairs",flush=True)
        if not matched:
            raise RuntimeError("LoMa did not find any matching image pairs")
        if listed:
            tick = time.perf_counter()
            pycolmap.verify_matches(database,pair_list,options=options)
            db = pycolmap.Database.open(database)
            try:
                verified = db.num_verified_image_pairs()
            finally:
                db.close()
            geometry_seconds = time.perf_counter()-tick
        print(f"LoMa geometric verification {geometry_seconds:.3f} s, {verified} pairs",flush=True)
        if not verified:
            raise RuntimeError("LoMa matches did not pass calibrated geometry verification")
        os.link(database,destination)


def select_static_rig(model_path, output, rate, count, *sources):
    """Score complete rig snapshots against independent, symmetric SIFT correspondences."""
    import pycolmap
    model = pycolmap.Reconstruction(model_path)
    n = len(sources)//2
    shots = [{} for _ in range(n)]
    lenses = [None]*n
    for image in model.images.values():
        folder = Path(image.name).parent.name
        if image.has_pose and folder.startswith("camera_"):
            i = int(folder[7:])
            shots[i][int(Path(image.name).stem)] = image
            lenses[i] = model.cameras[image.camera_id]
    if not all(shots):
        raise ValueError("Reconstruction must register every video")
    intrinsics = [cam.calibration_matrix() for cam in lenses]
    for matrix in intrinsics:
        matrix[:2, 2] -= .5  # COLMAP pixel centres to OpenCV coordinates.
    earliest = [row[min(row)] for row in shots]
    complete = sorted(set.intersection(*(set(row) for row in shots)))
    snapshots = [earliest] + [[row[k] for row in shots] for k in complete]
    keys = set.union(*(set(row) for row in shots))
    frames = [k for k in np.linspace(0,int(count)-1,min(7,int(count)),dtype=int) if k not in keys]
    samples = []
    edges = set()
    if complete and len(frames) >= 2:
        from concurrent.futures import ThreadPoolExecutor

        def camera_features(i):
            # One reader per video keeps its seeks in frame order; videos run concurrently.
            sift = cv2.SIFT_create(nfeatures=2000)
            cap = cv2.VideoCapture(sources[2*i])
            found = {}
            try:
                vid_fps = cap.get(cv2.CAP_PROP_FPS) or float(rate)
                start_sec = float(sources[2*i+1])
                cur_frame = -1
                for k in frames:
                    target_sec = start_sec + k / float(rate)
                    target_frame = int(round(target_sec * vid_fps))
                    # Advance sequentially when the next held-out frame is close to avoid
                    # re-decoding the entire GOP from the preceding keyframe.
                    if cur_frame >= 0 and 0 <= target_frame - cur_frame <= 90:
                        for _ in range(target_frame - cur_frame):
                            if not cap.grab():
                                break
                        ok, image = cap.retrieve()
                        cur_frame = target_frame + 1
                    else:
                        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * target_sec)
                        ok, image = cap.read()
                        cur_frame = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                    if not ok or image is None:
                        continue
                    h, w = image.shape[:2]
                    scale = min(1.0, 2048.0 / max(h, w))
                    if scale < 1.0:
                        image = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                                           interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    del image
                    points, desc = sift.detectAndCompute(gray, None)
                    if desc is None or len(desc) < 2:
                        continue
                    cam = lenses[i]
                    K = intrinsics[i]
                    coeff = np.zeros(4)
                    extra = cam.params[cam.extra_params_idxs()]
                    coeff[:len(extra)] = extra
                    uv = np.asarray([point.pt for point in points], np.float32)
                    if scale < 1.0:
                        uv = (uv + 0.5) / scale - 0.5
                    found[k] = cv2.undistortPoints(uv[:, None], K, coeff, P=K)[:, 0], desc
            finally:
                cap.release()
            return found

        def pair_sample(k, i, j, first, second):
            matcher = cv2.BFMatcher()
            pi,di = first
            pj,dj = second
            def ratio(x,y):
                return {a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(x,y,k=2)
                        if a.distance < .72*b.distance}
            forward,reverse = ratio(di,dj),ratio(dj,di)
            pairs = [(a,b) for a,b in forward.items() if reverse.get(b)==a]
            if len(pairs)<12: return None
            ia,ib = np.asarray(pairs).T
            u,v = pi[ia],pj[ib]
            _,mask = cv2.findFundamentalMat(u,v,cv2.USAC_MAGSAC,1.5,.999,20000)
            if mask is None or mask.sum()<12: return None
            keep = mask.ravel().astype(bool)
            return (k,i,j,np.c_[u[keep],np.ones(keep.sum())],np.c_[v[keep],np.ones(keep.sum())])

        with ThreadPoolExecutor(max_workers=max(1,min(n,os.cpu_count() or 1))) as pool:
            per_camera = list(pool.map(camera_features, range(n)))
        jobs = []
        for k in frames:
            feats = {i: per_camera[i][k] for i in range(n) if k in per_camera[i]}
            jobs.extend((k,i,j,feats[i],feats[j]) for i,j in combinations(feats,2))
        with ThreadPoolExecutor(max_workers=max(1,min(len(jobs),os.cpu_count() or 1))) as pool:
            for sample in pool.map(lambda job: pair_sample(*job), jobs):
                if sample is not None:
                    samples.append(sample)
                    edges.add(sample[1:3])
    connected = {0}
    for _ in shots:
        for i,j in edges:
            if i in connected or j in connected: connected.update((i,j))
    choice = 0
    if len(connected)==n and len({row[0] for row in samples})>=2:
        inverse = [np.linalg.inv(k) for k in intrinsics]
        scores = []
        for snapshot in snapshots:
            pose = [im.cam_from_world().matrix() for im in snapshot]
            errors = []
            for _,i,j,u,v in samples:
                a,b = pose[i],pose[j]
                r = b[:,:3] @ a[:,:3].T
                x,y,z = b[:,3]-r@a[:,3]
                f = inverse[j].T @ np.array([[0,-z,y],[z,0,-x],[-y,x,0]]) @ r @ inverse[i]
                l,h = u@f.T,v@f
                den = np.sqrt((l[:,:2]**2+h[:,:2]**2).sum(1))
                errors.append(np.median(abs((v*l).sum(1))/den) if np.all(den>1e-20) else np.inf)
            scores.append(tuple(np.quantile(errors,[.5,.9])))
        for i,score in enumerate(scores[1:],1):
            if np.isfinite(score).all() and score < scores[choice] and score[1]<=scores[0][1]: choice=i
    Path(output).write_text(json.dumps({"images":[im.name for im in snapshots[choice]],
        "validation_pairs":len(samples),"keyframe":complete[choice-1] if choice else None}),encoding="utf-8")


def video_sift(images, database, model, count, mode):
    import pycolmap
    images = Path(images)
    names = sorted(p.relative_to(images).as_posix() for p in images.glob("*/*.png"))
    workers = max(4, min(12, os.cpu_count() or 4))
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = model
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = workers
    extraction.sift.max_num_features = int(count)
    pycolmap.extract_features(database,images,image_names=names,camera_mode=pycolmap.CameraMode.PER_FOLDER,
                              reader_options=reader,extraction_options=extraction)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = workers
    verification = pycolmap.TwoViewGeometryOptions()
    verification.ransac.max_error = 2.
    matcher = pycolmap.match_sequential if mode == "sequential" else pycolmap.match_exhaustive
    matcher(database,matching_options=matching,verification_options=verification)


def _fnv1a_mask_edit_path(mask_folder: Path, image_path: Path) -> Path:
    abs_img = Path(os.path.normpath(str(image_path.resolve())))
    data = str(abs_img).encode("utf-8")
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return mask_folder / f"{h:016x}.png"


def undistort_rig(model_path, images, output, *, model_only=False, mask_edits=None):
    """COLMAP-equivalent undistortion of a small calibration model, written concurrently.

    Cameras use pycolmap.undistort_camera with COLMAP's default options and image points
    are undistorted as by COLMAP's UndistortReconstruction. Pixels are resampled at the
    same pixel-centre mapping; PNGs are written with fast lossless compression.
    When model_only is True, only the undistorted COLMAP sparse model is written.
    """
    import pycolmap
    from concurrent.futures import ThreadPoolExecutor
    images = Path(images) if images is not None else None
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new undistortion folder")
    reconstruction = pycolmap.Reconstruction(model_path)
    options = pycolmap.UndistortCameraOptions()
    sources = {cid: pycolmap.Camera(model=cam.model, width=cam.width, height=cam.height, params=cam.params)
               for cid, cam in reconstruction.cameras.items()}
    targets = {cid: pycolmap.undistort_camera(options, cam) for cid, cam in sources.items()}
    names = {image_id: image.name for image_id, image in reconstruction.images.items()}
    camera_of = {image_id: image.camera_id for image_id, image in reconstruction.images.items()}

    if not model_only:
        def lift(source, target, points):
            rays = target.cam_from_img(np.ascontiguousarray(points, np.float64))
            return source.img_from_cam(np.c_[rays, np.ones(len(rays))])

        def warp_map(cid):
            target = targets[cid]
            rows = []
            # Band the grid to bound memory for large frames.
            for top in range(0, target.height, 256):
                y, x = np.mgrid[top:min(target.height, top+256), :target.width]
                centres = np.stack((x.ravel()+.5, y.ravel()+.5), axis=1)
                rows.append((lift(sources[cid], target, centres)-.5).astype(np.float32).reshape(*x.shape, 2))
            return np.concatenate(rows)

        workers = max(1, min(len(names), os.cpu_count() or 1))
        mask_dir = Path(mask_edits) if mask_edits else None
        if mask_dir is not None and not mask_dir.is_dir():
            mask_dir = None
        undistorted_masks = [0]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            maps = dict(zip(targets, pool.map(warp_map, targets)))

            def write(image_id):
                name = names[image_id]
                src_path = images / name
                pixels = cv2.imdecode(np.fromfile(src_path, np.uint8), cv2.IMREAD_UNCHANGED)
                if pixels is None:
                    raise ValueError(f"Cannot decode {src_path}")
                grid = maps[camera_of[image_id]]
                warped = cv2.remap(pixels, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                destination = output/"images"/name
                destination.parent.mkdir(parents=True, exist_ok=True)
                ok, encoded = cv2.imencode(destination.suffix, warped, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise ValueError(f"Cannot encode {destination}")
                encoded.tofile(destination)
                if mask_dir is not None:
                    src_mask = _fnv1a_mask_edit_path(mask_dir, src_path)
                    if src_mask.is_file():
                        mgray = cv2.imdecode(np.fromfile(src_mask, np.uint8), cv2.IMREAD_GRAYSCALE)
                        if mgray is not None:
                            if mgray.shape[:2] != pixels.shape[:2]:
                                mgray = cv2.resize(mgray, (pixels.shape[1], pixels.shape[0]),
                                                   interpolation=cv2.INTER_NEAREST)
                            warped_mask = cv2.remap(mgray, grid[..., 0], grid[..., 1], cv2.INTER_NEAREST,
                                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                            dst_mask = _fnv1a_mask_edit_path(mask_dir, destination)
                            ok_m, enc_m = cv2.imencode(".png", warped_mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                            if ok_m:
                                enc_m.tofile(dst_mask)
                                undistorted_masks[0] += 1

            list(pool.map(write, names))
        if undistorted_masks[0]:
            print(f"Undistorted {undistorted_masks[0]} foreground masks alongside images", flush=True)
    for cid, target in targets.items():
        reconstruction.cameras[cid] = target
    for image_id, image in reconstruction.images.items():
        points = image.points2D
        if len(points):
            source, target = sources[image.camera_id], targets[image.camera_id]
            moved = target.img_from_cam(np.c_[source.cam_from_img(
                np.asarray([p.xy for p in points], np.float64)), np.ones(len(points))])
            for point, xy in zip(points, moved):
                point.xy = xy
    sparse = output/"sparse"
    sparse.mkdir(parents=True, exist_ok=True)
    reconstruction.write(sparse)
    kind = "model" if model_only else f"{len(names)} images"
    print(f"Undistorted {kind} with {len(targets)} cameras", flush=True)


def map_video_rig(database, images, output, count):
    import pycolmap
    from concurrent.futures import ThreadPoolExecutor
    workers = max(4, min(8, os.cpu_count() or 4))
    recs = None
    if hasattr(pycolmap, "global_mapping"):
        try:
            gopts = pycolmap.GlobalPipelineOptions()
            gopts.num_threads = workers
            recs = pycolmap.global_mapping(database, images, output, options=gopts)
            if recs:
                print(f"Pose mapping: COLMAP global_mapping (GLOMAP) registered {len(recs)} model(s)", flush=True)
        except Exception as exc:
            print(f"Pose mapping: global_mapping fallback to incremental_mapping ({exc})", flush=True)
            recs = None
    if not recs:
        options = pycolmap.IncrementalPipelineOptions()
        options.mapper.num_threads = workers
        options.min_model_size = max(2,min(10,int(count)))
        options.mapper.filter_max_reproj_error = 2.
        options.ba_global_frames_ratio = 1.5
        options.ba_global_points_ratio = 1.5
        options.ba_local_max_num_iterations = 15
        options.ba_global_max_num_iterations = 30
        options.extract_colors = False
        recs = pycolmap.incremental_mapping(database,images,output,options=options)
    if not recs:
        raise ValueError("Camera pose estimation could not register a rig")
    # Color sparse 3D points concurrently instead of COLMAP's serial full-res decode.
    images_dir = Path(images)
    out_dir = Path(output)
    for model_id, rec in recs.items():
        needed = {}
        for pt_id, pt in rec.points3D.items():
            for elem in pt.track.elements:
                needed.setdefault(elem.image_id, []).append((pt_id, elem.point2D_idx))
        if not needed:
            continue
        def sample_image(item):
            image_id, obs = item
            img_obj = rec.images[image_id]
            bgr = cv2.imdecode(np.fromfile(images_dir / img_obj.name, np.uint8),
                               cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if bgr is None:
                return []
            h, w = bgr.shape[:2]
            out = []
            for pt_id, p2d_idx in obs:
                x, y = img_obj.points2D[p2d_idx].xy
                ix, iy = int(round(x)), int(round(y))
                if 0 <= ix < w and 0 <= iy < h:
                    b, g, r = bgr[iy, ix]
                    out.append((pt_id, int(r), int(g), int(b)))
            return out
        sums = {}
        with ThreadPoolExecutor(max_workers=max(1, min(len(needed), os.cpu_count() or 4))) as pool:
            for entries in pool.map(sample_image, needed.items()):
                for pt_id, r, g, b in entries:
                    acc = sums.get(pt_id)
                    if acc is None:
                        sums[pt_id] = [r, g, b, 1]
                    else:
                        acc[0] += r; acc[1] += g; acc[2] += b; acc[3] += 1
        for pt_id, (r, g, b, c) in sums.items():
            rec.points3D[pt_id].color = np.array([round(r / c), round(g / c), round(b / c)], dtype=np.uint8)
        rec.write(out_dir / str(model_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images",type=Path)
    parser.add_argument("database",type=Path)
    parser.add_argument("--features",type=int)
    parser.add_argument("--camera-model",choices=("SIMPLE_RADIAL","PINHOLE","OPENCV"),default="SIMPLE_RADIAL")
    parser.add_argument("--metadata", choices=("auto","off"), default="auto")
    parser.add_argument("--metadata-sources",type=Path,help="JSON mapping extracted image names to original video paths")
    parser.add_argument("--fixed-intrinsics",type=Path,help="JSON object mapping image names to fixed fx, fy, cx, cy")
    parser.add_argument("--pairs",choices=("exhaustive","sequential"),default="exhaustive")
    parser.add_argument("--loma-weights",type=Path)
    parser.add_argument("--loma-trt-cache",type=Path,help="Use a cached TensorRT LoMa matching engine")
    args = parser.parse_args()
    if args.features is None:
        args.features = 2048 if args.loma_trt_cache else 5000
    if not 1 <= args.features <= 32768:
        parser.error("Feature budget must be in [1,32768]")
    try:
        intrinsics = json.loads(args.fixed_intrinsics.read_text(encoding="utf-8")) if args.fixed_intrinsics else None
        if args.fixed_intrinsics and not isinstance(intrinsics,dict):
            raise ValueError("Fixed intrinsics must be a JSON object keyed by image name")
        started = time.perf_counter()
        matcher = Loma(args.features,args.loma_weights,args.loma_trt_cache)
        print(f"LoMa model setup {time.perf_counter()-started:.3f} s",flush=True)
        build_database(args.images.resolve(),args.database.resolve(),matcher,args.camera_model,args.pairs,intrinsics,args.metadata == "auto",args.metadata_sources)
    except (ImportError,OSError,RuntimeError,ValueError,AttributeError) as error:
        parser.exit(1,f"LoMa pose matching failed: {error}\n")


if __name__ == "__main__":
    # Embedded Python may omit the worker directory from sys.path.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    if sys.argv[1:2] == ["--rig-sift"]:
        video_sift(*sys.argv[2:])
    elif sys.argv[1:2] == ["--rig-map"]:
        map_video_rig(*sys.argv[2:])
    elif sys.argv[1:2] == ["--select-rig"]:
        select_static_rig(*sys.argv[2:])
    elif sys.argv[1:2] == ["--undistort"]:
        uargs = sys.argv[2:]
        mask_edits = None
        if "--mask-edits" in uargs:
            mi = uargs.index("--mask-edits")
            if mi + 1 < len(uargs):
                mask_edits = uargs[mi + 1]
                uargs = uargs[:mi] + uargs[mi + 2:]
        undistort_rig(*uargs[:3], mask_edits=mask_edits)
    elif sys.argv[1:2] == ["--undistort-model"]:
        undistort_rig(sys.argv[2], None, sys.argv[3], model_only=True)
    else:
        main()
