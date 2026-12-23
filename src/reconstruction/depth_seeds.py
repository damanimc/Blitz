"""Verify measured camera-space depth against other training views."""
import ctypes
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np


class DepthView(NamedTuple):
    index: int
    depth: np.ndarray
    valid: np.ndarray
    focal: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    image_scale: np.ndarray
    image_center: np.ndarray

    def project(self, points):
        local = points @ self.rotation.T + self.translation
        z = local[:, 2]
        return local[:, :2] / np.maximum(z[:, None], 1e-8) * self.focal + self.center, z

    def unproject(self, pixels, z):
        local = np.column_stack(((pixels-self.center) / self.focal * z[:, None], z))
        return (local-self.translation) @ self.rotation

    def image_pixels(self, pixels):
        return pixels*self.image_scale + self.image_center

    def inside_image(self, pixels):
        return ((pixels >= 0) & (pixels < np.asarray(self.depth.shape[::-1])*self.image_scale)).all(axis=1)


def load_views(cache, frame, calibrations, load_rgb):
    with np.load(cache, allow_pickle=False) as data:
        depth = data["depth"].astype(np.float32, copy=False)
        intrinsics = data["intrinsics"].astype(np.float32, copy=False)
        poses = data["extrinsics"].astype(np.float32, copy=False)
        valid = np.isfinite(depth) & (depth > .001)
        if "cached_filter_keep" in data:
            keep = data["cached_filter_keep"]
            if keep.shape != depth.shape or keep.dtype != np.bool_:
                raise ValueError(f"Invalid depth validity mask: {cache}")
            valid &= keep
    if (depth.ndim != 3 or intrinsics.shape != (len(depth),3,3)
            or poses.shape != (len(depth),3,4) or not np.isfinite(intrinsics).all()
            or not np.isfinite(poses).all()):
        raise ValueError(f"Invalid depth or calibration arrays: {cache}")
    views = []
    used = set()
    from PIL import Image
    for index, path in frame:
        try:
            with Image.open(path) as img_hdr:
                width, height = img_hdr.size
        except Exception:
            height, width = load_rgb(path).shape[:2]
        scale = np.array([width/depth.shape[2],height/depth.shape[1]], dtype=np.float32)
        camera = np.asarray(calibrations[index],dtype=np.float32)
        camera_f = camera[:2]
        focal = np.stack((intrinsics[:,0,0],intrinsics[:,1,1]),axis=-1)
        center = intrinsics[:,:2,2]
        offset = camera[2:4]-center*scale
        # Studio depth coordinates use integer centers. Imported camera intrinsics
        # may include the half-pixel shift to the training image convention.
        consistent = np.isclose(focal*scale,camera_f,atol=.05,rtol=1e-3).all(axis=1)
        consistent &= (np.abs(offset) <= np.maximum(scale,.75)).all(axis=1)
        consistent &= np.isclose(poses,camera[4:].reshape(3,4),atol=3e-4,rtol=1e-5).all(axis=(1,2))
        rows = np.flatnonzero(consistent)
        if len(rows) != 1 or int(rows[0]) in used:
            raise ValueError(f"{cache.name} has no unique calibrated depth for view {index}")
        row = int(rows[0])
        used.add(row)
        views.append(DepthView(index,depth[row],valid[row],focal[row],center[row],poses[row,:,:3],
                               poses[row,:,3],scale,offset[row]))
    return views


def verify(source, others, stride):
    h,w = source.depth.shape
    y,x = np.mgrid[stride//2:h:stride,stride//2:w:stride]
    valid = source.valid[y,x]
    pixels = np.column_stack((x[valid],y[valid])).astype(np.float32)
    z = source.depth[y[valid],x[valid]]
    points = source.unproject(pixels,z)
    ray = points + source.translation @ source.rotation
    norm = np.linalg.norm(ray,axis=1)
    best = np.full(len(z),np.inf,np.float32)
    cameras = np.full(len(z),-1,np.int32)
    endpoints = np.zeros_like(pixels)
    owned = np.ones(len(z),bool)
    for other in others:
        if other.index == source.index:
            continue
        uv,oz = other.project(points)
        oh,ow = other.depth.shape
        image_pixels = other.image_pixels(uv)
        inside = ((oz > .001) & (uv[:,0] >= 0) & (uv[:,0] < ow-.5) & (uv[:,1] >= 0)
                  & (uv[:,1] < oh-.5) & other.inside_image(image_pixels))
        xx,yy = np.rint(np.clip(uv,0,(ow-1,oh-1))).astype(np.int32).T
        observed = other.depth[yy,xx]
        relative = np.abs(observed-oz) / np.maximum(np.maximum(observed,oz),1e-8)
        good = inside & other.valid[yy,xx] & (relative <= .02)
        ids = np.flatnonzero(good)
        if not len(ids):
            continue
        round_trip, back_z = source.project(other.unproject(np.column_stack((xx[ids],yy[ids])),observed[ids]))
        other_ray = points[ids] + other.translation @ other.rotation
        cosine = np.abs(np.einsum("ij,ij->i",ray[ids],other_ray)) / (norm[ids]*np.linalg.norm(other_ray,axis=1))
        reprojection = np.linalg.norm(round_trip-pixels[ids],axis=1)
        ids = ids[(back_z > 0) & (reprojection <= 1.5) & (cosine <= .999847695)]
        if other.index < source.index:
            duplicate = ((xx[ids]%stride == stride//2) & (yy[ids]%stride == stride//2))
            owned[ids[duplicate]] = False
        ids = ids[relative[ids] < best[ids]]
        best[ids] = relative[ids]
        cameras[ids] = other.index
        endpoints[ids] = image_pixels[ids]
    image_pixels = source.image_pixels(pixels)
    chosen = owned & (cameras >= 0) & source.inside_image(image_pixels)
    return (points[chosen],image_pixels[chosen],cameras[chosen],
            endpoints[chosen],z[chosen] / np.sqrt(np.prod(source.focal)))


CAMERA_LAYOUT = np.dtype([("pose","f4",(3,4)),("focal","f4",2),("center","f4",2),
                          ("scale","f4",2),("offset","f4",2),("index","i4")])
SEED_LAYOUT = np.dtype([("xyz","f4",3),("uv","f4",2),("xy","f4",2),("scale","f4"),
                        ("source","i4"),("partner","i4")])


class CudaVerifier:
    def __init__(self):
        name = "blitz_depth_verify.dll" if sys.platform == "win32" else "libblitz_depth_verify.so"
        self.library = ctypes.CDLL(str(Path(__file__).resolve().with_name(name)))
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        self.library.blitz_depth_create.restype = pointer
        self.library.blitz_depth_create.argtypes = []
        self.library.blitz_depth_destroy.argtypes = [pointer]
        self.library.blitz_depth_destroy.restype = None
        self.verify = self.library.blitz_depth_verify
        self.verify.argtypes = [pointer,pointer,pointer,pointer,integer,integer,integer,integer,
                                pointer,integer,ctypes.POINTER(integer)]
        self.verify.restype = integer
        self.verify_normals = getattr(self.library,"blitz_depth_verify_normals",None)
        if self.verify_normals is not None:
            self.verify_normals.argtypes = [*self.verify.argtypes,pointer]
            self.verify_normals.restype = integer
        self.context = self.library.blitz_depth_create()
        if not self.context:
            raise RuntimeError("Unable to allocate CUDA depth verification buffers")

    def close(self):
        self.library.blitz_depth_destroy(self.context)
        self.context = None

    def select(self, views, stride, budget, normals=None):
        depth = np.stack([view.depth for view in views])
        valid = np.stack([view.valid for view in views])
        cameras = np.empty(len(views),dtype=CAMERA_LAYOUT)
        for i, view in enumerate(views):
            cameras[i] = (np.column_stack((view.rotation,view.translation)),view.focal,view.center,
                          view.image_scale,view.image_center,view.index)
        output = np.empty(budget,dtype=SEED_LAYOUT)
        count = ctypes.c_int()
        height,width = depth.shape[1:]
        args = (self.context,cameras.ctypes.data,depth.ctypes.data,valid.ctypes.data,width,height,
                len(views),stride,output.ctypes.data,budget,ctypes.byref(count))
        if normals is not None and self.verify_normals is not None:
            error = self.verify_normals(*args,normals.ctypes.data)
        else:
            error = self.verify(*args)
        if error:
            raise RuntimeError(f"CUDA depth verification failed (CUDA error {error})")
        seeds = output[:count.value]
        if normals is not None:
            from depth_normals import seed_normals
            result = normals[:len(seeds)]
            if self.verify_normals is None:
                result[:] = seed_normals(seeds,views)
            else:
                ambiguous = ~np.isfinite(result[:,0])
                if ambiguous.any():
                    result[ambiguous] = seed_normals(seeds[ambiguous],views)
        return seeds


def select_cpu(views, stride, budget):
    pools = [verify(view,views,stride) for view in views]
    count = sum(len(pool[0]) for pool in pools)
    retained = min(count,budget)
    result = np.empty(retained,dtype=SEED_LAYOUT)
    chosen = np.arange(retained,dtype=np.int64)*count//max(1,retained)
    first = offset = 0
    for view,(xyz,uv,partners,xy,scales) in zip(views,pools):
        last = int(np.searchsorted(chosen,offset+len(xyz)))
        ids = chosen[first:last]-offset
        output = result[first:last]
        output["xyz"],output["uv"],output["xy"] = xyz[ids],uv[ids],xy[ids]
        output["scale"],output["source"],output["partner"] = scales[ids],view.index,partners[ids]
        first = last
        offset += len(xyz)
    return result


class DepthVerifier:
    def __init__(self, backend):
        self.backend = backend
        self.cuda = None

    def close(self):
        if self.cuda:
            self.cuda.close()
            self.cuda = None

    def select(self, views, stride, budget, normals=None):
        height,width = views[0].depth.shape
        rows = max(0,(height-1-stride//2)//stride+1)
        columns = max(0,(width-1-stride//2)//stride+1)
        sites = rows*columns*len(views)
        use_cuda = self.backend == "cuda" or (self.backend == "auto" and sites >= 100_000)
        if not sites or not budget:
            return np.empty(0,dtype=SEED_LAYOUT)
        if use_cuda:
            try:
                if self.cuda is None:
                    self.cuda = CudaVerifier()
                seeds = self.cuda.select(views,stride,min(budget,sites),normals)
            except (OSError,RuntimeError) as error:
                if self.backend == "cuda":
                    raise
                print(f"CUDA depth verifier unavailable, using CPU: {error}", file=sys.stderr, flush=True)
                self.close()
                self.backend = "cpu"
                use_cuda = False
        if not use_cuda:
            seeds = select_cpu(views,stride,budget)
            if normals is not None:
                from depth_normals import seed_normals
                normals[:len(seeds)] = seed_normals(seeds,views)
        return seeds

    def write_frame(self, out, cache, frame, calibrations, load_rgb, stride, budget, duration, normals=False,
                    depth_output=None):
        views = load_views(cache,frame,calibrations,load_rgb)
        if depth_output is not None:
            depth_output.measured(views)
        orientations = np.empty((budget,3),np.float32) if normals else None
        seeds = self.select(views,stride,budget,orientations)
        write_seeds(out,seeds,duration,normals=orientations)
        return len(seeds)


def write_seeds(out, seeds, duration, endpoints=None, normals=None):
    for i,(xyz,uv,xy,scale,source,partner) in enumerate(seeds):
        u,v = uv
        x,y = xy
        px,py,pz = xyz
        tail = endpoints[i] if endpoints is not None else ""
        if normals is not None and normals[i].any():
            nx,ny,nz = normals[i]
            tail += f" normal {nx:.7g} {ny:.7g} {nz:.7g}"
        out.write(f"depth_seed {source} {partner} {u:.7g} {v:.7g} {x:.7g} {y:.7g} "
                  f"{px:.9g} {py:.9g} {pz:.9g} {scale:.7g} {duration:.7g}{tail}\n")
