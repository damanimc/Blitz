"""Studio-style independently validated static background seeds."""

import numpy as np
from occupancy_visibility import voxel_keys
from trajectory_init import Trajectories, limit_trajectories


def candidates(frames, voxel):
    """Sample distributed owner clouds without consulting fitted 6DoF velocity."""
    indices = np.unique(np.rint(np.linspace(0,len(frames)-1,min(5,len(frames)))).astype(int))
    xyz = np.concatenate([frames[int(i)].xyz for i in indices])
    rgb = np.concatenate([frames[int(i)].rgb for i in indices])
    if not len(xyz):
        return xyz,rgb
    keys = voxel_keys(xyz,voxel)
    order = np.argsort(keys,kind="stable")
    first = np.r_[0,np.flatnonzero(keys[order][1:] != keys[order][:-1])+1]
    counts = np.diff(np.r_[first,len(order)])
    xyz = np.add.reduceat(xyz[order].astype(np.float64),first,axis=0)/counts[:,None]
    rgb = np.add.reduceat(rgb[order].astype(np.float64),first,axis=0)/counts[:,None]
    return xyz.astype(np.float32),rgb.astype(np.float32)


def _validate_cuda(torch, xyz, rgb, samples, sample_count, depth_relative, color_tolerance):
    n = len(xyz)
    device = torch.device("cuda")
    with torch.inference_mode():
        xyz_t = torch.as_tensor(np.ascontiguousarray(xyz, np.float32), device=device)
        rgb_t = torch.as_tensor(np.ascontiguousarray(rgb, np.float32), device=device)
        votes = torch.zeros(n, dtype=torch.uint8, device=device)
        first = torch.full((n,), sample_count, dtype=torch.int16, device=device)
        last = torch.full((n,), -1, dtype=torch.int16, device=device)
        support = torch.zeros(n, dtype=torch.uint8, device=device)
        inv_255 = 1.0 / 255.0
        for frame, (depths, images, cameras) in enumerate(samples):
            support.zero_()
            for depth, image, camera in zip(depths, images, cameras):
                h, w = depth.shape[0], depth.shape[1]
                fx, fy, cx, cy = float(camera[0]), float(camera[1]), float(camera[2]), float(camera[3])
                pose = torch.as_tensor(np.ascontiguousarray(camera[4:].reshape(3, 4), np.float32), device=device)
                projected = xyz_t @ pose[:, :3].T + pose[:, 3]
                z = projected[:, 2]
                safe = z.clamp_min(1e-8)
                u = fx * projected[:, 0] / safe + cx
                v = fy * projected[:, 1] / safe + cy
                valid = (z > 0) & torch.isfinite(u) & torch.isfinite(v) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
                inside = torch.nonzero(valid, as_tuple=True)[0]
                if inside.numel() == 0:
                    continue
                x = torch.round(u[inside]).to(torch.int64).clamp(0, w - 1)
                y = torch.round(v[inside]).to(torch.int64).clamp(0, h - 1)
                depth_t = torch.as_tensor(np.ascontiguousarray(depth, np.float32), device=device)
                image_t = torch.as_tensor(np.ascontiguousarray(image), device=device)
                measured = depth_t[y, x]
                color = image_t[y, x].to(torch.float32) * inv_255
                z_in = z[inside]
                agreed = ((measured > 0)
                          & (torch.abs(measured - z_in) <= depth_relative * torch.maximum(measured, z_in))
                          & (torch.abs(color - rgb_t[inside]).amax(dim=1) <= color_tolerance))
                support[inside[agreed]] += 1
            positive = support >= 2
            votes += positive.to(torch.uint8)
            frame_t = torch.tensor(frame, dtype=torch.int16, device=device)
            first = torch.where(positive & (frame_t < first), frame_t, first)
            last = torch.where(positive, frame_t, last)
        required = max(3, int(np.ceil(.5 * sample_count)))
        accepted = ((votes >= required) & ((last - first) >= .5 * (sample_count - 1))).cpu().numpy()
    return accepted, dict(candidates=n, accepted=int(accepted.sum()),
                          sampled_groups=sample_count, required_positive_groups=required)


def validate(xyz,rgb,samples,sample_count,*,depth_relative=.02,color_tolerance=15/255):
    """Require two cameras to agree in colour and depth across the clip."""
    if sample_count < 3:
        raise ValueError("Stationary validation needs distributed source frames")
    if len(xyz) >= 4096:
        try:
            import torch
            if torch.cuda.is_available():
                return _validate_cuda(torch, xyz, rgb, samples, sample_count, depth_relative, color_tolerance)
        except Exception:
            pass
    votes = np.zeros(len(xyz),np.uint8)
    first = np.full(len(xyz),sample_count,np.int16)
    last = np.full(len(xyz),-1,np.int16)
    for frame,(depths,images,cameras) in enumerate(samples):
        support = np.zeros(len(xyz),np.uint8)
        for depth,image,camera in zip(depths,images,cameras):
            fx,fy,cx,cy = camera[:4]
            pose = camera[4:].reshape(3,4)
            projected = xyz @ pose[:,:3].T+pose[:,3]
            z = projected[:,2]
            safe = np.maximum(z,1e-8)
            u = fx*projected[:,0]/safe+cx
            v = fy*projected[:,1]/safe+cy
            finite = (z>0)&np.isfinite(u)&np.isfinite(v)
            inside = np.flatnonzero(finite&(u>=0)&(u<depth.shape[1])
                                    &(v>=0)&(v<depth.shape[0]))
            if not len(inside):
                continue
            x = np.rint(u[inside]).astype(np.intp).clip(0,depth.shape[1]-1)
            y = np.rint(v[inside]).astype(np.intp).clip(0,depth.shape[0]-1)
            measured = depth[y,x]
            color = image[y,x].astype(np.float32)/255.
            agreed = ((measured>0)
                      & (np.abs(measured-z[inside]) <= depth_relative*np.maximum(measured,z[inside]))
                      & (np.max(np.abs(color-rgb[inside]),axis=1) <= color_tolerance))
            support[inside[agreed]] += 1
        positive = support >= 2
        votes += positive
        first[positive] = np.minimum(first[positive],frame)
        last[positive] = frame
    required = max(3,int(np.ceil(.5*sample_count)))
    accepted = (votes >= required)&(last-first >= .5*(sample_count-1))
    return accepted,dict(candidates=len(xyz),accepted=int(accepted.sum()),
                         sampled_groups=sample_count,required_positive_groups=required)


def attach(cloud,xyz,rgb,stamps,cap,voxel,maximum_static_fraction=.1):
    """Replace a bounded share of the selected baseline with certified surface."""
    from scipy.spatial import cKDTree
    baseline = limit_trajectories(cloud,cap,float(np.median(np.diff(stamps))),voxel)
    if len(xyz) and len(baseline.xyz):
        step = float(np.median(np.diff(stamps)))
        static_base = np.linalg.norm(baseline.velocity*step,axis=1) < .4*voxel
        if static_base.any():
            dist,_ = cKDTree(baseline.xyz[static_base]).query(xyz,workers=-1)
            novel = dist > .5*voxel
            xyz,rgb = xyz[novel],rgb[novel]
    count = min(len(xyz),max(1,int(cap*maximum_static_fraction))) if cap else len(xyz)
    selected = np.arange(count,dtype=np.int64)*len(xyz)//count if count else np.empty(0,np.int64)
    xyz,rgb = xyz[selected],rgb[selected]
    keep = len(baseline.xyz)
    if cap and keep+count > cap:
        keep = cap-count
    chosen = np.arange(keep,dtype=np.int64)*len(baseline.xyz)//keep if keep else np.empty(0,np.int64)
    kept = Trajectories(*(getattr(baseline,name)[chosen]
                          for name in Trajectories.__dataclass_fields__))
    midpoint = float((stamps[0]+stamps[-1])*.5)
    width = .5/np.sqrt(-2*np.log(.99))
    backbone = Trajectories(xyz,rgb,np.zeros_like(xyz),
                            np.full(len(xyz),midpoint,np.float32),
                            np.full(len(xyz),width,np.float32))
    result = Trajectories(*(np.concatenate((getattr(kept,name),getattr(backbone,name)))
                            for name in Trajectories.__dataclass_fields__))
    return result,dict(certified=len(xyz),candidate_backbone=len(selected),
                       selected_baseline=keep,selected_total=len(result.xyz),
                       maximum_static_fraction=maximum_static_fraction)
