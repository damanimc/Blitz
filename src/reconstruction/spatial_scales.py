"""Studio-compatible motion-aligned, co-visible initial Gaussian widths."""

import numpy as np
from scipy.spatial import cKDTree


def frame_scales(cloud, stamps, voxel=None, *, workers=-1):
    """Mean three-neighbour squared distance over every visible source frame."""
    count = len(cloud.xyz)
    sums = np.zeros(count,np.float64)
    seen = np.zeros(count,np.int32)
    if not count:
        return np.empty(0,np.float32)
    stamps = np.asarray(stamps,dtype=np.float64)
    if not len(stamps):
        raise ValueError("Initial scales need source-frame timestamps")
    # A non-static run reaches 5% visibility half a frame beyond its last
    # observation. Full-clip static seeds have a much wider 99% envelope.
    support = np.asarray(cloud.duration,dtype=np.float64)*np.sqrt(-2*np.log(.05))
    first = stamps.searchsorted(cloud.time-support-1e-6)
    last = stamps.searchsorted(cloud.time+support+1e-6, side="right")-1
    spacing = np.diff(stamps)
    uniform = len(spacing) and np.allclose(spacing,spacing[0],rtol=1e-5,atol=1e-10)
    if uniform:
        step = (stamps[-1]-stamps[0])/(len(stamps)-1)
        midpoint = (cloud.time.astype(np.float64)-stamps[0])/step
        half = np.rint(midpoint*2)*.5
        midpoint = np.where(np.isclose(midpoint,half,rtol=1e-7,atol=1e-6),half,midpoint)
        reference = (midpoint*(3/(len(stamps)-1))).astype(np.float32)*(len(stamps)-1)/3
        times = range(len(stamps))
    else:
        step, reference, times = 1., cloud.time, stamps
    rates = (cloud.velocity*step).astype(np.float32) if np.any(cloud.velocity) else None
    kernel = None
    if voxel is not None:
        try:
            import torch
            from synth_initialization_cuda import frame_knn3
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > count*100+256*1024**2:
                kernel = frame_knn3
        except ImportError:
            pass
    if kernel is not None:
        def upload(values):
            return torch.as_tensor(np.ascontiguousarray(values),device="cuda")
        xyz, begin, end = map(upload,(cloud.xyz,first,last))
        totals, observations = upload(sums), upload(seen)
        if rates is not None:
            motion, center = upload(rates), upload(reference)
    for frame, stamp in enumerate(times):
        if kernel is None:
            active = np.flatnonzero((first<=frame)&(last>=frame))
            if len(active)<4: continue
            points = cloud.xyz[active]
            if rates is not None:
                points = points+rates[active]*(stamp-reference[active]).astype(np.float32)[:,None]
            distances,_ = cKDTree(points).query(points,k=4,workers=workers)
            sums[active] += np.mean(distances[:,1:]**2,axis=1)
            seen[active] += 1
            continue
        active = torch.nonzero((begin<=frame)&(end>=frame)).flatten()
        if len(active)<4: continue
        points = xyz[active]
        if rates is not None:
            points = points+motion[active]*(float(stamp)-center[active])[:,None]
        query = torch.arange(len(active),device="cuda",dtype=torch.int32)
        safe = float(points.abs().max())/((1 << 19)-1)
        for width in (2*voxel,6*voxel):
            if not len(query): break
            mean, solved = kernel(points,query,max(safe,width))
            totals[active[query[solved].long()]] += mean[solved]
            query = query[~solved]
        if len(query):
            pts, rows = points.cpu().numpy(), query.cpu().numpy()
            distances,_ = cKDTree(pts).query(pts[rows],k=4,workers=1)
            totals[active[query.long()]] += upload(np.mean(distances[:,1:]**2,axis=1))
        observations[active] += 1
    if kernel is not None:
        variance = (totals/observations.clamp_min(1)).cpu().numpy()
    else:
        variance = sums/np.maximum(seen,1)
    return np.sqrt(np.maximum(variance,1e-7).astype(np.float32))
