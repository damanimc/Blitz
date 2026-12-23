"""Sparse adaptation of Studio's calibrated multi-view depth-normal initialization."""
import numpy as np


def unit(vectors):
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(length, 1e-8)


def vote(view, points, scale):
    rays, z = view.project(points)
    h, w = view.depth.shape
    inside = ((z > .001) & np.isfinite(rays).all(axis=1) & (rays[:,0] >= 0) &
              (rays[:,0] < w) & (rays[:,1] >= 0) & (rays[:,1] < h))
    ids = np.flatnonzero(inside)
    if not len(ids):
        return ids, np.empty((0,3),np.float32), np.empty(0,np.float32)
    x,y = np.rint(rays[ids]).astype(np.int32).T
    interior = (x > 0) & (x < w-1) & (y > 0) & (y < h-1)
    ids,x,y = ids[interior],x[interior],y[interior]
    depth = view.depth
    valid = view.valid
    measured = valid[y,x] & valid[y,x-1] & valid[y,x+1] & valid[y-1,x] & valid[y+1,x]
    ids,x,y = ids[measured],x[measured],y[measured]
    samples = np.stack((depth[y,x],depth[y,x-1],depth[y,x+1],depth[y-1,x],depth[y+1,x]))
    tolerance = np.maximum(.03*z[ids],2*scale[ids])
    residual = np.abs(samples[0]-z[ids])
    good = (residual <= tolerance) & (np.ptp(samples,axis=0) <= .05*samples[0])
    ids,x,y = ids[good],x[good],y[good]
    _,left,right,top,bottom = samples[:,good]
    fx,fy = view.focal
    xx,yy = x.astype(np.float32)-view.center[0],y.astype(np.float32)-view.center[1]
    dzx,dzy = right-left,bottom-top
    dx = np.column_stack(((xx*dzx+right+left)/fx,yy*dzx/fy,dzx))
    dy = np.column_stack((xx*dzy/fx,(yy*dzy+bottom+top)/fy,dzy))
    raw = np.cross(dx,dy) @ view.rotation
    length = np.linalg.norm(raw,axis=1)
    normal = unit(raw)
    ray = unit(points[ids]+view.translation@view.rotation)
    cosine = np.einsum("ij,ij->i",normal,ray)
    weight = cosine**2*np.exp(-residual[good]/np.maximum(tolerance[good],1e-8))
    weight = np.where((length > 1e-8)&np.isfinite(weight),weight,0.)
    return ids,normal,weight


def seed_normals(seeds, views, chunk=32768):
    """Fuse sign-independent orientation votes without constructing whole normal images."""
    result = np.zeros((len(seeds),3),np.float32)
    for start in range(0,len(seeds),chunk):
        selected = seeds[start:start+chunk]
        points,scale = selected["xyz"],selected["scale"]
        tensor = np.zeros((len(points),3,3),np.float32)
        weight_sum = np.zeros(len(points),np.float32)
        strongest = np.zeros_like(weight_sum)
        direction = np.zeros_like(points)
        for view in views:
            ids,normal,weight = vote(view,points,scale)
            tensor[ids] += (weight[:,None]*normal)[:,:,None]*normal[:,None,:]
            weight_sum[ids] += weight
            better = weight > strongest[ids]
            direction[ids[better]] = normal[better]
            strongest[ids] = np.maximum(weight,strongest[ids])
        for _ in range(8):
            direction = unit(np.einsum("ijk,ik->ij",tensor,direction))
        value = np.einsum("ij,ijk,ik->i",direction,tensor,direction)
        accepted = (weight_sum > 1e-6) & (value >= .7*weight_sum)
        result[start:start+len(points)][accepted] = direction[accepted]
    return result
