# K-nearest-neighbor post-processing helpers.
"""Recovered P09 KNN correction, isolated from the production initializer.

Inputs are owner-aligned xyz, per-frame velocity, RGB in [0,1], and visible
support.  Call after trajectory merge.  No mutation of input or project data.
"""
import numpy as np
from scipy.spatial import cKDTree

def correct_owner_velocity(x, velocity, rgb, support, next_x, next_rgb, next_support, scale=1.):
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid spatial scale')
    x=np.asarray(x); velocity=np.asarray(velocity,dtype=np.float32); rgb=np.asarray(rgb,dtype=np.float32)
    nx=np.asarray(next_x); nrgb=np.asarray(next_rgb,dtype=np.float32)
    support=np.asarray(support,dtype=bool); ns=np.asarray(next_support,dtype=bool)
    if x.shape!=velocity.shape or x.shape!=rgb.shape or nx.shape!=nrgb.shape or x.ndim!=2 or x.shape[1]!=3 or len(support)!=len(x) or len(ns)!=len(nx):
        raise ValueError('Owner arrays are missing or not aligned')
    if not all(np.isfinite(a).all() for a in (x,velocity,rgb,nx,nrgb)):
        raise ValueError('Nonfinite owner inputs')
    result=velocity.copy(); changed=np.zeros(len(x),dtype=bool)
    ids = np.flatnonzero(support & (np.linalg.norm(velocity,axis=1) > .1*scale))
    if not len(nx) or not len(ids):
        return result,changed
    tree = cKDTree(nx)
    ranks = list(range(1,min(8,len(nx))+1))
    radius, displacement_limit = 2.*scale, 5.*scale
    # Limit the distance and index buffers to 32 MiB per block. The first
    # eligible rank is the old argmin, including ties in the same query order.
    block_size = 262_144
    for start in range(0,len(ids),block_size):
        rows = ids[start:start+block_size]
        distance,neighbors = tree.query(x[rows]+velocity[rows],k=ranks,
                                        distance_upper_bound=radius,workers=8)
        pending = np.arange(len(rows))
        for rank in range(len(ranks)):
            pending = pending[distance[pending,rank] < radius]
            if not len(pending):
                break
            targets = neighbors[pending,rank]
            sources = rows[pending]
            supported = ns[targets]
            source_ids,target_ids = sources[supported],targets[supported]
            same_color = np.abs(rgb[source_ids]-nrgb[target_ids]).mean(axis=1) < 45/255
            source_ids,target_ids = source_ids[same_color],target_ids[same_color]
            delta = nx[target_ids]-x[source_ids]
            close = np.linalg.norm(delta,axis=1) < displacement_limit
            accepted = source_ids[close]
            result[accepted] = delta[close]
            changed[accepted] = True
            pending = pending[~changed[sources]]
    return result,changed

def attach_frame(seed_xyz, seed_velocity, seed_rgb, seed_time, frame, frame_count, owner_xyz, original_velocity, corrected_velocity, owner_rgb, owner_support, scale=1.):
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid spatial scale')
    x=np.asarray(seed_xyz);v=np.asarray(seed_velocity);rgb=np.asarray(seed_rgb);ts=np.asarray(seed_time).reshape(-1)
    ox=np.asarray(owner_xyz);ov=np.asarray(original_velocity);cv=np.asarray(corrected_velocity);oc=np.asarray(owner_rgb);support=np.asarray(owner_support,dtype=bool)
    if frame_count<2 or not 0<=frame<frame_count-1:raise ValueError('Invalid capture frame')
    if x.shape!=v.shape or x.shape!=rgb.shape or len(ts)!=len(x) or ox.shape!=ov.shape or ox.shape!=cv.shape or ox.shape!=oc.shape or len(support)!=len(ox):raise ValueError('Input arrays are missing or not aligned')
    step=3./(frame_count-1); choice=np.rint(ts/step).astype(np.int64).clip(0,frame_count-1)
    speed=np.linalg.norm(v,axis=1)*step; ids=np.flatnonzero((speed>=.4*scale)&(choice==frame))
    candidates=np.flatnonzero((np.linalg.norm(cv-ov,axis=1)>1e-6)&support)
    out=v.copy();matched=np.zeros(len(v),bool)
    if not len(ids) or not len(candidates):return out,matched
    pos=x[ids]+v[ids]*(frame*step-ts[ids])[:,None]; k=min(8,len(candidates))
    d,ii=cKDTree(ox[candidates]).query(pos,k=k,distance_upper_bound=.65*scale,workers=-1)
    if k==1:d=d[:,None];ii=ii[:,None]
    cand=candidates[np.minimum(ii,len(candidates)-1)];diff=np.abs(rgb[ids,None]-oc[cand]).mean(axis=2)
    dv=np.linalg.norm(ov[cand]-v[ids,None]*step,axis=2)
    keep=(d<.65*scale)&(diff<45/255)&(dv<np.maximum(.4*scale,speed[ids,None]*.75))
    score=np.where(keep,d,np.inf);pick=score.argmin(axis=1);rows=np.arange(len(ids));ok=np.isfinite(score[rows,pick])
    accepted=ids[ok];target=cand[rows,pick][ok];out[accepted]=cv[target]/step;matched[accepted]=True
    return out,matched
