"""Bound memory for long captures while retaining the full geometry before seed selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from trajectory_init import (InitSettings, OwnerFrame, Trajectories, correct_trajectory_interval,
                             retired_trajectories, trajectory_quotas)


class OwnerFrames:
    def __init__(self, parent, memory_limit=None):
        self.parent = parent
        self.memory_limit = memory_limit
        self.memory = []
        self.stamps = []
        self.points = 0
        self.memory_bytes = 0
        self.temporary = None

    @property
    def directory(self):
        return Path(self.temporary.name) if self.temporary is not None else None

    def __len__(self):
        return len(self.stamps)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index):
        if self.temporary is None:
            return self.memory[index]
        index = range(len(self))[index]
        with np.load(self.directory/f"frame-{index}.npz",allow_pickle=False) as arrays:
            return OwnerFrame(self.stamps[index],arrays["xyz"],arrays["rgb"],arrays["velocity"],
                              arrays.get("exposure_times"), motion_known=arrays.get("motion_known"))

    def write(self, index, frame):
        arrays = dict(xyz=frame.xyz,rgb=frame.rgb,velocity=frame.velocity)
        if frame.motion_known is not None:
            arrays["motion_known"] = frame.motion_known
        if frame.exposure_times is not None:
            arrays["exposure_times"] = frame.exposure_times
        np.savez(self.directory/f"frame-{index}.npz",**arrays)

    def append(self, frame):
        self.stamps.append(frame.time)
        self.points += len(frame.xyz)
        if self.temporary is None:
            self.memory.append(frame)
            self.memory_bytes += frame.xyz.nbytes+frame.rgb.nbytes+frame.velocity.nbytes
            if frame.motion_known is not None:
                self.memory_bytes += frame.motion_known.nbytes
            if frame.exposure_times is not None:
                self.memory_bytes += frame.exposure_times.nbytes
            if self.memory_limit is None or self.memory_bytes <= self.memory_limit:
                return
            self.temporary = TemporaryDirectory(prefix=".trajectory-",dir=self.parent)
            for index, previous in enumerate(self.memory):
                self.write(index,previous)
            self.memory.clear()
        else:
            self.write(len(self)-1,frame)

    def close(self):
        if self.temporary is not None:
            self.temporary.cleanup()


FIELDS = tuple(Trajectories.__dataclass_fields__)


def read_bucket(path, dtype):
    if path.is_file():
        return np.fromfile(path,dtype=dtype)
    return np.empty(0,dtype=dtype)


def merge_spooled(frames, voxel, step, limit, knn, empty_evidence=None,
                  dynamic_voxel_scale=1., static_voxel_scale=1., position_only=False, settings=InitSettings()):
    """Persist retired tracks by time interval, then apply KNN and the global seed quota."""
    directory = frames.directory
    stamps = np.asarray(frames.stamps)
    boundaries = (stamps[1:]+stamps[:-1])*.5
    buckets = [directory/f"tracks-{index}.bin" for index in range(len(stamps))]
    for path in buckets:
        path.unlink(missing_ok=True)
    merged = 0
    started = perf_counter()
    for chunk in retired_trajectories(frames,voxel,step,empty_evidence,
                                      dynamic_voxel_scale,static_voxel_scale,position_only,settings):
        if not len(chunk.time):
            continue
        arrays = [getattr(chunk,name) for name in FIELDS]
        if not merged:
            dtype = np.dtype([(name, arr.dtype, arr.shape[1:]) for name,arr in zip(FIELDS,arrays)]
                             + [("sequence",np.int64)])
        rows = np.empty(len(chunk.time),dtype=dtype)
        for name,array in zip(FIELDS,arrays):
            rows[name] = array
        rows["sequence"] = np.arange(merged,merged+len(rows),dtype=np.int64)
        merged += len(rows)
        groups = np.searchsorted(boundaries,chunk.time,side="left")
        order = np.argsort(groups,kind="stable")
        ends = np.flatnonzero(np.diff(groups[order]))+1
        for selected in np.split(order,ends):
            with buckets[groups[selected[0]]].open("ab") as stream:
                rows[selected].tofile(stream)
    if not merged:
        raise ValueError("No verified trajectories to merge")
    merge_seconds = perf_counter()-started
    started = perf_counter()
    counts = []
    corrected = attached = 0
    current = frames[0] if knn else None
    for index,path in enumerate(buckets):
        rows = read_bucket(path,dtype)
        if knn and index+1 < len(buckets):
            following = frames[index+1]
            cloud = Trajectories(*(rows[name] for name in FIELDS))
            order = np.argsort(cloud.time,kind="stable")
            moving_ids = order[np.linalg.norm(cloud.velocity[order]*step,axis=1) >= .4*voxel]
            changed, updated = correct_trajectory_interval(
                cloud,moving_ids,current,following,voxel/.651134)
            corrected += changed
            attached += updated
            if updated:
                rows.tofile(path)
            current = following
        moving = int(np.count_nonzero(
            np.linalg.norm(rows["velocity"]*step,axis=1) >= .4*voxel
            if empty_evidence is not None else np.any(rows["velocity"] != 0,axis=1)))
        counts.append((moving,len(rows)-moving))
    knn_seconds = perf_counter()-started

    counts = np.asarray(counts,dtype=np.int64)
    totals = counts.sum(axis=0)
    quota = trajectory_quotas(int(totals[0]),int(totals[1]),limit)
    samples = [np.arange(take,dtype=np.int64)*int(count)//take if take else np.empty(0,dtype=np.int64)
               for take,count in zip(quota,totals)]
    prefix = np.vstack((np.zeros(2,dtype=np.int64),np.cumsum(counts,axis=0)))
    selected = []
    for index,path in enumerate(buckets):
        local = []
        for group, choices in enumerate(samples):
            start, end = np.searchsorted(choices,prefix[index:index+2,group])
            local.append(choices[start:end]-prefix[index,group])
        if not any(len(ids) for ids in local):
            continue
        rows = read_bucket(path,dtype)
        order = np.argsort(rows["time"],kind="stable")
        moving = (np.linalg.norm(rows["velocity"][order]*step,axis=1) >= .4*voxel
                  if empty_evidence is not None else np.any(rows["velocity"][order] != 0,axis=1))
        chosen = np.concatenate((order[moving][local[0]],order[~moving][local[1]]))
        selected.append(rows[chosen])
    seeds = np.concatenate(selected)
    by_sequence = np.argsort(seeds["sequence"],kind="stable")
    cloud = Trajectories(*(seeds[name][by_sequence] for name in FIELDS))
    return cloud,merged,int(totals[0]),corrected,attached,merge_seconds,knn_seconds
