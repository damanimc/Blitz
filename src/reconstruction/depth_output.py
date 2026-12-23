"""Save camera-space depth on the prepared training grid."""
import json

import cv2
import numpy as np


DEFAULT_DEPTH_EDGE_RELATIVE = 0.
_DEPTH_NEIGHBORHOOD = np.ones((3, 3), np.uint8)


def depth_edge_mask(depth, relative, pixels=None):
    """Find discontinuities on a 3x3 neighborhood of valid camera-space depth."""
    nearest = cv2.erode(np.where(depth > 0, depth, np.finfo(np.float32).max), _DEPTH_NEIGHBORHOOD)
    farthest = cv2.dilate(depth, _DEPTH_NEIGHBORHOOD)
    if pixels is not None:
        depth, nearest, farthest = depth[pixels], nearest[pixels], farthest[pixels]
    return (farthest - nearest) > relative * depth


def pfm_header(width, height):
    return f"Pf\n{width} {height}\n-1.0\n".encode("ascii")


class DepthOutput:
    def __init__(self, manifest, masks, internal=False, memory_limit_bytes=2 * 1024**3):
        self.folder = manifest.with_suffix(".depth")
        self.masks = masks
        self.internal = internal
        self.memory_limit_bytes = memory_limit_bytes if internal else 0
        self._memory = {}
        self._memory_bytes = 0
        self._folder_created = False
        self.views = {}
        if not internal:
            self.folder.mkdir()
            self._folder_created = True

    def _ensure_folder(self):
        if not self._folder_created:
            self.folder.mkdir(exist_ok=True)
            self._folder_created = True

    def path(self, index):
        return self.folder / f"{index:06d}.pfm"

    def write(self, index, depth):
        height, width = depth.shape
        self.views[index] = (width, height)
        if self.internal and (index in self._memory or self._memory_bytes + height * width * 4 <= self.memory_limit_bytes):
            safe = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0)
            arr = np.ascontiguousarray(safe, dtype=np.float32)
            if index not in self._memory:
                self._memory_bytes += arr.nbytes
            self._memory[index] = arr
            return
        self._ensure_folder()
        path = self.path(index)
        with path.open("wb") as stream:
            stream.write(pfm_header(width, height))
            np.ascontiguousarray(depth[::-1], dtype="<f4").tofile(stream)

    def owners_dense(self, index, depth):
        if not depth.any():
            return
        height, width = depth.shape
        if index not in self.views:
            self.write(index, depth)
            return
        if self.views[index] != (width, height):
            raise ValueError(f"Depth grid changed between camera batches for view {index}")
        if index in self._memory:
            prev = self._memory[index]
            safe = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0)
            incoming = safe
            mask = incoming > 0
            if mask.any():
                p = prev[mask]
                inc = incoming[mask]
                prev[mask] = np.where(p > 0, np.minimum(p, inc), inc)
            return
        prev = self.mapped(index)
        mask = depth > 0
        if mask.any():
            p = prev[mask]
            inc = depth[mask]
            prev[mask] = np.where(p > 0, np.minimum(p, inc), inc)
            prev.flush()

    def owners(self, index, width, height, x, y, z):
        if not len(z):
            return
        if index not in self.views:
            depth = np.zeros((height, width), dtype=np.float32)
            depth[y, x] = z
            self.write(index, depth)
            return
        if self.views[index] != (width, height):
            raise ValueError(f"Depth grid changed between camera batches for view {index}")
        if index in self._memory:
            prev = self._memory[index]
            p = prev[y, x]
            prev[y, x] = np.where(p > 0, np.minimum(p, z), z)
            return
        # Overlapping camera batches can contribute different pixels to a common view.
        depth = self.mapped(index)
        previous = depth[y, x]
        depth[y, x] = np.where(previous > 0, np.minimum(previous, z), z)
        depth.flush()

    def mapped(self, index):
        if index in self._memory:
            return self._memory[index]
        width, height = self.views[index]
        return np.memmap(self.path(index), dtype="<f4", mode="r+",
                         offset=len(pfm_header(width, height)), shape=(height, width))[::-1]

    def measured(self, views):
        for view in views:
            height, width = view.depth.shape
            valid = view.valid & np.isfinite(view.depth) & (view.depth > 0)
            depth = np.where(valid, view.depth, 0).astype(np.float32, copy=False)
            # The imported grid's center can differ from the prepared RGB convention.
            shift = .5 - view.image_center / view.image_scale
            if np.any(np.abs(shift) > 1e-4):
                transform = np.eye(2, 3, dtype=np.float32)
                transform[:, 2] = shift
                flags = cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
                support = cv2.warpAffine(valid.astype(np.float32), transform, (width, height), flags=flags)
                depth = cv2.warpAffine(depth, transform, (width, height), flags=flags)
                depth[support <= .999] = 0
            mask = self.masks.get(view.index)
            if mask is not None:
                x = ((np.arange(width)+.5)*view.image_scale[0]).astype(np.intp)
                y = ((np.arange(height)+.5)*view.image_scale[1]).astype(np.intp)
                depth[~mask[y[:, None], x]] = 0
            if depth.any():
                self.write(view.index, depth)

    def persist_all(self, max_workers=8):
        self.internal = False
        if not self._memory:
            return
        from concurrent.futures import ThreadPoolExecutor
        self._ensure_folder()
        items = list(self._memory.items())

        def write_one(item):
            index, arr = item
            height, width = arr.shape
            path = self.path(index)
            with path.open("wb") as stream:
                stream.write(pfm_header(width, height))
                np.ascontiguousarray(arr[::-1], dtype="<f4").tofile(stream)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(write_one, items))
        self._memory.clear()
        self._memory_bytes = 0
        self.internal = False

    def records(self, output, depth_edge_relative):
        if depth_edge_relative:
            for index in list(self.views):
                depth = self.mapped(index)
                depth[depth_edge_mask(depth, depth_edge_relative)] = 0
                empty = not depth.any()
                del depth
                if empty:
                    self.path(index).unlink()
                    del self.views[index]
        if not self.views:
            raise ValueError("No depth pixels survived calibration, masks and filtering")
        for index in sorted(self.views):
            relative = self.path(index).relative_to(self.folder.parent).as_posix()
            output.write(f'depth {index} {json.dumps(relative, ensure_ascii=False)}\n')

    def discard(self):
        self._memory.clear()
        self._memory_bytes = 0
        if self._folder_created:
            for index in self.views:
                self.path(index).unlink(missing_ok=True)
            if self.folder.exists():
                self.folder.rmdir()
