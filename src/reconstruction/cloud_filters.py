"""Apply the reconstruction depth-edge test to older saved owner clouds."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import shutil

import numpy as np

from dense_archive import DenseReconstructionWriter, iter_dense_frames, read_dense_header, read_timed_header
from depth_output import DepthOutput
from trajectory_init import OwnerFrame


def filter_archived_edges(source, output, relative):
    from dense import capture_masks, subframe_grid, synchronized_views

    source, output = Path(source), Path(output)
    if not np.isfinite(relative) or relative < 0 or source.resolve() == output.resolve():
        raise ValueError("Invalid cloud filter settings")
    entries, _, _, _ = read_dense_header(source)
    if not entries:
        raise ValueError("This cloud contains no saved dense frames")
    if relative == 0:
        with NamedTemporaryFile(dir=output.parent, delete=False) as pending:
            path = Path(pending.name)
        try:
            shutil.copyfile(source, path)
            os.replace(path, output)
        finally:
            path.unlink(missing_ok=True)
        return

    frames, _, calibrations, times = synchronized_views(source, True, "frame-index")
    masks = capture_masks(source, frames)
    _, (width, height) = subframe_grid(frames, calibrations, None, masks)
    groups = {index: views for index, _, _, _, views, *_ in read_timed_header(source)}
    by_stamp = {float(np.median([times[i] for i, _ in frame])): [i for i, _ in frame] for frame in frames}
    # Only the geometry of this image is needed. Retain the archived point colors.
    image = np.broadcast_to(np.uint8(0), (height, width, 3))
    depths = DepthOutput(output, masks, internal=True)
    writer = DenseReconstructionWriter(source, output)
    count = 0
    try:
        for entry, (stamp, xyz, rgb, velocity) in zip(entries, iter_dense_frames(source)):
            views = groups.get(entry[0]) or by_stamp.get(stamp)
            if not views:
                raise ValueError(f"No matching camera group for dense frame {entry[0]}")
            cameras = np.array([calibrations[i] for i in views])
            poses = cameras[:, 4:].reshape(-1, 3, 4)
            intrinsics = np.repeat(np.eye(3)[None], len(views), axis=0)
            intrinsics[:, 0, 0], intrinsics[:, 1, 1], intrinsics[:, 0, 2], intrinsics[:, 1, 2] = cameras[:, :4].T
            uv = np.broadcast_to(np.float32(np.nan), (len(xyz), len(views), 2))
            owners = OwnerFrame.from_tracks(
                stamp, xyz, uv, velocity, [image] * len(views), poses,
                np.array([times[i] - stamp for i in views]), [masks.get(i) for i in views],
                intrinsics=intrinsics, track_rgb=np.rint(rgb * 255), depth_edge_relative=relative,
                on_depth=lambda camera, w, h, x, y, z: depths.owners(views[camera], w, h, x, y, z))
            writer.write_frame(entry[0], owners)
            count += len(owners.xyz)
            print(f"Filtered frame {entry[0] + 1}: {len(owners.xyz)} of {len(xyz)} points", flush=True)
        if not count:
            raise ValueError("No points survived the depth-edge filter")
        writer.write_depths(depths, relative)
        writer.finish()
    finally:
        writer.discard()
        depths.discard()
