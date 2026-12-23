"""Exercise reversible full-cloud filtering on saved observations and older owner archives."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import cv2
    import numpy as np
    import torch
    import scipy
except ImportError:
    raise SystemExit(77)

sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
import dense
from dense_archive import DenseReconstructionWriter, iter_dense_frames
from subframe import Tracks
from trajectory_init import OwnerFrame


def check(folder, legacy):
    source = folder / "dataset.json"
    raw = folder / "dense.bin"
    filtered = folder / "filtered.bin"
    views = []
    for frame in range(2):
        for camera in range(3):
            name = f"{frame}-{camera}.png"
            cv2.imwrite(str(folder / name), np.full((32, 32, 3), 120, np.uint8))
            pose = np.eye(4)[:3].copy()
            pose[0, 3] = camera * .125
            views.append(dict(image=name, time=float(frame), held_out=False, intrinsics=[16, 16, 16, 16],
                              world_to_camera=pose.flatten().tolist()))
    source.write_text(json.dumps(dict(format="dataset", version=1, capture_fps=30, frame_interval=1, views=views)))
    y, x = np.mgrid[-8:8, -8:8]
    z = np.where(x.ravel() > 0, 4, 2)
    xyz = np.column_stack((x.ravel()*z/16, y.ravel()*z/16, z)).astype("f")
    uv = np.stack([(xyz[:, :2] + [c*.125, 0])/xyz[:, 2, None]*16 + 16 for c in range(3)], axis=1).astype("f")
    color = np.full(xyz.shape, 120, np.uint8)
    tracks = Tracks(*(torch.from_numpy(t) for t in (xyz, np.zeros_like(xyz), uv, np.zeros(len(xyz), "f"),
                                                    np.full(len(xyz), 3, np.int16), color)))
    writer = DenseReconstructionWriter(source, raw)
    if not legacy:
        writer.filter_settings = dict(grid=[32, 32], method="ufm", subframe_fps=30, frame_step=1,
                                      exposure_selection="frame-index", max_exposure_groups=0, max_matches=0,
                                      stride=1, subframe_motion="6dof", spatial_neighbors=0, max_exposure_gap_ms=0,
                                      seed_selection="support", save_depth=1)
    for frame in range(2):
        if not legacy:
            writer.write_filter_batch([(frame*3+c, None) for c in range(3)], tracks)
        writer.write_frame(frame, OwnerFrame(frame, xyz, color/255., np.zeros_like(xyz)))
    writer.finish()
    original = raw.read_bytes()
    counts = []
    for edge in (0, .04, 0):
        sys.argv = ["dense.py", str(raw), str(filtered), "--filter-cloud", str(raw),
                    "--depth-edge-relative", str(edge), "--cross-view-filter", "0", "--verify-depth-color", "0"]
        dense.main()
        counts.append([len(points) for _, points, _, _ in iter_dense_frames(filtered)])
    assert counts[0] == counts[2] and all(0 < b < a for a, b in zip(counts[0], counts[1])), counts
    if not legacy:
        for mode in ("1", "2"):
            sys.argv = ["dense.py", str(raw), str(filtered), "--filter-cloud", str(raw),
                        "--verify-depth-color", mode, "--cross-view-filter", "1"]
            dense.main()
            assert all(len(points) for _, points, _, _ in iter_dense_frames(filtered))
    assert raw.read_bytes() == original


def check_owner_precision(folder):
    source = folder / "dataset.json"
    source.write_text('{"format":"dataset","version":1,"views":[]}')
    path = folder / "precision.bin"
    xyz = np.array([[1, 2, 3], [1, 2, 3], [1.00001, 2, 3]], np.float32)
    rgb = np.array([[.11, .22, .33], [.12, .23, .34], [.13, .24, .35]], np.float32)
    velocity = np.array([[0, 0, 0], [1e-7, 0, 0], [0, .2, 0]], np.float64)
    times = np.array([.5, .500001, .500002], np.float64)
    writer = DenseReconstructionWriter(source, path)
    known = np.array([True, False, True])
    camera = np.array([0, 3, 1], np.uint16)
    writer.write_frame(0, OwnerFrame(.5, xyz, rgb, velocity, times, motion_known=known, camera=camera))
    writer.finish()
    stamp, *arrays = next(iter_dense_frames(path, exposure=True, evidence=True))
    assert stamp == .5
    actual_xyz, actual_rgb, actual_vel, actual_times, actual_known, actual_camera = arrays
    np.testing.assert_array_equal(actual_xyz, xyz)
    np.testing.assert_array_equal(actual_times, times)
    np.testing.assert_array_equal(actual_known, known)
    np.testing.assert_array_equal(actual_camera, camera)
    # BDF3 compact archive stores rgb as uint8 and velocity as float16.
    np.testing.assert_allclose(actual_rgb, rgb, atol=0.5 / 255.0 + 1e-6, rtol=0.0)
    np.testing.assert_allclose(actual_vel, velocity.astype(np.float16).astype(np.float32), atol=0.0, rtol=0.0)


with TemporaryDirectory() as folder:
    check_owner_precision(Path(folder))
    check(Path(folder), True)
    if torch.cuda.is_available():
        check(Path(folder), False)
