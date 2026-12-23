"""Non-destructive KNN-after velocity correction sidecar generator (init.knn.bin)."""
import argparse
from pathlib import Path
import time
import numpy as np

from dense_archive import (
    iter_dense_frames,
    read_dense_header,
    read_init_trajectories,
    write_knn_correction,
)
from trajectory_init import (
    OwnerFrame,
    attach_frame,
    correct_owner_velocity_fast,
    estimate_voxel,
)


def compute_knn_correction(init_path: Path, dense_path: Path, output_path: Path) -> tuple[int, int]:
    started = time.perf_counter()
    doc, xyz, rgb, velocity, times, durations, _ = read_init_trajectories(init_path)
    seed_count = len(xyz)
    if seed_count == 0:
        write_knn_correction(output_path, 0, np.empty((0,), np.uint32), np.empty((0, 3), np.float32))
        return 0, 0

    orig_vel = velocity.copy()

    entries = read_dense_header(dense_path)[0]
    if len(entries) < 2:
        write_knn_correction(output_path, seed_count, np.empty((0,), np.uint32), np.empty((0, 3), np.float32))
        print(f"KNN-after correction: fewer than 2 dense frames; wrote 0 overrides to {output_path}", flush=True)
        return 0, 0

    stamps = np.asarray([float(e[1]) for e in entries], dtype=np.float64)
    moving = np.any(velocity != 0, axis=1)
    if not moving.any():
        write_knn_correction(output_path, seed_count, np.empty((0,), np.uint32), np.empty((0, 3), np.float32))
        print(f"KNN-after correction: no moving trajectories; wrote 0 overrides to {output_path}", flush=True)
        return 0, 0

    b6 = doc.get("blitz_6dof") or {}
    voxel = float(b6.get("occupancy_voxel_size") or 0.0)

    order = np.argsort(times, kind="stable")
    boundaries = np.searchsorted(times[order], (stamps[1:] + stamps[:-1]) * 0.5, side="right")
    counts = np.concatenate(([0], boundaries, [len(order)]))

    frame_iter = iter_dense_frames(dense_path)
    prev_item = next(frame_iter, None)
    if prev_item is None:
        write_knn_correction(output_path, seed_count, np.empty((0,), np.uint32), np.empty((0, 3), np.float32))
        return 0, 0
    current = OwnerFrame(prev_item[0], prev_item[1], prev_item[2], prev_item[3])
    if voxel <= 0.0:
        voxel = estimate_voxel([current], 200000)
    scale = voxel / 0.651134

    total_owners = 0
    total_attached = 0
    for i, nxt_item in enumerate(frame_iter):
        following = OwnerFrame(nxt_item[0], nxt_item[1], nxt_item[2], nxt_item[3])
        dt = float(following.time - current.time)
        ids = order[counts[i] : counts[i + 1]]
        ids = ids[moving[ids]]
        if dt > 0.0 and len(ids) and len(current.xyz) and len(following.xyz):
            support = np.ones(len(current.xyz), dtype=bool)
            next_support = np.ones(len(following.xyz), dtype=bool)
            original = current.velocity * dt
            corrected, changed = correct_owner_velocity_fast(
                current.xyz, original, current.rgb, support,
                following.xyz, following.rgb, next_support,
                scale=scale,
            )
            c_cnt = int(changed.sum())
            total_owners += c_cnt
            if c_cnt > 0:
                units = dt / 3.0
                updated, matched = attach_frame(
                    xyz[ids], velocity[ids] * units, rgb[ids],
                    (times[ids] - current.time) / units, 0, 2,
                    current.xyz, original, corrected,
                    current.rgb, support, scale=scale,
                )
                vel_new = updated / units
                matched &= np.all(np.isfinite(vel_new) & (np.abs(vel_new) <= 65504.0), axis=1)
                if matched.any():
                    velocity[ids[matched]] = vel_new[matched]
                    total_attached += int(matched.sum())
        current = following

    diff_mask = np.any(velocity != orig_vel, axis=1)
    changed_indices = np.flatnonzero(diff_mask).astype(np.uint32)
    changed_vels = velocity[changed_indices].astype(np.float32)
    written = write_knn_correction(output_path, seed_count, changed_indices, changed_vels)
    elapsed = time.perf_counter() - started
    print(
        f"KNN-after correction: {written} trajectories updated ({total_owners} owner corrections, "
        f"{total_attached} attachments) saved to {output_path} in {elapsed:.2f} s",
        flush=True,
    )
    return total_owners, written


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute non-destructive KNN-after velocity correction sidecar")
    parser.add_argument("init_archive", type=Path, help="Original init.bin (not modified)")
    parser.add_argument("dense_archive", type=Path, help="Dense reconstruction archive (dense.bin)")
    parser.add_argument("output", type=Path, help="Output KNN correction sidecar (init.knn.bin)")
    args = parser.parse_args()
    compute_knn_correction(args.init_archive, args.dense_archive, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
