"""Replay the desktop video pipeline (camera poses -> capture preparation -> dense) and time every stage.

The command sequence mirrors Workspace::advance_photo_reconstruction, start_preparation and
start_dense_reconstruction for a saved .blitz project whose videos are already synchronized.

    python tools/bench_pipeline.py PROJECT.blitz OUTPUT_DIR [--stages pose,prepare,dense]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def number(value):
    return repr(float(value))


def probe_fps(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout.strip()
    num, _, den = out.partition("/")
    return float(num) / float(den or 1)


class Runner:
    def __init__(self, out, verbose):
        self.out = out
        self.verbose = verbose
        self.timings = []
        self.log = (out / "bench.log").open("a", encoding="utf-8")

    def run(self, label, command, group):
        command = [str(part) for part in command]
        self.log.write(f"\n=== {label}\n{subprocess.list2cmdline(command)}\n")
        self.log.flush()
        started = time.perf_counter()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                text=True, encoding="utf-8", errors="replace")
        start_line = time.perf_counter()
        for line in proc.stdout:
            self.log.write(f"[{time.perf_counter()-start_line:8.2f}] {line}")
            self.log.flush()
            if self.verbose:
                sys.stdout.write(line)
        code = proc.wait()
        elapsed = time.perf_counter() - started
        self.log.write(f"=== {label} exit {code} in {elapsed:.3f} s\n")
        self.log.flush()
        self.timings.append({"stage": label, "group": group, "seconds": elapsed})
        print(f"{group:8s} {label:28s} {elapsed:8.2f} s", flush=True)
        if code:
            raise SystemExit(f"{label} failed with exit code {code}; see {self.out/'bench.log'}")
        return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", type=Path, default=ROOT / "build" / "windows-cuda")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--colmap", type=Path)
    parser.add_argument("--stages", default="pose,prepare,dense")
    parser.add_argument("--reuse", type=Path, help="Earlier run folder that supplies inputs for skipped stages")
    parser.add_argument("--dense-extra", default="", help="Extra reconstruct-dense arguments (space separated)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    project = json.loads(args.project.read_text(encoding="utf-8"))
    capture = project["capture"]
    reconstruction = project.get("reconstruction", {})
    dense = project.get("dense", {})
    videos = [Path(v) for v in capture["videos"]]
    stages = set(args.stages.split(","))
    engine = args.build / "engine"
    cli = engine / "blitz-cli.exe"
    python = args.python or Path(os.environ.get("BLITZ_PYTHON") or engine / "python" / "python.exe")
    if args.colmap:
        colmap = args.colmap
    else:
        colmap = shutil.which("colmap.exe")
        if not colmap:
            bat = shutil.which("COLMAP.bat")
            colmap = Path(bat).parent / "bin" / "colmap.exe"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(out, args.verbose)
    workspace = out / "dataset.reconstruction"
    images = workspace / "images"
    database = workspace / "database.db"
    sparse = workspace / "sparse"
    undistorted = workspace / "undistorted"
    dataset = out / "dataset.json"
    reuse = args.reuse.resolve() if args.reuse else None

    trim = bool(capture.get("trim"))
    clip_start, clip_end = capture["clip_start"], capture["clip_end"]
    sync_start, sync_end = capture["sync_start"], capture["sync_end"]
    calibration_times = capture["calibration_times"]
    rate = capture["fps"] if capture.get("override_fps") else probe_fps(videos[0])
    start = clip_start if trim else sync_start
    frames = max(1, round(((clip_end if trim else sync_end) - start) * rate))
    keyframes = []
    for part in range(1, 6):
        frame = frames * part // 6
        if not keyframes or keyframes[-1] != frame:
            keyframes.append(frame)

    total = time.perf_counter()
    if "pose" in stages:
        if workspace.exists():
            shutil.rmtree(workspace)
        images.mkdir(parents=True)
        sparse.mkdir()
        undistorted.mkdir()
        # Extraction: concurrent per-still FFmpeg job, matching Workspace::advance_photo_reconstruction.
        stills = []
        for camera, video in enumerate(videos):
            target = images / f"camera_{camera:03d}"
            target.mkdir()
            for frame in keyframes:
                camera_time = calibration_times[camera] - (sync_start + sync_end) * .5 + start + frame / rate
                stills.append({"video": str(video.resolve()), "seek": number(max(0., camera_time)),
                               "output": str((target / f"{frame:08d}.png").resolve())})
        stills_file = workspace / "calibration-keyframes.json"
        stills_file.write_text(json.dumps({"stills": stills}, indent=2), encoding="utf-8")
        runner.run("extract keyframes", [cli, "extract-stills", stills_file], "pose")

        sources = {}
        for camera, video in enumerate(videos):
            for frame in keyframes:
                sources[f"camera_{camera:03d}/{frame:08d}.png"] = str(video.resolve())
        source_file = workspace / "camera-metadata-sources.json"
        source_file.write_text(json.dumps(sources, indent=2), encoding="utf-8")
        models = {0: "SIMPLE_RADIAL", 1: "PINHOLE", 2: "OPENCV"}[reconstruction.get("video_camera_model", 0)]
        env_file = Path(os.environ.get("LOCALAPPDATA", "")) / "Blitz" / "environment.json"
        env_cfg = json.loads(env_file.read_text(encoding="utf-8-sig")) if env_file.is_file() else {}
        model_root = Path(env_cfg["ufm_weights"]).parent if env_cfg.get("ufm_weights") else Path()
        weights = Path(os.environ.get("BLITZ_LOMA_WEIGHTS") or (model_root / "LoMa" / "loma_B128.pth"))
        engines = Path(os.environ.get("BLITZ_LOMA_ENGINES") or (model_root / "trt-loma-v1"))
        features = 2048 if reconstruction.get("features", 5000) == 5000 else reconstruction["features"]
        command = [cli, "loma-correspondences", images, database, "--python", python,
                   "--camera-model", models, "--features", features,
                   "--pairs", "sequential" if reconstruction.get("matching") == 1 else "exhaustive",
                   "--metadata-sources", source_file]
        if weights.is_file() and engines.is_dir():
            command += ["--loma-weights", weights, "--loma-trt-cache", engines]
        runner.run("loma correspondences", command, "pose")
        runner.run("rig mapping", [python, "-B", engine / "loma_pose.py", "--rig-map", database, images, sparse,
                                   len(videos) * len(keyframes)], "pose")
        registered = max((p for p in sparse.iterdir() if p.is_dir()), key=lambda p: (p / "images.bin").stat().st_size)
        command = [python, "-B", engine / "loma_pose.py", "--select-rig", registered, workspace / "rig-selection.json",
                   repr(rate), frames]
        for camera, video in enumerate(videos):
            command += [video, number(calibration_times[camera] - (sync_start + sync_end) * .5 + start)]
        runner.run("rig validation", command, "pose")
        runner.run("undistortion", [python, "-B", engine / "loma_pose.py", "--undistort-model",
                                    registered, undistorted], "pose")
        command = [cli, "capture-from-colmap", "--undistorted-model", undistorted / "sparse",
                   workspace / "capture.json", "--source-model", registered]
        if (workspace / "rig-selection.json").is_file():
            command += ["--rig-selection", workspace / "rig-selection.json"]
        runner.run("capture calibration", command + videos, "pose")
    elif reuse is not None and not workspace.exists() and "prepare" in stages:
        shutil.copytree(reuse / "dataset.reconstruction", workspace)

    if "prepare" in stages:
        for stale in (dataset, out / "dataset.frames"):
            if stale.is_dir():
                shutil.rmtree(stale)
            elif stale.exists():
                stale.unlink()
        midpoint = (sync_start + sync_end) * .5
        offsets = ",".join(number(0. if i == 0 else midpoint - t) for i, t in enumerate(calibration_times))
        command = [cli, "prepare", workspace / "capture.json", dataset, "--sync", "manual", "--offsets", offsets,
                   "--start", number(clip_start if trim else sync_start), "--end", number(clip_end if trim else sync_end)]
        if capture.get("override_fps"):
            command += ["--fps", capture["fps"]]
        if capture.get("resolution_index", 0) > 0:
            command += ["--resolution-divisor", 1 << capture["resolution_index"]]
        if capture.get("png"):
            command += ["--frame-format", "png"]
        if capture.get("clock"):
            command += ["--capture-clock", "1"]
        if capture.get("hold_out"):
            command += ["--holdout", capture["holdout"]]
        runner.run("prepare frames", command, "prepare")
    elif reuse is not None and not dataset.exists():
        # Dense output must sit beside the dataset; link the earlier frames instead of copying.
        shutil.copy2(reuse / "dataset.json", dataset)
        frames_dir = out / "dataset.frames"
        if not frames_dir.exists():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(frames_dir), str(reuse / "dataset.frames")],
                           check=True, capture_output=True)

    if "dense" in stages:
        destination = out / "dense.bin"
        method = dense.get("method", 5)
        if method < 0:
            method = 5
        if method not in (4, 5):
            raise SystemExit("The benchmark replays timed UFM dense reconstruction (methods 4 and 5)")
        env_file = Path(os.environ.get("LOCALAPPDATA", "")) / "Blitz" / "environment.json"
        env = json.loads(env_file.read_text(encoding="utf-8-sig")) if env_file.is_file() else {}
        preset_980 = method == 4
        weights = dense.get("ufm_weights") or (env.get("ufm_weights") if preset_980 else env.get("ufm_weights_560"))
        local_ufm = bool(weights) and (Path(weights) / "config.json").is_file()
        trt_cache = dense.get("trt_cache") or env.get("trt_cache")
        command = [cli, "reconstruct-dense", dataset, destination, "--python", python, "--method", "ufm",
                   "--preset", "980" if preset_980 else "560", "--roma-setting", "precise",
                   "--frame-step", dense.get("frame_step", 1), "--overwrite", "1"]
        if dense.get("roma_refine"):
            command += ["--roma-refine", "1"]
        if local_ufm:
            command += ["--ufm-weights", weights]
        command += ["--calibrate-colors", int(dense.get("calibrate_colors", True)),
                    "--verify-depth-color", dense.get("verify_depth_color", 1),
                    "--owner-projection", "projected" if dense.get("projected_ownership", True) else "measured",
                    "--cross-view-filter", int(dense.get("cross_view_filter", False)),
                    "--subframe-fps", "auto",
                    "--exposure-selection", "frame-index" if dense.get("exposure_selection", 1) else "nearest",
                    "--subframe-motion", ("6dof", "temporal-knn", "static")[dense.get("motion", 0)]]
        if dense.get("spatial_neighbors", -1) >= 0:
            command += ["--spatial-neighbors", dense["spatial_neighbors"]]
        if trt_cache and Path(trt_cache).is_dir():
            command += ["--ufm-trt-cache", trt_cache, "--ufm-trt-resize", "antialias"]
        if dense.get("motion", 0) == 0:
            command += ["--knn-after", int(dense.get("knn_after", True))]
            if dense.get("temporal_window_2"):
                command += ["--temporal-window", "2"]
        command += ["--dense-only", "1", "--dense-output", destination, "--max-matches", "0"]
        command += ["--depth-edge-relative", repr(dense.get("depth_edge_percent", 0) / 100.)]
        if dense.get("save_depth", True):
            command += ["--save-depth", "1"]
        if args.dense_extra:
            command += args.dense_extra.split()
        runner.run("dense reconstruction", command, "dense")

    total = time.perf_counter() - total
    groups = {}
    for row in runner.timings:
        groups[row["group"]] = groups.get(row["group"], 0.) + row["seconds"]
    summary = {"stages": runner.timings, "groups": groups, "total": total}
    (out / "timings.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for group, seconds in groups.items():
        print(f"{group:8s} {'TOTAL':28s} {seconds:8.2f} s")
    print(f"{'all':8s} {'TOTAL':28s} {total:8.2f} s")


if __name__ == "__main__":
    main()
