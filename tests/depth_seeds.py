"""Exercise Studio cache verification and native training seed import."""
import importlib.util
import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from tempfile import TemporaryDirectory

if any(importlib.util.find_spec(package) is None for package in ("numpy","cv2")):
    sys.exit(77)

import cv2
import numpy as np


def main(executable):
    with TemporaryDirectory(prefix="blitz-verified-depth-") as temp:
        root = Path(temp)
        size = 32
        (root/"frame.ppm").write_bytes(b"P6\n32 32\n255\n"+bytes((128,96,64))*size*size)
        calibration = np.array([[32,0,15.5],[0,32,15.5],[0,0,1]],np.float32)
        poses = np.repeat(np.eye(4,dtype=np.float32)[None,:3,:],3,axis=0)
        poses[:,0,3] = (0,-.25,.25)
        images = ["BLITZ_DATASET 1","frame_interval 1"]
        for frame in range(2):
            for i,pose in enumerate(poses):
                values = " ".join(map(str,pose.flatten()))
                images.append(f'view "frame.ppm" {frame} {int(i==2)} 32 32 16 16 {values}')
        source = root/"base.blitzdata"
        source.write_text("\n".join(images)+"\n",encoding="ascii")
        maps = np.full((3,size,size),2,np.float32)
        filtered = np.ones_like(maps,dtype=bool)
        for frame in range(2):
            if frame == 1:
                # The held-out depth still agrees. The only other training map
                # has incompatible measurements, so frame one must add no seeds.
                maps[1] = 3
                filtered[1,:16] = False
            np.savez(root/f"{frame:06d}.npz",depth=maps,intrinsics=np.repeat(calibration[None],3,axis=0),
                     extrinsics=poses,cached_filter_keep=filtered)
        output = root/"verified.blitzdata"
        options = [executable,"reconstruct-dense",source,output,"--python",sys.executable,"--method","depth",
                   "--depth-cache",root,"--stride","4","--max-matches","40"]
        result = subprocess.run(options+["--save-depth","1"],check=True,capture_output=True,text=True,timeout=30)
        if "Depth frame 1/2: 20 verified seeds" not in result.stdout or "Depth frame 2/2: 0 verified seeds" not in result.stdout:
            raise AssertionError(result.stdout)
        output_lines = output.read_text().splitlines()
        expected_views = [0,1,3,4]
        assert [int(line.split()[1]) for line in output_lines if line.startswith("depth ")] == expected_views
        for index in expected_views:
            path = output.with_suffix(".depth")/f"{index:06d}.pfm"
            magic, size_line, order, payload = path.read_bytes().split(b"\n",3)
            assert (magic,size_line,order) == (b"Pf",b"32 32",b"-1.0")
            result_depth = np.frombuffer(payload,dtype="<f4").reshape(size,size)[::-1]
            expected = np.full_like(result_depth,2 if index != 4 else 3)
            if index == 4:
                expected[:16] = 0
            assert np.array_equal(result_depth,expected)
        marker = output_lines.index("# blitz-dense 1")
        assert not any(line.startswith("view ") for line in output_lines[:marker])
        rows = [line.split() for line in output_lines if line.startswith("depth_seed ")]
        if len(rows) != 20 or any({row[1],row[2]} != {"0","1"} or float(row[9]) != 2 for row in rows):
            raise AssertionError("Depth seed geometry or training-only support was lost")
        for stride in ("1","4"):
            comparisons = []
            for backend in ("cpu","cuda"):
                selected = root/f"{backend}-{stride}.blitzdata"
                call = options.copy()
                call[3] = selected
                call[call.index("--stride")+1] = stride
                subprocess.run(call+["--depth-backend",backend],check=True,capture_output=True,timeout=30)
                comparisons.append(np.asarray([line.split()[1:] for line in selected.read_text().splitlines()
                                               if line.startswith("depth_seed ")],dtype=float))
            if comparisons[0].shape != (20,11) or not np.allclose(*comparisons,rtol=1e-5,atol=1e-5):
                raise AssertionError(f"CUDA depth verification selected different seeds at stride {stride}")
        isolated = root/"isolated.blitzdata"
        subprocess.run([sys.executable,"-I","-B",executable.parent/"dense.py",source,isolated,
                        "--method","depth","--depth-cache",root,"--stride","4","--max-matches","40"],
                       check=True,capture_output=True,timeout=30)
        if isolated.read_text().splitlines() != [line for line in output_lines if not line.startswith("depth ")]:
            raise AssertionError("Isolated Python loaded different depth seeds")
        run = root/"model"
        subprocess.run([executable,"train",output,run,"--steps","1","--cap","20","--motion-spawning","1",
                        "--resolution-divisor","2","--depth-supervision",".05","--visibility-supervision",".01"],
                       check=True,capture_output=True,timeout=30)
        report = json.loads((run/"metrics.json").read_text())
        assert report["depth_target_updates"] == 1
        assert math.isclose(report["depth_supervision_weight"],.05,rel_tol=1e-6)
        assert math.isclose(report["visibility_supervision_weight"],.01,rel_tol=1e-6)
        if report["verified_depth_seeds"] != 20 or report["spawning_evidence"]["candidates"] == 0:
            raise AssertionError(report)
        held_out = report["held_out_per_view"]
        assert [(row["view"],row["time"],row["valid_pixels"]) for row in held_out] == [
            (2,0,size*size), (5,1,size*size)]
        assert report["held_out_worst_view"] in {row["view"] for row in held_out
                                                  if row["psnr"] == min(x["psnr"] for x in held_out)}
        assert math.isclose(report["held_out_psnr"],sum(row["psnr"] for row in held_out)/2,abs_tol=1e-4)
        cameras,scene = run/"cameras.json",run/"scene.ply"
        rendered = root/"first-held-out.ppm"
        subprocess.run([executable,"render",cameras,scene,rendered,"--view","2"],
                       check=True,capture_output=True,timeout=30)
        assert rendered.read_bytes() == (run/"preview.ppm").read_bytes()

        mask_folder = root/"project.masks"
        imported = root/"edits.png"
        keep_x = 16
        edits = np.zeros((size,size),np.uint8)
        edits[:,:keep_x] = 255
        lens = np.zeros((size,size),np.uint8)
        lens[:size//2,:] = 255
        assert cv2.imwrite(str(imported),edits)
        assert cv2.imwrite(str(root/"lens.png"),lens)
        manifest = root/"edited.blitzdata"
        manifest.write_text(output.read_text()+''.join(f'mask {i} "lens.png"\n' for i in (0,1,2,3,4)),
                            encoding="ascii")
        apply_mask = [executable,"mask",manifest,"0",mask_folder,imported]
        subprocess.run(apply_mask,check=True,capture_output=True,timeout=30)
        edited_mask, = mask_folder.glob("*.png")
        original_mask = edited_mask.read_bytes()
        np.testing.assert_array_equal(cv2.imread(str(edited_mask),cv2.IMREAD_GRAYSCALE),edits)
        expected = sum(int(float(row[3])) < keep_x and int(float(row[5])) < keep_x for row in rows)
        assert 0 < expected < len(rows), rows
        masked_run = root/"masked"
        command = [executable,"train",manifest,masked_run,"--steps","1","--cap","20",
                   "--resolution-divisor","1","--mask-edits",mask_folder]
        subprocess.run(command,check=True,capture_output=True,timeout=30)
        masked = json.loads((masked_run/"metrics.json").read_text())
        assert masked["verified_depth_seeds"] == expected and masked["masked_training_views"] == 4, masked
        assert [row["valid_pixels"] for row in masked["held_out_per_view"]] == [size*size//2,size*size]

        # Independently nonempty editor and lens masks can have an empty intersection.
        edits[:size//2,:] = 0
        assert cv2.imwrite(str(imported),edits)
        failure = subprocess.run(apply_mask,capture_output=True,text=True,timeout=30)
        assert failure.returncode and "at least one valid pixel" in failure.stderr, failure.stderr
        assert edited_mask.read_bytes() == original_mask
        assert cv2.imwrite(str(edited_mask),edits)
        command[3] = root/"invalid-mask"
        failure = subprocess.run(command,capture_output=True,text=True,timeout=30)
        assert failure.returncode and "no valid pixels" in failure.stderr, failure.stderr
        subprocess.run(apply_mask[:-1]+["--clear"],check=True,capture_output=True,timeout=30)
        assert not edited_mask.exists()

        oriented = root/"with-normals.blitzdata"
        with_normals = options.copy()
        with_normals[3] = oriented
        subprocess.run(with_normals+["--depth-normals","1"],check=True,capture_output=True,timeout=30)
        normal_rows = [line.split() for line in oriented.read_text().splitlines()
                       if line.startswith("depth_seed ")]
        assert len(normal_rows)==20
        assert all(row[-4]=="normal" and np.allclose(np.abs(np.array(row[-3:],float)),(0,0,1))
                   for row in normal_rows), normal_rows
        cuda_normals = root/"cuda-with-normals.blitzdata"
        with_normals[3] = cuda_normals
        subprocess.run(with_normals+["--depth-normals","1","--depth-backend","cuda"],
                       check=True,capture_output=True,timeout=30)
        cuda_rows = [line.split() for line in cuda_normals.read_text().splitlines()
                     if line.startswith("depth_seed ")]
        assert len(cuda_rows)==len(normal_rows)
        assert all(a[-4]==b[-4] and np.allclose(np.abs(np.array(a[-3:],float)),
                                               np.abs(np.array(b[-3:],float)))
                   for a,b in zip(cuda_rows,normal_rows))
        oriented_run = root/"oriented"
        subprocess.run([executable,"train",oriented,oriented_run,"--steps","1","--cap","20",
                        "--normal-thickness",".4","--resolution-divisor","1"],
                       check=True,capture_output=True,timeout=30)
        report = json.loads((oriented_run/"metrics.json").read_text())
        assert report["verified_depth_normals"] == 20 and report["normal_thickness"] == .4,report

        invalid = root/"invalid.blitzdata"
        altered = source.read_text().replace("1.0 0.0 0.0 -0.25", "1.0 0.0 0.0 -0.65")
        if "-0.65" not in altered:
            raise AssertionError("Fixture did not change the training camera pose")
        invalid.write_text(altered,encoding="ascii")
        options[2:4] = [invalid, root/"invalid-output.blitzdata"]
        result = subprocess.run(options,capture_output=True,text=True,timeout=30)
        if result.returncode == 0 or "no unique calibrated depth" not in result.stdout+result.stderr or options[3].exists():
            raise AssertionError(f"Depth import failed to reject a different camera pose: {result}")

        check_geometry_pruning(executable, root, output, source)
        check_generation(executable,root,poses)
        check_timed_frames_spawning(executable, root)


def check_geometry_pruning(executable, root, verified, sparse):
    manifest = root/"geometry.blitzdata"
    lines = []
    for line in verified.read_text().splitlines():
        if line.startswith("depth_seed "):
            fields = line.split()
            fields[10] = "2"
            line = " ".join(fields)
        lines.append(line)
    manifest.write_text("\n".join(lines)+"\n",encoding="ascii")
    initial = root/"geometry-start.blitz"
    fixtures = ((0.,(4.,4.,4.)), (18.,(2.6,2.6,2.6)), (19.,(2.6,2.6,.08)),
                (20.,(4.,4.,4.)), (0.,(16.,16.,16.)))
    with initial.open("wb") as stream:
        stream.write(struct.pack("<8sI",b"BLITZ01\n",len(fixtures)))
        for center, scales in fixtures:
            stream.write(struct.pack("<3f25e",center,0.,2.,0.,0.,0.,.5,0.,
                *map(math.log,scales),1.,0.,0.,0.,2.,*([0.]*12)))
    common = ["--cap","5","--resolution-divisor","1"]
    options = [*common,"--initial-model",initial]
    invalid_output = root/"geometry-missing-depth"
    invalid = subprocess.run([executable,"train",sparse,invalid_output,*options,"--steps","1",
                              "--depth-geometry-pruning","1"],capture_output=True,text=True,timeout=30)
    assert invalid.returncode and "requires verified depth seeds" in invalid.stderr and not invalid_output.exists()
    for enabled, expected, removed in ((0,5,0),(1,2,3)):
        out = root/f"geometry-{enabled}"
        subprocess.run([executable,"train",manifest,out,*options,"--steps","1",
                        "--depth-geometry-pruning",str(enabled)],
                       check=True,capture_output=True,timeout=30)
        metrics = json.loads((out/"metrics.json").read_text())
        assert metrics["gaussians"] == expected and metrics["depth_geometry_export_pruned_rows"] == removed,metrics
        assert (metrics["depth_geometry_cells"] > 0) == bool(enabled),metrics
        if enabled:
            decoded = out/"decoded.ply"
            subprocess.run([executable,"repack-scene",out/"scene.ply",decoded,"--sh","fp16","--compression","none"],
                           check=True,capture_output=True,timeout=30)
            payload = decoded.read_bytes().split(b"end_header\n", 1)[1]
            centers = [struct.unpack_from("<f", payload, 62*i)[0] for i in range(expected)]
            assert np.allclose(centers,[0.,18.],atol=.01),centers
    growth = root/"geometry-growth"
    subprocess.run([executable,"train",manifest,growth,*options,"--steps","101",
                    "--densify-from","100","--densify-until","100",
                    "--population-recycling","0","--gpu-split-selection","0",
                    "--depth-geometry-pruning","1"],
                   check=True,capture_output=True,timeout=30)
    stats = json.loads((growth/"metrics.json").read_text())
    assert stats["depth_geometry_recycled_rows"] > 0,stats
    retirement = root/"geometry-retirement"
    final_options = [*common,"--steps","110","--densify-from","50","--densify-until","50"]
    subprocess.run([executable,"train",manifest,retirement,*final_options,"--initial-model",initial,"--depth-geometry-pruning","1",
                    "--write-checkpoint","1","--checkpoint-interval",".000001"],
                   check=True,capture_output=True,timeout=30)
    stats = json.loads((retirement/"metrics.json").read_text())
    retired = stats["depth_geometry_retired_rows"]
    assert retired > 0 and retired + stats["recycling_growth_retired"] + stats["depth_geometry_export_pruned_rows"] == 3,stats
    assert stats["gaussians"] == 2,stats
    checkpoint = retirement/"training.ckpt"
    ckpt_hdr = json.loads(checkpoint.read_bytes().split(b"\x00", 1)[0].decode("utf-8"))
    assert ckpt_hdr["saved_geometry"] is True
    resumed = root/"geometry-resumed"
    resume = [executable,"train",manifest,resumed,*final_options,"--resume-checkpoint",checkpoint]
    subprocess.run(resume,check=True,capture_output=True,timeout=30)
    stats = json.loads((resumed/"metrics.json").read_text())
    assert stats["depth_geometry_cells"] > 0 and stats["gaussians"] == 2,stats
    resume[3] = root/"geometry-mismatch"
    rejected = subprocess.run(resume+["--depth-geometry-pruning","0"],capture_output=True,text=True,timeout=30)
    assert rejected.returncode and "selected depth geometry pruning mode" in rejected.stderr


def check_generation(executable, root, poses):
    sys.path.insert(0,str(executable.parent.resolve()))
    import dense
    from depth_reconstruction import FrameDepth
    from dense_matchers import FeatureCache

    class Storage:
        device = "cpu"

        def __init__(self, address=None):
            self.address = id(self) if address is None else address

        def untyped_storage(self):
            return self

        def data_ptr(self):
            return self.address

        def nbytes(self):
            return 8

    cache = FeatureCache(16)
    a,b,c = Storage(),Storage(),Storage()
    cache.put(0,a)
    cache.put(1,b)
    if cache.get(0) is not a:
        raise AssertionError("Feature cache changed a prepared image")
    cache.put(2,c)
    cache.put(3,[a,b,c])
    if cache.bytes != 16 or cache.get(1) is not None or cache.get(3) is not None:
        raise AssertionError("Dense feature cache exceeded its budget or evicted the wrong image")

    cache.put(3, Storage(a.address))
    assert cache.bytes == 16 and cache.get(0) is a, cache.bytes
    cache.put(4, Storage())
    assert cache.bytes == 16 and cache.get(2) is None and cache.get(3) is not None

    class PlaneMatcher:
        def prepare(self, image):
            marker = int(image[0,0,0])
            return 2*(marker//3)-4*(marker%3)

        def pair(self, first, second):
            source = dense.grid(32,32)
            shift = np.asarray([second-first,0],np.float32)
            confidence = np.ones((32,32),np.float32)
            return (source+shift,confidence),(source-shift,confidence)

    seed_input = root/"generate-base.blitzdata"
    lines = ["BLITZ_DATASET 1","frame_interval 1"]
    for frame in range(2):
        for index,pose in enumerate(poses):
            marker = 3*frame+index
            name = f"view-{marker}.ppm"
            (root/name).write_bytes(b"P6\n32 32\n255\n"+bytes((marker,96,64))*32*32)
            values = " ".join(map(str,pose.flatten()))
            lines.append(f'view "{name}" {frame} {int(index==2)} 32 32 16 16 {values}')
    seed_input.write_text("\n".join(lines)+"\n",encoding="ascii")
    generated = root/"generated.blitzdata"
    args = SimpleNamespace(dataset=seed_input,output=generated,method="ufm",depth_first_frame=0,frame_step=1,
                           max_matches=40,depth_backend="cuda",generate_depth=True,depth_resolution=32,
                           depth_match_stride=2,matches_per_pair=40,motion_init=True,multi_view_fusion=False,depth_normals=1,
                           confidence=.5,cycle=1.5,stride=8,save_depth=True)
    total,tracks,_,verified = dense.run(args,PlaneMatcher)
    assert sum(line.startswith("depth ") for line in generated.read_text().splitlines()) == 4
    if (total,verified) != (40,40) or tracks < 32:
        raise AssertionError((total,tracks,verified))
    run = root/"generated-model"
    subprocess.run([executable,"train",generated,run,"--steps","1","--cap","40","--resolution-divisor","1"],
                   check=True,capture_output=True,timeout=30)
    report = json.loads((run/"metrics.json").read_text())
    if report["verified_depth_seeds"] != 40 or report["verified_motion_tracks"] != tracks:
        raise AssertionError(report)

    groups,_,calibrations,_ = dense.synchronized_views(seed_input)
    images = dense.prepare_frame(PlaneMatcher(),groups[0])
    geometry = FrameDepth(images,calibrations,32)
    uv = np.asarray([[16.5/32,16.5/32],[.8,.8]],np.float32)
    xy = uv-np.asarray([.125,0],np.float32)
    geometry.add_pair(0,1,uv[:1],xy[:1])
    from depth_seeds import DepthVerifier
    measured = geometry.select(DepthVerifier("cpu"),2)
    holes = list(geometry.uncovered_matches(measured,[(images[0],images[1],uv,xy)]))
    if len(measured) != 1 or len(holes) != 1 or not np.array_equal(holes[0][2],uv[1:]):
        raise AssertionError("Uncovered stereo correspondences were lost or duplicated")


def check_timed_frames_spawning(executable, root):
    sys.path.insert(0, str(executable.parent.resolve()))
    from dense_archive import DenseReconstructionWriter, iter_timed_frames, load_dataset_header
    from trajectory_init import OwnerFrame

    troot = root / "timed-native"
    troot.mkdir(parents=True, exist_ok=True)
    w, h = 16, 16
    # Two cameras separated along X looking down +Z across two timestamps (t=0.0, t=1.0).
    cam_poses = [
        [1.0, 0.0, 0.0, 0.20, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -0.20, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    ]
    views = []
    for fi, t_val in enumerate((0.0, 1.0)):
        for ci, w2c in enumerate(cam_poses):
            folder = troot / f"cam{ci}"
            folder.mkdir(exist_ok=True)
            img = np.full((h, w, 3), 24, dtype=np.uint8)
            if fi == 1:
                # Moving bright patch at t=1.0 creates neighbor motion > 20/255 and render L1 > 0.15.
                img[4:12, 4:12] = (230, 180, 120)
            rel = f"cam{ci}/{fi:06d}.ppm"
            (troot / rel).write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii") + img.tobytes())
            views.append(
                {
                    "image": rel,
                    "time": t_val,
                    "held_out": False,
                    "intrinsics": [16.0, 16.0, 8.0, 8.0],
                    "world_to_camera": w2c,
                }
            )
    ds_path = troot / "dataset.json"
    ds_doc = {"format": "dataset", "version": 1, "capture_fps": 30.0, "frame_interval": 1.0, "views": views}
    ds_path.write_text(json.dumps(ds_doc, indent=2) + "\n", encoding="utf-8")

    class DummyDepthOut:
        def __init__(self, mapping):
            self.views = {k: (w, h) for k in mapping}
            self._m = mapping

        def mapped(self, idx):
            return self._m[idx]

    dense_path = troot / "dense.bin"
    writer = DenseReconstructionWriter(ds_path, dense_path)
    try:
        bg_owner = OwnerFrame(
            0.0,
            np.array([[0.0, 0.0, 6.0]], dtype=np.float32),
            np.array([[24 / 255.0, 24 / 255.0, 24 / 255.0]], dtype=np.float32),
            np.zeros((1, 3), dtype=np.float32),
        )
        writer.write_frame(0, bg_owner)
        writer.write_frame(1, OwnerFrame(1.0, bg_owner.xyz, bg_owner.rgb, bg_owner.velocity))

        # Frame 1 timed tracks:
        # - 9 valid color-consistent multi-view tracks in the moving bright patch (cam0 & cam1 agree within L1 <= 91)
        # - 1 color-inconsistent multi-view track (L1 > 91) that MUST be rejected
        pts_xyz = []
        obs_deg = []
        obs_cam = []
        obs_gx = []
        obs_gy = []
        obs_rgb = []
        for py in (6, 8, 10):
            for px in (6, 8, 10):
                pts_xyz.append([(px - 8.0) * 2.0 / 16.0, (py - 8.0) * 2.0 / 16.0, 2.0])
                obs_deg.append(2)
                obs_cam.extend([0, 1])
                obs_gx.extend([px, px])
                obs_gy.extend([py, py])
                obs_rgb.extend([[230, 180, 120], [226, 178, 122]])
        # Add color-inconsistent track at (5, 5): L1 = |230-10| + |180-10| + |120-10| = 500 > 91 -> rejected
        pts_xyz.append([-0.375, -0.375, 2.0])
        obs_deg.append(2)
        obs_cam.extend([0, 1])
        obs_gx.extend([5, 5])
        obs_gy.extend([5, 5])
        obs_rgb.extend([[230, 180, 120], [10, 10, 10]])

        writer.write_timed_frame(
            1,
            1.0,
            w,
            h,
            [2, 3],
            np.asarray(pts_xyz, dtype=np.float32),
            np.asarray(obs_deg, dtype=np.uint8),
            np.asarray(obs_cam, dtype=np.uint8),
            np.asarray(obs_gx, dtype=np.uint16),
            np.asarray(obs_gy, dtype=np.uint16),
            np.asarray(obs_rgb, dtype=np.uint8),
        )
        flat_depth = np.full((h, w), 2.0, dtype=np.float32)
        writer.write_depths(DummyDepthOut({0: flat_depth, 1: flat_depth, 2: flat_depth, 3: flat_depth}))
        ext_depths = writer.finish()
    except Exception:
        writer.discard()
        raise

    # Verify lossless round-trip of timed_frames from dense.bin
    decoded_frames = list(iter_timed_frames(dense_path))
    assert len(decoded_frames) == 1
    f_idx, f_stamp, gw, gh, f_views, r_xyz, r_deg, r_cam, r_gx, r_gy, r_rgb = decoded_frames[0]
    assert (f_idx, f_stamp, gw, gh, f_views, len(r_xyz), len(r_cam)) == (1, 1.0, w, h, [2, 3], 10, 20)
    assert np.allclose(np.sort(r_xyz, axis=0), np.sort(np.asarray(pts_xyz, np.float32), axis=0), atol=0.0)

    # Create init.bin referencing dense.bin's depth_blocks (so SpawningEvidence auto-discovers timed_frames in dense.bin)
    from dense_archive import clone_dataset_metadata, encode_trajectory_block

    src_doc, _, _ = load_dataset_header(ds_path)
    init_doc = clone_dataset_metadata(src_doc, clear_depths=True)
    init_doc["depth_blocks"] = [
        [int(vi), "dense.bin", int(abs_off), int(dsz), int(dw), int(dh)]
        for vi, abs_off, dsz, dw, dh in ext_depths
    ]
    tblob, st_c, mv_c = encode_trajectory_block(
        np.array([[0.0, 0.0, 6.0]], dtype=np.float32),
        np.array([[24, 24, 24]], dtype=np.uint8),
        np.array([0.5], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        np.array([0.5], dtype=np.float32),
    )
    init_doc["trajectory_blocks"] = [[st_c, mv_c, 0, len(tblob)]]
    init_path = troot / "init.bin"
    init_path.write_bytes(json.dumps(init_doc, indent=2).encode("utf-8") + b"\n\x00" + tblob)

    # Train across spawning step (8 steps, spawning at step 6 = round(0.75 * 8)) with default reserve (20% of cap=50 -> 10)
    out_full = troot / "run-full"
    train_opts = [
        "--steps", "8",
        "--cap", "50",
        "--resolution-divisor", "1",
        "--normal-thickness", "0.25",
        "--post-growth-pruning", "off",
        "--opacity-prune-period", "0",
        "--spawning-budget", "per-timestamp",
    ]
    res = subprocess.run(
        [executable, "train", init_path, out_full, *train_opts, "--write-checkpoint", "1", "--checkpoint-interval", ".000001"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "Using packed timed multi-view tracks and online spawning error maps" in res.stdout, res.stdout
    assert "Studio seed budget:" in res.stdout, res.stdout
    m_full = json.loads((out_full / "metrics.json").read_text(encoding="utf-8"))
    assert m_full["spawning_geometry"] == "timed-multi-view-tracks", m_full
    assert m_full["spawning_reserved_rows"] == 10, m_full
    # 9 valid color-consistent tracks (blocker suppression prevents cam1 duplicating cam0, and track 10 fails L1 <= 91);
    # studio_spatial_budget caps per-timestamp selection to int(16*16*0.03) = 7 with enlarged normal-aligned footprints!
    assert m_full["spawned_rows"] == 7, m_full
    assert "enlarged normal-aligned footprints" in res.stdout and "(max 1x)" not in res.stdout, res.stdout

    # Verify depth-normal disc orientation (thin Z scale vs enlarged X/Y scale) on spawned Gaussians
    decoded_ply = out_full / "decoded.ply"
    subprocess.run(
        [executable, "repack-scene", out_full / "scene.ply", decoded_ply, "--sh", "fp16", "--compression", "none"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    ply_bytes = decoded_ply.read_bytes().split(b"end_header\n", 1)[1]
    assert len(ply_bytes) == 8 * 62
    spawned_scales = []
    for row_idx in range(8):
        t_center = struct.unpack_from("<e", ply_bytes, row_idx * 62 + 18)[0]
        if t_center > 0.75:
            spawned_scales.append(struct.unpack_from("<3e", ply_bytes, row_idx * 62 + 22))
    assert len(spawned_scales) == 7, spawned_scales
    assert all(sz < min(sx, sy) - 1.0 for sx, sy, sz in spawned_scales), spawned_scales

    # Verify checkpoint serialization & mid-run resume preserves depth/timed evidence
    ckpt_path = out_full / "training.ckpt"
    ckpt_hdr = json.loads(ckpt_path.read_bytes().split(b"\x00", 1)[0].decode("utf-8"))
    assert int(ckpt_hdr.get("depth_evidence_bytes", "0")) > 0, ckpt_hdr
    out_resumed = troot / "run-resumed"
    subprocess.run(
        [executable, "train", init_path, out_resumed, *train_opts, "--resume-checkpoint", ckpt_path],
        check=True,
        capture_output=True,
        timeout=30,
    )
    m_resumed = json.loads((out_resumed / "metrics.json").read_text(encoding="utf-8"))
    assert m_resumed["gaussians"] == m_full["gaussians"] and m_resumed["spawned_rows"] == m_full["spawned_rows"], (
        m_resumed,
        m_full,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
