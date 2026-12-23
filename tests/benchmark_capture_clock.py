"""Verify that full benchmark reconstruction keeps the calibrated capture clock."""
import importlib.util
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

if any(importlib.util.find_spec(name) is None for name in ("cv2", "numpy")):
    sys.exit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/runners"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/reconstruction"))

from dense import synchronized_views, manifest_capture_fps


def check_benchmark_runner(root):
    import reconstruct_capture
    from calibrated_views import capture_frame_rate, read_views, training_quality_views
    parser = argparse.ArgumentParser()
    reconstruct_capture.add_arguments(parser)
    assert parser.parse_args([]).exposure_selection == "frame-index"
    manifest = root / "views.blitzdata"
    views = [
        f'view "{camera}_{i:06d}.png" {i*.95 + offset:.6g} {int(camera=="holdout")} '
        '10 10 5 5 1 0 0 0 0 1 0 0 0 0 1 0'
        for camera,offset in (("left",0),("right",.01),("holdout",.02)) for i in range(2)
    ]
    manifest.write_text("\n".join(["BLITZ_DATASET 1","# capture_fps 50",
                                 "frame_interval .98",*views,'mask 5 "lens.png"'])+"\n")
    args = SimpleNamespace(reconstruction="full", reconstruction_fps=None, reconstruction_python=None,
                           loma_weights=None, ufm_weights=None, synth_app=None, executable=root/"blitz",
                           reconstruction_neighbors=None, reconstruction_colmap=None,
                           ufm_native_refine=True, ufm_preset="560", cap=100, seed_candidate_budget=200)

    expected_budget = [200]

    def reconstruct(command, *, check):
        source,output = map(Path,command[2:4])
        assert command[command.index("--subframe-fps")+1] == "auto"
        assert command[command.index("--max-matches")+1] == str(expected_budget[0])
        assert command[command.index("--max-trajectories")+1] == "100"
        assert capture_frame_rate(source) == 50
        assert source.read_text().splitlines()[:3] == [
            "BLITZ_DATASET 1","# capture_fps 50","frame_interval .98"]
        output.write_text(source.read_text() + "# blitz-6dof " +
                          json.dumps({"knn_after":True,"trajectories":1})+"\n")

    with patch.object(reconstruct_capture,"pose_capture",return_value=(views,3,{},0,1,0)), \
         patch.object(reconstruct_capture.subprocess,"run",side_effect=reconstruct):
        audit = reconstruct_capture.run(manifest,args,lambda:60)
        args.seed_candidate_budget = None
        expected_budget[0] = 0
        reconstruct_capture.run(manifest,args,lambda:60)
    assert audit["capture_fps"] == capture_frame_rate(manifest) == 50
    assert read_views(manifest)[-1][-1] == root/"lens.png"
    assert not (root/"posed.blitzdata").exists()
    manifest.write_text("\n".join(["BLITZ_DATASET 1", *reversed(views), 'mask 2 "lens.png"'])+"\n")
    samples = training_quality_views(manifest)
    assert [(name, index, row[0].name) for name, index, row in samples] == [
        (name, i, f"{name}_{i:06d}.png") for name in ("left", "right") for i in range(2)
    ]
    assert samples[-1][2][-1] == root/"lens.png"

def main():
    with tempfile.TemporaryDirectory(prefix="blitz-capture-clock-") as scratch:
        root = Path(scratch)
        if (Path(__file__).resolve().parents[1] / "benchmarks/runners/reconstruct_capture.py").is_file():
            check_benchmark_runner(root)
        manifest = root / "views.blitzdata"
        staggered = [
            f'view "{camera}_{i:06d}.png" {stamp:.6g} 0 '
            f'10 10 5 5 1 0 0 {offset} 0 1 0 0 0 0 1 0'
            for camera, offset, stamps in (("left",0,(0,.25,.5,.75)),
                                           ("right",1,(.01,.26,.51,.76)),
                                           ("late",2,(.5,.75))) for i,stamp in enumerate(stamps)
        ]
        manifest.write_text("\n".join(["BLITZ_DATASET 1","# capture_fps 50","frame_interval .25",*staggered])+"\n")
        assert manifest_capture_fps(manifest) == 50
        groups,_,_,times = synchronized_views(manifest,True,"nearest")
        assert len(groups) == 4
        assert min(times[index] for index,_ in groups[0]) == 0
        assert max(times[index] for index,_ in groups[-1]) >= .75
        manifest.write_text("BLITZ_DATASET 1\n")
        try:
            manifest_capture_fps(manifest)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing capture FPS accepted")
    print("Capture FPS and staggered exposure groups verified.")


if __name__ == "__main__":
    main()
