"""Verify CLI, Desktop UI, and Python reconstruction defaults stay hard-synced."""
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_cpp_defaults(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    values = {}
    for match in re.finditer(
        r"inline\s+constexpr\s+[^=;]+?\b([a-zA-Z_]\w*)\s*=\s*([^;]+);", text
    ):
        name, raw = match.group(1), match.group(2).strip()
        if raw.startswith('L"') and raw.endswith('"'):
            values[name] = raw[2:-1]
        elif raw.startswith('"') and raw.endswith('"'):
            values[name] = raw[1:-1]
        elif raw in ("true", "false"):
            values[name] = raw == "true"
        elif raw.endswith("f") or "." in raw:
            values[name] = float(raw.rstrip("f"))
        else:
            values[name] = int(raw)
    return values


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    defaults_path = ROOT / "src" / "reconstruction" / "defaults.hpp"
    d = parse_cpp_defaults(defaults_path)

    # 1. Required canonical values in defaults.hpp
    require(d["camera_model"] == "SIMPLE_RADIAL", f"camera_model={d.get('camera_model')}")
    require(d["camera_model_w"] == "SIMPLE_RADIAL", f"camera_model_w={d.get('camera_model_w')}")
    require(d["camera_model_index"] == 0, f"camera_model_index={d.get('camera_model_index')}")
    require(d["calibrate_colors"] is True, "calibrate_colors must be true")
    require(d["static_voxel_scale"] == 5.0, f"static_voxel_scale={d.get('static_voxel_scale')}")
    require(d["dynamic_voxel_scale"] == 1.0, f"dynamic_voxel_scale={d.get('dynamic_voxel_scale')}")
    require(d["voxel_multiplier"] == 1.0, f"voxel_multiplier={d.get('voxel_multiplier')}")
    require(d["knn_after"] is True, "knn_after must be true")
    require(d["occupancy_retirement"] is True, "occupancy_retirement must be true")
    require(d["projected_ownership"] is True, "projected_ownership must be true")
    require(d["verify_depth_color"] == 1, f"verify_depth_color={d.get('verify_depth_color')}")
    require(d["cross_view_filter"] is False, "cross_view_filter must be false")
    require(d["use_trt"] is True, "use_trt must be true")
    require(d["save_depth_timed"] is True, "save_depth_timed must be true")
    require(d["max_trajectories"] == 0, f"max_trajectories={d.get('max_trajectories')}")
    require(d["max_matches_timed"] == 0, f"max_matches_timed={d.get('max_matches_timed')}")

    require(d["loma_features"] == 5000, "Default LoMa budget must match Studio")

    # 2. C++ CLI (src/cli/main.cpp) must read camera_model from defaults.hpp
    cli_src = (ROOT / "src" / "cli" / "main.cpp").read_text(encoding="utf-8")
    require('#include "reconstruction/defaults.hpp"' in cli_src, "main.cpp must include defaults.hpp")
    require(
        "std::wstring camera_model = blitz::reconstruction_defaults::camera_model_w;" in cli_src,
        "main.cpp must initialize camera_model from blitz::reconstruction_defaults::camera_model_w",
    )

    # 3. Desktop UI headers & workspace must bind directly to defaults.hpp
    ds_src = (ROOT / "src" / "desktop" / "dense_settings.hpp").read_text(encoding="utf-8")
    require('#include "../reconstruction/defaults.hpp"' in ds_src, "dense_settings.hpp must include defaults.hpp")
    for field in ("knn_after", "use_trt", "cross_view_filter", "projected_ownership",
                  "verify_depth_color", "calibrate_colors"):
        require(
            f"{field} = blitz::reconstruction_defaults::{field};" in ds_src,
            f"dense_settings.hpp must bind {field} to blitz::reconstruction_defaults::{field}",
        )
    require(
        "save_depth = blitz::reconstruction_defaults::save_depth_timed;" in ds_src,
        "dense_settings.hpp must bind save_depth to blitz::reconstruction_defaults::save_depth_timed",
    )

    ws_hpp = (ROOT / "src" / "desktop" / "workspace.hpp").read_text(encoding="utf-8")
    require(
        "video_camera_model_ = blitz::reconstruction_defaults::camera_model_index;" in ws_hpp,
        "workspace.hpp must bind video_camera_model_ to camera_model_index",
    )
    require(
        "photo_camera_model_ = blitz::reconstruction_defaults::camera_model_index;" in ws_hpp,
        "workspace.hpp must bind photo_camera_model_ to camera_model_index",
    )
    for member, key in (
        ("init_voxel_multiplier_", "voxel_multiplier"),
        ("init_dynamic_voxel_scale_", "dynamic_voxel_scale"),
        ("init_static_voxel_scale_", "static_voxel_scale"),
        ("init_max_trajectories_", "max_trajectories"),
        ("init_occupancy_retirement_", "occupancy_retirement"),
    ):
        require(
            f"{member} = blitz::reconstruction_defaults::{key};" in ws_hpp,
            f"workspace.hpp must bind {member} to blitz::reconstruction_defaults::{key}",
        )

    ws_cpp = (ROOT / "src" / "desktop" / "workspace.cpp").read_text(encoding="utf-8")
    require(
        'L"--knn-correction"' in ws_cpp,
        "workspace.cpp must support non-destructive --knn-correction sidecar",
    )
    require(
        'L"--knn-after", dense_.knn_after ? L"1" : L"0"' in ws_cpp,
        "workspace.cpp must pass dense_.knn_after",
    )
    require(
        'L"--spatial-neighbors", std::to_wstring(dense_.spatial_neighbors)' in ws_cpp,
        "workspace.cpp must pass the selected dense camera-pair mode",
    )
    require(
        '"All camera pairs"' in ws_cpp and '"Dense camera pairs"' not in ws_cpp.partition('"Pose pair matching"')[0],
        "Dense reconstruction UI must expose an all-camera-pairs option",
    )

    # 4. Python loma_pose.py camera model default must match defaults.hpp
    loma_src = (ROOT / "src" / "reconstruction" / "loma_pose.py").read_text(encoding="utf-8")
    require(
        f'default="{d["camera_model"]}"' in loma_src,
        f'loma_pose.py --camera-model default must be "{d["camera_model"]}"',
    )

    # 5. Python dense.py defaults & timed resolution must match defaults.hpp
    dense_src = (ROOT / "src" / "reconstruction" / "dense.py").read_text(encoding="utf-8")
    require(
        f'parser.add_argument("--voxel-multiplier", type=float, default={d["voxel_multiplier"]}' in dense_src,
        "dense.py --voxel-multiplier default drifted",
    )
    require(
        f'parser.add_argument("--dynamic-voxel-scale", type=float, default={d["dynamic_voxel_scale"]}' in dense_src,
        "dense.py --dynamic-voxel-scale default drifted",
    )
    require(
        f'parser.add_argument("--static-voxel-scale", type=float, default={d["static_voxel_scale"]}' in dense_src,
        "dense.py --static-voxel-scale default drifted",
    )
    require(
        f'parser.add_argument("--max-trajectories", type=int, default={d["max_trajectories"]}' in dense_src,
        "dense.py --max-trajectories default drifted",
    )
    require(
        f'parser.add_argument("--cross-view-filter", type=int, choices=(0,1), default={int(d["cross_view_filter"])}' in dense_src,
        "dense.py --cross-view-filter default drifted",
    )
    require(
        f'args.max_matches = {d["max_matches_timed"]} if timed else 300_000' in dense_src,
        "dense.py timed --max-matches default drifted",
    )
    expected_owner = "projected" if d["projected_ownership"] else "measured"
    require(
        f'args.owner_projection = "{expected_owner}" if timed else "measured"' in dense_src,
        "dense.py timed --owner-projection default drifted",
    )
    require(
        f'args.calibrate_colors = {int(d["calibrate_colors"])} if timed else 0' in dense_src,
        "dense.py timed --calibrate-colors default drifted",
    )
    require(
        f'args.verify_depth_color = {d["verify_depth_color"]} if timed else 0' in dense_src,
        "dense.py timed --verify-depth-color default drifted",
    )
    require(
        f'args.occupancy_retirement = {int(d["occupancy_retirement"])} if timed else 0' in dense_src,
        "dense.py timed --occupancy-retirement default drifted",
    )
    require(
        f'args.save_depth = {int(d["save_depth_timed"])} if (args.subframe_fps is not None) else 0' in dense_src,
        "dense.py timed --save-depth default drifted",
    )
    require(
        'args.knn_after = args.subframe_motion == "6dof"' in dense_src,
        "dense.py --knn-after default drifted",
    )

    session_src = (ROOT / "src" / "training" / "session.cpp").read_text(encoding="utf-8")
    require(
        "const size_t grow_cap = size_t(options.cap) > remaining_reserve" in session_src,
        "densification must respect the remaining spawning reserve",
    )
    require(
        "modify_population(model, target, nullptr, options.densify_growth" in session_src,
        "densification must pass target to modify_population",
    )

    # 6. Automatic UFM TensorRT cache discovery check (pure stdlib AST load, no cv2/numpy needed)
    import ast
    _tree = ast.parse(dense_src)
    _fn_node = next(
        n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name == "discover_ufm_trt_cache"
    )
    _ns = {"os": os, "Path": Path}
    exec(compile(ast.Module(body=[_fn_node], type_ignores=[]), "dense.py", "exec"), _ns)
    discover_ufm_trt_cache = _ns["discover_ufm_trt_cache"]

    with tempfile.TemporaryDirectory() as tmp:
        prev_appdata = os.environ.get("BLITZ_APPDATA")
        prev_autobuild = os.environ.get("BLITZ_UFM_TRT_AUTO_BUILD")
        os.environ["BLITZ_APPDATA"] = tmp
        os.environ["BLITZ_UFM_TRT_AUTO_BUILD"] = "0"
        try:
            weights = Path(tmp) / "ufm-weights"
            cache = weights / "trt-cache"
            cache.mkdir(parents=True)
            require(discover_ufm_trt_cache(weights) is None, "empty trt-cache must not trigger TRT when auto-build disabled")
            (cache / "ufm_560.engine").write_bytes(b"")
            require(
                discover_ufm_trt_cache(weights) == cache,
                "discover_ufm_trt_cache must auto-discover sibling trt-cache with .engine files",
            )
        finally:
            if prev_appdata is None:
                os.environ.pop("BLITZ_APPDATA", None)
            else:
                os.environ["BLITZ_APPDATA"] = prev_appdata
            if prev_autobuild is None:
                os.environ.pop("BLITZ_UFM_TRT_AUTO_BUILD", None)
            else:
                os.environ["BLITZ_UFM_TRT_AUTO_BUILD"] = prev_autobuild

    # 7. Training defaults: SH schedule (resolution-ramp) & densify_growth (0.3%)
    session_src = (ROOT / "src" / "training" / "session.cpp").read_text(encoding="utf-8")
    require(
        "if (options.resume_checkpoint.empty() && !options.ramped_sh.has_value() && options.sh_start < 0 && !options.dc_only)\n"
        "        options.ramped_sh = true;" in session_src,
        "session.cpp must default ramped_sh to true (resolution-ramp)",
    )
    options_src = (ROOT / "src" / "training" / "options.hpp").read_text(encoding="utf-8")
    require(
        "float densify_growth = 0.003f;" in options_src,
        "options.hpp must default densify_growth to 0.003f (0.3%)",
    )
    require(
        "return ray_core_ramp.value_or(true);" in options_src,
        "options.hpp must default uses_ray_core_ramp() to true",
    )
    require(
        "densify_growth_ = d.densify_growth;" in ws_cpp and 'L"--densify-growth"' in ws_cpp,
        "workspace.cpp must bind densify_growth_ from TrainingOptions and pass --densify-growth",
    )

    print("CLI, Desktop UI, and Python defaults are hard-synced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
