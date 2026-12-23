"""Conservative focal priors; metadata is an estimate, never a fixed calibration."""
import json
import math
from pathlib import Path
import re
import shutil
import subprocess


def number(value):
    try:
        if isinstance(value, str):
            value = value.strip().removesuffix("mm").strip()
            if "/" in value:
                a, b = value.split("/")
                value = float(a) / float(b)
        result = float(value)
        return result if math.isfinite(result) and result > 0 else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def focal_from_tags(tags, width, height):
    tags = {re.sub(r"[^a-z0-9]", "", k.lower()): v for k, v in tags.items()}
    # 35mm equivalence is diagonal field of view, not horizontal sensor width.
    equivalent = next((number(tags[k]) for k in
                       ("focallengthin35mmformat", "focallengthin35mmfilm")
                       if number(tags.get(k))), None)
    if equivalent:
        return equivalent * math.hypot(width, height) / math.hypot(36, 24), "35mm-equivalent focal length"
    focal = number(tags.get("focallength"))
    # Do not substitute full sensor width: video modes may crop the sensor.
    active_width = number(tags.get("activesensorwidthmm"))
    if focal and active_width:
        return focal * width / active_width, "focal length + active sensor width"
    return None, "No usable focal prior (lens name or focal mm alone is insufficient)"


def read_video_tags(path):
    tags = {}
    warnings = []
    probe = shutil.which("ffprobe")
    if probe:
        try:
            result = subprocess.run([probe, "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "format_tags:stream_tags", "-of", "json", str(path)],
                                    capture_output=True, text=True, timeout=20, check=True)
            data = json.loads(result.stdout)
            tags.update(data.get("format", {}).get("tags", {}))
            for stream in data.get("streams", []):
                tags.update(stream.get("tags", {}))
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            warnings.append(f"ffprobe metadata unavailable: {error}")
    exiftool = shutil.which("exiftool")
    if exiftool:
        try:
            result = subprocess.run([exiftool, "-j", "-n", "-FocalLength", "-FocalLengthIn35mmFormat",
                                     "-FocalLengthIn35mmFilm", str(path)],
                                    capture_output=True, text=True, timeout=20, check=True)
            tags.update(json.loads(result.stdout)[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
            warnings.append(f"ExifTool metadata unavailable: {error}")
    return tags, warnings


def load_sources(path, names):
    if path is None:
        return {}
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) - set(names):
        raise ValueError("Metadata sources must map input image names to original video paths")
    output = {}
    for name, source in data.items():
        if not isinstance(source, str):
            raise ValueError(f"Metadata source for {name} must be a path")
        source = Path(source)
        source = source if source.is_absolute() else path.parent / source
        if not source.is_file():
            raise ValueError(f"Metadata source does not exist: {source}")
        output[name] = source
    return output


def infer_focal(pycolmap, image, width, height, source=None, cache=None):
    if source is not None:
        cache = cache if cache is not None else {}
        key = str(source)
        if key not in cache:
            cache[key] = read_video_tags(source)
        tags, warnings = cache[key]
        focal, reason = focal_from_tags(tags, width, height)
        return focal, {"source": key, "reason": reason, "warnings": warnings}
    try:
        lens = pycolmap.infer_camera_from_image(str(image))
        if lens.has_prior_focal_length and lens.width == width and lens.height == height:
            return float(lens.focal_length), {"source": str(image), "reason": "COLMAP EXIF focal prior"}
        return None, {"source": str(image), "reason": "No usable EXIF focal prior"}
    except (OSError, RuntimeError, ValueError) as error:
        return None, {"source": str(image), "reason": f"EXIF unavailable: {error}"}
