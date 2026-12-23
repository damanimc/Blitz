"""Exercise video-decoded visual synchronization without an audio track."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main(executable: Path) -> int:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        return 77
    with tempfile.TemporaryDirectory(prefix="blitz-visual-sync-") as temporary:
        root = Path(temporary)
        original = root / "original.mp4"
        delayed = root / "delayed.mp4"
        silent = root / "silent.mp4"
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "testsrc2=size=96x64:rate=25", "-t", "8", "-an", "-c:v", "mpeg4",
                        original], check=True, timeout=30)
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", original,
                        "-vf", "tpad=start_mode=clone:start_duration=0.4", "-an",
                        "-c:v", "mpeg4", delayed], check=True, timeout=30)
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "color=c=gray:size=96x64:rate=25", "-t", "8", "-an", "-c:v",
                        "mpeg4", silent], check=True, timeout=30)
        for mode in ("visual", "auto"):
            output = root / f"{mode}.txt"
            subprocess.run([executable, "align-media", output, mode, "-", "-",
                            original, delayed], check=True, capture_output=True, timeout=45)
            lines = output.read_text(encoding="utf-8").splitlines()
            assert lines[0] == "BLITZ_ALIGNMENT 1" and len(lines) == 4, lines
            assert abs(float(lines[3]) - float(lines[2]) - .4) <= .08, lines
        capture = root / "capture.blitzcapture"
        capture.write_text(
            'BLITZ_CAPTURE 1\n'
            'video "original.mp4" 50 50 48 32 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'video "delayed.mp4" 50 50 48 32 1 0 0 -0.2 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 200 100 70 0 1\n', encoding="utf-8")
        prepared = root / "prepared.json"
        subprocess.run([executable, "prepare", capture, prepared, "--sync", "visual",
                        "--start", "1", "--end", "2", "--fps", "5",
                        "--frame-format", "ppm"], check=True, capture_output=True, timeout=45)
        assert len(json.loads(prepared.read_text(encoding="utf-8"))["views"]) == 10
        failed = root / "failed.txt"
        result = subprocess.run([executable, "align-media", failed, "visual", "-", "-",
                                 original, silent], capture_output=True, text=True, timeout=45)
        assert result.returncode and not failed.exists(), result
        audible = root / "audible.mp4"
        shifted_audio = root / "shifted-audio.mp4"
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "color=c=gray:size=96x64:rate=25", "-f", "lavfi", "-i",
                        "anoisesrc=d=8:c=white:seed=51", "-t", "8", "-c:v", "mpeg4",
                        "-c:a", "aac", audible], check=True, timeout=30)
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", audible,
                        "-af", "adelay=400", "-c:v", "copy", "-c:a", "aac",
                        shifted_audio], check=True, timeout=30)
        for mode in ("audio", "auto"):
            output = root / f"{mode}-audio.txt"
            subprocess.run([executable, "align-media", output, mode, "-", "-",
                            audible, shifted_audio], check=True, capture_output=True, timeout=45)
            lines = output.read_text(encoding="utf-8").splitlines()
            assert abs(float(lines[3]) - float(lines[2]) - .4) <= .03, lines
        source_both = root / "source-both.mp4"
        delayed_picture = root / "delayed-picture.mp4"
        for picture, target in ((original, source_both), (delayed, delayed_picture)):
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", picture,
                            "-i", audible, "-map", "0:v:0", "-map", "1:a:0",
                            "-c", "copy", "-shortest", target], check=True, timeout=30)
        conflict = root / "conflict.txt"
        subprocess.run([executable, "align-media", conflict, "auto", "-", "-",
                        source_both, delayed_picture], check=True, capture_output=True, timeout=45)
        lines = conflict.read_text(encoding="utf-8").splitlines()
        assert abs(float(lines[3]) - float(lines[2]) - .4) <= .08, lines
        long_audio = root / "long-audio.mp4"
        late_audio = root / "late-audio.mp4"
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "color=c=gray:size=32x24:rate=5", "-f", "lavfi", "-i",
                        "anoisesrc=d=80:c=white:seed=93", "-t", "80", "-c:v", "mpeg4",
                        "-c:a", "aac", long_audio], check=True, timeout=45)
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", long_audio,
                        "-af", "adelay=40000", "-c:v", "copy", "-c:a", "aac",
                        late_audio], check=True, timeout=45)
        wide = root / "wide-audio.txt"
        subprocess.run([executable, "align-media", wide, "auto", "-", "-",
                        long_audio, late_audio], check=True, capture_output=True, timeout=60)
        lines = wide.read_text(encoding="utf-8").splitlines()
        assert abs(float(lines[3]) - float(lines[2]) - 40) <= .03, lines
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
