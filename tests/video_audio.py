"""Exercise optional audio in rendered MP4 exports."""
import json
import array
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(*args):
    subprocess.run([str(a) for a in args], check=True, timeout=60)


def streams(ffprobe, path):
    return json.loads(subprocess.check_output([ffprobe, "-v", "error", "-show_streams",
                                               "-show_format", "-of", "json", path], timeout=30))


def level(ffmpeg, path, start):
    pcm = subprocess.check_output([ffmpeg, "-v", "error", "-ss", str(start), "-i", path,
                                   "-map", "0:a:0", "-t", "0.2", "-ac", "1", "-ar", "8000",
                                   "-f", "s16le", "-"], timeout=30)
    samples = array.array("h", pcm)
    return sum(abs(value) for value in samples) / max(1, len(samples))


def main(executable):
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return 77
    with tempfile.TemporaryDirectory(prefix="blitz-video-audio-") as folder:
        root = Path(folder)
        frames = root / "frames"
        frames.mkdir()
        for i in range(20):
            (frames / f"frame_{i:06}.ppm").write_bytes(b"P6\n128 72\n255\n" + bytes([i * 10, 70, 130]) * 128 * 72)
        audio = root / "tone.wav"
        run(ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:a", "pcm_s16le", audio)
        with_audio = root / "with.mp4"
        silent = root / "silent.mp4"
        run(executable, "encode", frames, with_audio, "--fps", 10, "--audio-source", audio,
            "--audio-start", 0.5)
        run(executable, "encode", frames, silent, "--fps", 10)
        assert [s["codec_type"] for s in streams(ffprobe, with_audio)["streams"]] == ["video", "audio"]
        assert level(ffmpeg, with_audio, 0.5) > 100
        assert [s["codec_type"] for s in streams(ffprobe, silent)["streams"]] == ["video"]
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
