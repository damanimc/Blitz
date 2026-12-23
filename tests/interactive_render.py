"""Check the persistent RGB render protocol against the one-shot renderer."""
import subprocess
import os
import sys
import tempfile
from pathlib import Path


def read_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        part = stream.read(count-len(data))
        if not part:
            raise AssertionError("Interactive renderer closed during a frame")
        data.extend(part)
    return bytes(data)


def main(executable, session_test=None):
    with tempfile.TemporaryDirectory(prefix="blitz-interactive-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes((130,80,50))*256)
        manifest = root / "dataset.blitzdata"
        manifest.write_text('BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed .3 .2 2 130 80 50 0 1\n', encoding="ascii")
        scene = root / "scene"
        subprocess.run([executable,"train",manifest,scene,"--steps","2","--cap","100",
                        "--resolution-divisor","1"],check=True,capture_output=True,timeout=30)
        cameras, model = scene / "cameras.json", scene / "scene.ply"
        one_shot = root / "one.ppm"
        subprocess.run([executable,"render",cameras,model,one_shot,"--view","0","--time","0.5"],
                       check=True,capture_output=True,timeout=30)
        rolled = root / "rolled.ppm"
        subprocess.run([executable,"render",cameras,model,rolled,"--view","0","--time","0.5",
                        "--roll","90"],check=True,capture_output=True,timeout=30)
        if session_test:
            subprocess.run([session_test,os.path.relpath(executable),
                            os.path.relpath(cameras),os.path.relpath(model)],
                           check=True,capture_output=True,timeout=30)
        with subprocess.Popen([executable,"render-interactive",cameras,model],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as child:
            assert child.stdout.readline() == b"READY 1\n"
            child.stdin.write(b"R 7 0 0.5 0 0 1 0 0 0 0\n")
            child.stdin.flush()
            header = child.stdout.readline().split()
            assert header[:4] == [b"FRAME",b"7",b"16",b"16"], header
            first = read_exact(child.stdout,int(header[4]))
            assert one_shot.read_bytes().endswith(first)
            child.stdin.write(b"R 10 0 0.5 0 0 1 0 0 0 0 90\n")
            child.stdin.flush()
            header = child.stdout.readline().split()
            assert header[:2] == [b"FRAME",b"10"], header
            turned = read_exact(child.stdout,int(header[4]))
            assert turned != first
            assert rolled.read_bytes().endswith(turned)
            child.stdin.write(b"R 11 0 0.5 0 0 1 0 0 0 0 bogus\n")
            child.stdin.flush()
            assert child.stdout.readline() == b"ERROR 11 Invalid render request\n"
            child.stdin.write(b"R 8 99 0.5 0 0 1 0 0 0 0\n")
            child.stdin.flush()
            assert child.stdout.readline() == b"ERROR 8 Invalid render request\n"
            child.stdin.write(b"R 9 0 0.5 0 0 1 0 0 0 0\nQ\n")
            child.stdin.flush()
            header = child.stdout.readline().split()
            assert header[:2] == [b"FRAME",b"9"], header
            assert read_exact(child.stdout,int(header[4])) == first
            assert child.wait(timeout=30) == 0, child.stderr.read().decode(errors="replace")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()),str(Path(sys.argv[2]).resolve()) if len(sys.argv) > 2 else None)
