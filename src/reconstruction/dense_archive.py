"""Compact single-file binary archive blocks for dense.bin and init.bin."""

import ctypes
import json
import os
import queue
import re
import shutil
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

_XPRESS_HUFF = 4
_CABINET = ctypes.windll.Cabinet
_THREAD_CODECS = threading.local()

TIMED_TRACK_DTYPE = np.dtype([("xyz", "<f4", 3), ("deg", "u1")], align=False)
TIMED_OBS_DTYPE = np.dtype(
    [("cam", "u1"), ("gx", "<u2"), ("gy", "<u2"), ("rgb", "u1", 3)],
    align=False,
)


def _get_compressor() -> ctypes.c_void_p | None:
    handle = getattr(_THREAD_CODECS, "compressor", None)
    if handle is None:
        h = ctypes.c_void_p()
        if not _CABINET.CreateCompressor(_XPRESS_HUFF, None, ctypes.byref(h)):
            return None
        _THREAD_CODECS.compressor = h
        handle = h
    return handle


def _get_decompressor() -> ctypes.c_void_p:
    handle = getattr(_THREAD_CODECS, "decompressor", None)
    if handle is None:
        h = ctypes.c_void_p()
        if not _CABINET.CreateDecompressor(_XPRESS_HUFF, None, ctypes.byref(h)):
            raise RuntimeError("Cannot initialize XPRESS_HUFF decompressor")
        _THREAD_CODECS.decompressor = h
        handle = h
    return handle


def _xpress_compress(data: bytes) -> bytes:
    if not data:
        return b""
    handle = _get_compressor()
    if handle is None:
        return data
    out_cap = max(len(data), 64)
    out_buf = getattr(_THREAD_CODECS, "out_buf", None)
    if out_buf is None or len(out_buf) < out_cap:
        try:
            out_buf = ctypes.create_string_buffer(out_cap)
            _THREAD_CODECS.out_buf = out_buf
        except MemoryError:
            return data
    comp_size = ctypes.c_size_t()
    ok = _CABINET.Compress(handle, data, len(data), out_buf, len(out_buf), ctypes.byref(comp_size))
    if ok and 0 < comp_size.value < len(data):
        return ctypes.string_at(out_buf, comp_size.value)
    return data


def _xpress_decompress(data: bytes, raw_size: int) -> bytes:
    handle = _get_decompressor()
    out_buf = ctypes.create_string_buffer(raw_size)
    actual = ctypes.c_size_t()
    ok = _CABINET.Decompress(handle, data, len(data), out_buf, raw_size, ctypes.byref(actual))
    if not ok or actual.value != raw_size:
        raise RuntimeError("Cannot decompress binary archive block")
    return out_buf.raw


def compress_planes(raw_bytes: bytes, rows: int, stride: int) -> bytes:
    if rows == 0 or stride == 0:
        return b""
    raw_len = rows * stride
    if len(raw_bytes) != raw_len:
        raise ValueError(f"Expected {raw_len} raw bytes, got {len(raw_bytes)}")
    crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
    planes = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, stride).T.tobytes()
    comp = _xpress_compress(planes)
    if len(comp) >= raw_len:
        comp = raw_bytes
    return struct.pack("<4sIII", b"BZP1", raw_len, len(comp), crc) + comp


def decompress_planes(buf: memoryview | bytes, pos: int, rows: int, stride: int) -> tuple[bytes, int]:
    if rows == 0 or stride == 0:
        return b"", pos
    if pos + 16 > len(buf):
        raise ValueError("Truncated binary archive chunk header")
    magic, raw_len, comp_len, expected_crc = struct.unpack_from("<4sIII", buf, pos)
    expected_raw = rows * stride
    if magic != b"BZP1" or raw_len != expected_raw or comp_len <= 0 or comp_len > raw_len or pos + 16 + comp_len > len(buf):
        raise ValueError("Invalid binary archive chunk header")
    payload = bytes(buf[pos + 16 : pos + 16 + comp_len])
    if comp_len == raw_len:
        raw = payload
    else:
        planes = _xpress_decompress(payload, raw_len)
        raw = np.frombuffer(planes, dtype=np.uint8).reshape(stride, rows).T.tobytes()
    if (zlib.crc32(raw) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("Binary archive chunk CRC mismatch")
    return raw, pos + 16 + comp_len


def _morton3d_16(q: np.ndarray) -> np.ndarray:
    x = (q[:, 0] >> 6).astype(np.uint32)
    y = (q[:, 1] >> 6).astype(np.uint32)
    z = (q[:, 2] >> 6).astype(np.uint32)

    def part(v):
        v = (v | (v << 16)) & np.uint32(0x030000FF)
        v = (v | (v << 8)) & np.uint32(0x0300F00F)
        v = (v | (v << 4)) & np.uint32(0x030C30C3)
        v = (v | (v << 2)) & np.uint32(0x09249249)
        return v

    return part(x) | (part(y) << np.uint32(1)) | (part(z) << np.uint32(2))


def encode_depth_block(depth_2d: np.ndarray) -> tuple[bytes, int, int]:
    height, width = depth_2d.shape
    valid = np.isfinite(depth_2d) & (depth_2d > 0)
    values = np.where(valid, depth_2d, 0).astype("<f4", copy=False)
    with np.errstate(over="ignore"):
        halves = values.astype("<f2")
    if np.array_equal(halves, values):
        return compress_planes(halves.tobytes(), height * width, 2), width, height
    return b"BDP4" + compress_planes(values.tobytes(), height * width, 4), width, height


def decode_depth_block(chunk: bytes, width: int, height: int) -> np.ndarray:
    full = chunk.startswith(b"BDP4")
    raw, _ = decompress_planes(memoryview(chunk), 4 if full else 0, width * height, 4 if full else 2)
    arr = np.frombuffer(raw, dtype="<f4" if full else "<f2").astype(np.float32).reshape(height, width)
    arr[~(np.isfinite(arr) & (arr > 0))] = 0.0
    return arr


# A NaN bbox prefix distinguishes owner rows from legacy quantized frames.
_OWNER_MAGIC = b"\x00\x00\xc0\x7fBDF2"
_OWNER_COMPACT_MAGIC = b"\x00\x00\xc0\x7fBDF3"
_OWNER_COMPACT_DTYPE = np.dtype([("xyz", "<f4", (3,)), ("vel", "<f2", (3,)), ("rgb", "u1", (3,))])


def encode_dense_frame(owners):
    n = len(owners.xyz)
    rec = np.empty(n, dtype=_OWNER_COMPACT_DTYPE)
    rec["xyz"] = np.asarray(owners.xyz, dtype="<f4")
    rec["vel"] = np.clip(np.asarray(owners.velocity, dtype=np.float32), -65504.0, 65504.0).astype("<f2")
    rec["rgb"] = np.rint(np.clip(np.asarray(owners.rgb, dtype=np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    blob = _OWNER_COMPACT_MAGIC + compress_planes(rec.tobytes(), n, _OWNER_COMPACT_DTYPE.itemsize)
    if owners.motion_known is not None or owners.camera is not None:
        camera = np.full(n, 32767, np.uint16) if owners.camera is None else np.asarray(owners.camera)
        if owners.camera is not None and ((camera < 0).any() or (camera >= 32767).any()):
            raise ValueError("Invalid source camera index")
        known = np.ones(n, np.uint16) if owners.motion_known is None else owners.motion_known.astype(np.uint16)
        labels = (camera.astype(np.uint16) | (known << 15)).astype("<u2")
        blob += b"OBS1" + compress_planes(labels.tobytes(), n, 2)
    if owners.exposure_times is not None:
        blob += compress_planes(np.asarray(owners.exposure_times, dtype="<f8").tobytes(), n, 8)
    moving = np.count_nonzero(np.any(owners.velocity != 0, axis=1))
    return blob, n - moving, int(moving)


def encode_timed_frame(
    xyz: np.ndarray,
    obs_deg: np.ndarray,
    cam_slot: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    rgb_u8: np.ndarray,
) -> tuple[bytes, int, int]:
    """Encode lossless FP32 timing-corrected multi-view tracks and per-camera grid observations."""
    xyz = np.ascontiguousarray(xyz, dtype="<f4")
    obs_deg = np.ascontiguousarray(obs_deg, dtype=np.uint8)
    cam_slot = np.ascontiguousarray(cam_slot, dtype=np.uint8)
    gx = np.ascontiguousarray(gx, dtype="<u2")
    gy = np.ascontiguousarray(gy, dtype="<u2")
    rgb_u8 = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    m = len(xyz)
    k = len(cam_slot)
    if m == 0 or k == 0:
        return b"", 0, 0
    if int(obs_deg.astype(np.int64).sum()) != k:
        raise ValueError(f"Timed frame observation degree sum {int(obs_deg.astype(np.int64).sum())} != {k}")
    if m > 1:
        bmin = xyz.min(axis=0)
        bspan = np.maximum(xyz.max(axis=0) - bmin, 1e-6)
        q = np.rint((xyz - bmin) / bspan * 65535.0).clip(0, 65535).astype("<u2")
        order = np.argsort(_morton3d_16(q), kind="mergesort")
        ends = np.cumsum(obs_deg, dtype=np.int64)
        starts = ends - obs_deg
        xyz = xyz[order]
        obs_deg = obs_deg[order]
        new_starts = np.cumsum(obs_deg, dtype=np.int64) - obs_deg
        perm = np.repeat(starts[order] - new_starts, obs_deg)
        del q, order, ends, starts, new_starts
        # Offset in chunks to avoid a second full 64-bit observation array.
        for begin in range(0, k, 1 << 20):
            end = min(k, begin + (1 << 20))
            perm[begin:end] += np.arange(begin, end, dtype=np.int64)
        cam_slot = cam_slot[perm]
        gx = gx[perm]
        gy = gy[perm]
        rgb_u8 = rgb_u8[perm]
        del perm

    tr_rec = np.empty(m, dtype=TIMED_TRACK_DTYPE)
    tr_rec["xyz"] = xyz
    tr_rec["deg"] = obs_deg
    ob_rec = np.empty(k, dtype=TIMED_OBS_DTYPE)
    ob_rec["cam"] = cam_slot
    ob_rec["gx"] = gx
    ob_rec["gy"] = gy
    ob_rec["rgb"] = rgb_u8
    blob = compress_planes(tr_rec.tobytes(), m, TIMED_TRACK_DTYPE.itemsize) + compress_planes(
        ob_rec.tobytes(), k, TIMED_OBS_DTYPE.itemsize
    )
    return blob, m, k


def decode_timed_frame(chunk: bytes, track_count: int, obs_count: int):
    """Decode timing-corrected multi-view tracks and per-camera observations."""
    if track_count == 0 or obs_count == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.uint16),
            np.empty((0, 3), dtype=np.uint8),
        )
    mv = memoryview(chunk)
    raw_tr, pos = decompress_planes(mv, 0, track_count, TIMED_TRACK_DTYPE.itemsize)
    raw_ob, _ = decompress_planes(mv, pos, obs_count, TIMED_OBS_DTYPE.itemsize)
    tr = np.frombuffer(raw_tr, dtype=TIMED_TRACK_DTYPE)
    ob = np.frombuffer(raw_ob, dtype=TIMED_OBS_DTYPE)
    return (
        tr["xyz"].astype(np.float32, copy=True),
        tr["deg"].copy(),
        ob["cam"].copy(),
        ob["gx"].astype(np.uint16, copy=True),
        ob["gy"].astype(np.uint16, copy=True),
        ob["rgb"].copy(),
    )


def downsample_depth_min(depth_2d: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Min-pool positive depths onto (target_h, target_w) so packed depth_blocks stay dense and compact."""
    h, w = depth_2d.shape
    if (w, h) == (target_w, target_h):
        return depth_2d
    valid = np.isfinite(depth_2d) & (depth_2d > 0)
    if not valid.any():
        return np.zeros((target_h, target_w), dtype=np.float32)
    ys, xs = np.nonzero(valid)
    gx = np.clip(((xs + 0.5) * target_w / float(w)).astype(np.intp), 0, target_w - 1)
    gy = np.clip(((ys + 0.5) * target_h / float(h)).astype(np.intp), 0, target_h - 1)
    buf = np.full(target_h * target_w, np.inf, dtype=np.float32)
    np.minimum.at(buf, gy * target_w + gx, depth_2d[ys, xs].astype(np.float32, copy=False))
    buf[~np.isfinite(buf)] = 0.0
    return buf.reshape(target_h, target_w)


def decode_dense_frame(chunk: bytes, static_count: int, moving_count: int):
    total = static_count + moving_count
    if total == 0:
        empty = np.empty((0, 3), dtype=np.float32)
        return empty, empty.copy(), empty.copy()
    mv = memoryview(chunk)
    bmin = np.frombuffer(mv[:12], dtype="<f4")
    bspan = np.frombuffer(mv[12:24], dtype="<f4")
    scale = bspan / 65535.0
    pos = 24
    xyz_parts, rgb_parts, vel_parts = [], [], []
    if static_count > 0:
        raw, pos = decompress_planes(mv, pos, static_count, 9)
        mat = np.frombuffer(raw, dtype=np.uint8).reshape(static_count, 9)
        dq = np.frombuffer(np.ascontiguousarray(mat[:, :6]).tobytes(), dtype="<u2").reshape(static_count, 3)
        q = (np.cumsum(dq.astype(np.uint64), axis=0) & 0xFFFF).astype(np.float32)
        dc = mat[:, 6:9]
        c = (np.cumsum(dc.astype(np.uint32), axis=0) & 0xFF).astype(np.float32) / 255.0
        xyz_parts.append(bmin + q * scale)
        rgb_parts.append(c)
        vel_parts.append(np.zeros((static_count, 3), dtype=np.float32))
    if moving_count > 0:
        raw, pos = decompress_planes(mv, pos, moving_count, 15)
        mat = np.frombuffer(raw, dtype=np.uint8).reshape(moving_count, 15)
        dq = np.frombuffer(np.ascontiguousarray(mat[:, :6]).tobytes(), dtype="<u2").reshape(moving_count, 3)
        q = (np.cumsum(dq.astype(np.uint64), axis=0) & 0xFFFF).astype(np.float32)
        dc = mat[:, 6:9]
        c = (np.cumsum(dc.astype(np.uint32), axis=0) & 0xFF).astype(np.float32) / 255.0
        v = np.frombuffer(np.ascontiguousarray(mat[:, 9:15]).tobytes(), dtype="<f2").reshape(moving_count, 3).astype(np.float32)
        xyz_parts.append(bmin + q * scale)
        rgb_parts.append(c)
        vel_parts.append(v)
    return (
        np.vstack(xyz_parts) if len(xyz_parts) > 1 else xyz_parts[0],
        np.vstack(rgb_parts) if len(rgb_parts) > 1 else rgb_parts[0],
        np.vstack(vel_parts) if len(vel_parts) > 1 else vel_parts[0],
    )


def encode_trajectory_block(
    xyz: np.ndarray,
    rgb: np.ndarray,
    time_arr: np.ndarray,
    duration_arr: np.ndarray,
    velocity_arr: np.ndarray,
    scales_arr: np.ndarray | None = None,
) -> tuple[bytes, int, int]:
    n = len(xyz)
    if n == 0:
        return b"", 0, 0
    scales = np.zeros(n, dtype="<f4") if scales_arr is None else np.asarray(scales_arr, dtype="<f4")
    colors = rgb.astype(np.float32)/255 if rgb.dtype == np.uint8 else rgb
    rows = np.column_stack((xyz, time_arr, duration_arr, scales, colors, velocity_arr)).astype("<f4", copy=False)
    moving = int(np.count_nonzero(np.any(velocity_arr != 0, axis=1)))
    return b"BTR2" + compress_planes(rows.tobytes(), n, 48), n-moving, moving



_VIEW_LINE_RE = re.compile(r'^\s*view\s+"((?:[^"\\]|\\.)*)"\s+(\S+)\s+([01])(?:\s|$)')
_MASK_LINE_RE = re.compile(r'^\s*mask\s+(\d+)\s+"((?:[^"\\]|\\.)*)"')
_DEPTH_LINE_RE = re.compile(r'^\s*depth\s+(\d+)\s+"((?:[^"\\]|\\.)*)"')
_AUDIO_LINE_RE = re.compile(r'^#\s*source_audio\s+"((?:[^"\\]|\\.)*)"')


def _read_header_prefix(manifest: Path) -> tuple[bytes, bool, int]:
    """Read header up to NUL (JSON+binary) or '# binary_payload\\n' (legacy) without loading payload."""
    chunks = []
    pos = 0
    with Path(manifest).open("rb") as fh:
        while True:
            buf = fh.read(65536)
            if not buf:
                return b"".join(chunks), False, 0
            nul = buf.find(b"\x00")
            if nul != -1:
                chunks.append(buf[:nul])
                return b"".join(chunks), True, pos + nul + 1
            chunks.append(buf)
            pos += len(buf)
            joined = b"".join(chunks) if len(chunks) <= 4 else (chunks[-2] + chunks[-1])
            marker = joined.find(b"\n# binary_payload")
            if marker != -1:
                full = b"".join(chunks)
                idx = full.find(b"\n# binary_payload")
                end = full.find(b"\n", idx + 1)
                if end != -1:
                    return full[:idx + 1], True, end + 1


def parse_gain_record(rec) -> list:
    if isinstance(rec, (list, tuple)):
        return [int(rec[0]), float(rec[1]), float(rec[2]), float(rec[3])]
    parts = str(rec).strip().split()
    if len(parts) == 5 and parts[0] == "camera_gain":
        return [int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])]
    raise ValueError(f"Invalid camera_gain record: {rec!r}")


def load_dataset_header(manifest: Path, include_records: bool = False) -> tuple[dict, bool, int]:
    """Load dataset metadata dict from dataset.json, dense.bin, init.bin, or legacy BLITZ_DATASET 1."""
    manifest = Path(manifest)
    raw, has_binary, payload_base = _read_header_prefix(manifest)
    stripped = raw.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith(b"{"):
        doc = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(doc, dict) or doc.get("version") != 1:
            raise ValueError(f"Expected dataset JSON version 1 in {manifest}")
        if "format" in doc and doc["format"] != "dataset":
            raise ValueError(f"Expected dataset JSON format in {manifest}")
        return doc, has_binary, payload_base

    lines = raw.decode("utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != "BLITZ_DATASET 1":
        raise ValueError("Expected dataset JSON or BLITZ_DATASET 1")
    doc = {"format": "dataset", "version": 1, "views": []}
    gains = []
    depth_blocks = []
    dense_frames = []
    records = []
    for line in lines[1:]:
        s = line.strip()
        if not s or s == "# binary_payload":
            if s == "# binary_payload":
                break
            continue
        if s.startswith("# capture_fps "):
            doc["capture_fps"] = float(s.split()[2])
            continue
        if s == "# blitz-dense 1":
            doc["blitz_dense"] = 1
            continue
        ma = _AUDIO_LINE_RE.match(s)
        if ma:
            doc["source_audio"] = re.sub(r"\\(.)", r"\1", ma.group(1))
            continue
        if s.startswith("#"):
            continue
        if s.startswith("frame_interval "):
            doc["frame_interval"] = float(s.split()[1])
            continue
        mv = _VIEW_LINE_RE.match(line)
        if mv:
            rel_img = re.sub(r"\\(.)", r"\1", mv.group(1))
            t = float(mv.group(2))
            ho = mv.group(3) == "1"
            cal = [float(x) for x in line[mv.end():].split("#", 1)[0].split()]
            if len(cal) != 16:
                raise ValueError(f"Invalid view {len(doc['views'])}")
            doc["views"].append(
                {
                    "image": rel_img,
                    "time": t,
                    "held_out": ho,
                    "intrinsics": cal[:4],
                    "world_to_camera": cal[4:],
                }
            )
            continue
        mm = _MASK_LINE_RE.match(line)
        if mm:
            vi = int(mm.group(1))
            doc["views"][vi]["mask"] = re.sub(r"\\(.)", r"\1", mm.group(2))
            continue
        md = _DEPTH_LINE_RE.match(line)
        if md:
            vi = int(md.group(1))
            doc["views"][vi]["depth"] = re.sub(r"\\(.)", r"\1", md.group(2))
            continue
        if s.startswith("camera_gain "):
            gains.append(parse_gain_record(s))
            continue
        mdb = _DEPTH_BLOCK_RE.match(line)
        if mdb:
            rel = re.sub(r"\\(.)", r"\1", mdb.group(2))
            depth_blocks.append(
                [int(mdb.group(1)), rel, int(mdb.group(3)), int(mdb.group(4)), int(mdb.group(5)), int(mdb.group(6))]
            )
            continue
        mdf = _DENSE_FRAME_RE.match(line)
        if mdf:
            dense_frames.append(
                [
                    int(mdf.group(1)),
                    float(mdf.group(2)),
                    int(mdf.group(3)),
                    int(mdf.group(4)),
                    int(mdf.group(5)),
                    int(mdf.group(6)),
                ]
            )
            continue
        if include_records:
            records.append(s)
    if gains:
        doc["camera_gains"] = gains
    if depth_blocks:
        doc["depth_blocks"] = depth_blocks
    if dense_frames:
        doc["dense_frames"] = dense_frames
    if include_records and records:
        doc["records"] = records
    return doc, has_binary, 0


def clone_dataset_metadata(src_doc: dict, camera_gain_records=None, clear_depths: bool = True) -> dict:
    """Copy view & clip metadata for writing dense.bin or init.bin."""
    out = {"format": "dataset", "version": 1, "blitz_dense": 1}
    if "capture_fps" in src_doc and src_doc["capture_fps"] is not None:
        out["capture_fps"] = float(src_doc["capture_fps"])
    if "frame_interval" in src_doc and src_doc["frame_interval"] is not None:
        out["frame_interval"] = float(src_doc["frame_interval"])
    if "source_audio" in src_doc and src_doc["source_audio"]:
        out["source_audio"] = src_doc["source_audio"]
    views = []
    embedded_gains = []
    for idx, v in enumerate(src_doc.get("views", [])):
        vc = {
            "image": v["image"],
            "time": float(v["time"]),
            "held_out": bool(v["held_out"]),
            "intrinsics": [float(x) for x in v["intrinsics"]],
            "world_to_camera": [float(x) for x in v["world_to_camera"]],
        }
        if v.get("mask"):
            vc["mask"] = v["mask"]
        if not clear_depths and v.get("depth"):
            vc["depth"] = v["depth"]
        if not camera_gain_records and v.get("camera_gain"):
            g = v["camera_gain"]
            embedded_gains.append([idx, float(g[0]), float(g[1]), float(g[2])])
        views.append(vc)
    out["views"] = views
    if camera_gain_records:
        gains = [parse_gain_record(r) for r in camera_gain_records]
        if gains:
            out["camera_gains"] = gains
    elif src_doc.get("camera_gains"):
        out["camera_gains"] = [parse_gain_record(r) for r in src_doc["camera_gains"]]
    elif embedded_gains:
        out["camera_gains"] = embedded_gains
    return out


class DenseReconstructionWriter:
    """Streams dense_frame and depth_block chunks into a single self-contained dense.bin file."""

    _HEADER_RESERVE = 4 * 1024 * 1024  # 4 MiB reserved prefix avoids copying multi-GB payloads on finish()

    def __init__(self, source_manifest: Path, output_manifest: Path):
        self.source = Path(source_manifest)
        self.output = Path(output_manifest)
        self._tmp_payload = NamedTemporaryFile(
            mode="w+b", dir=self.output.parent, prefix=".dense-payload-", suffix=".tmp", delete=False
        )
        self.payload_path = Path(self._tmp_payload.name)
        self._tmp_payload.seek(self._HEADER_RESERVE)
        self.rel_offset = 0
        self.frames = []  # (index, stamp, static_count, moving_count, rel_offset, size)
        self.timed_frames = []  # (index, stamp, gw, gh, views, track_count, obs_count, rel_offset, size)
        self.depths = []  # (view_idx, rel_offset, size, width, height)
        self.filter_settings = None
        self.filter_batches = []
        self._enc_pool = ThreadPoolExecutor(max_workers=min(6, max(2, (os.cpu_count() or 4) // 2)))
        self._bg_queue: queue.Queue = queue.Queue(maxsize=6)
        self._bg_error: BaseException | None = None
        self._bg_thread = threading.Thread(target=self._bg_worker, daemon=True)
        self._bg_thread.start()

    def _bg_worker(self):
        while True:
            item = self._bg_queue.get()
            if item is None:
                self._bg_queue.task_done()
                return
            try:
                kind, args = item
                if kind == "frame":
                    index, stamp, fut = args
                    blob, st_cnt, mv_cnt = fut.result()
                    self._tmp_payload.write(blob)
                    self.frames.append((index, stamp, st_cnt, mv_cnt, self.rel_offset, len(blob)))
                    self.rel_offset += len(blob)
                elif kind == "timed":
                    index, stamp, grid_w, grid_h, view_indices, fut = args
                    blob, tr_cnt, ob_cnt = fut.result()
                    if tr_cnt != 0 and ob_cnt != 0:
                        self._tmp_payload.write(blob)
                        self.timed_frames.append(
                            (
                                int(index),
                                float(stamp),
                                int(grid_w),
                                int(grid_h),
                                [int(v) for v in view_indices],
                                int(tr_cnt),
                                int(ob_cnt),
                                self.rel_offset,
                                len(blob),
                            )
                        )
                        self.rel_offset += len(blob)
                elif kind == "filter":
                    frame_ids, fut = args
                    encoded = fut.result()
                    arrays = []
                    for shape, dtype_str, blob in encoded:
                        arrays.append([shape, dtype_str, self.rel_offset, len(blob)])
                        self._tmp_payload.write(blob)
                        self.rel_offset += len(blob)
                    self.filter_batches.append([frame_ids, arrays])
            except BaseException as exc:
                if self._bg_error is None:
                    self._bg_error = exc
            finally:
                self._bg_queue.task_done()

    def _check_bg_error(self):
        if self._bg_error is not None:
            raise self._bg_error

    def _flush_bg(self):
        if self._bg_thread.is_alive():
            self._bg_queue.put(None)
            self._bg_thread.join()
        self._enc_pool.shutdown(wait=True)
        self._check_bg_error()

    @staticmethod
    def _encode_filter_batch(cpu_arrays):
        encoded = []
        for data in cpu_arrays:
            stride = int(np.prod(data.shape[1:])) * data.itemsize
            blob = compress_planes(data.tobytes(), len(data), stride)
            encoded.append((list(data.shape), data.dtype.str, blob))
        return encoded

    def write_filter_batch(self, frame, tracks):
        self._check_bg_error()
        frame_ids = [int(index) for index, _ in frame]
        cpu_arrays = [tensor.detach().cpu().contiguous().numpy() for tensor in tracks]
        fut = self._enc_pool.submit(self._encode_filter_batch, cpu_arrays)
        self._bg_queue.put(("filter", (frame_ids, fut)))

    def _write_filter_batch_sync(self, frame_ids, cpu_arrays):
        arrays = []
        for data in cpu_arrays:
            stride = int(np.prod(data.shape[1:])) * data.itemsize
            blob = compress_planes(data.tobytes(), len(data), stride)
            arrays.append([list(data.shape), data.dtype.str, self.rel_offset, len(blob)])
            self._tmp_payload.write(blob)
            self.rel_offset += len(blob)
        self.filter_batches.append([frame_ids, arrays])

    def write_frame(self, index: int, owners):
        self._check_bg_error()
        fut = self._enc_pool.submit(encode_dense_frame, owners)
        self._bg_queue.put(("frame", (index, float(owners.time), fut)))

    def _write_frame_sync(self, index: int, owners):
        blob, st_cnt, mv_cnt = encode_dense_frame(owners)
        self._tmp_payload.write(blob)
        self.frames.append((index, float(owners.time), st_cnt, mv_cnt, self.rel_offset, len(blob)))
        self.rel_offset += len(blob)

    def write_timed_frame(
        self,
        index: int,
        stamp: float,
        grid_w: int,
        grid_h: int,
        view_indices: list[int],
        xyz: np.ndarray,
        obs_deg: np.ndarray,
        cam_slot: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        rgb_u8: np.ndarray,
    ):
        self._check_bg_error()
        fut = self._enc_pool.submit(encode_timed_frame, xyz, obs_deg, cam_slot, gx, gy, rgb_u8)
        self._bg_queue.put(("timed", (index, stamp, grid_w, grid_h, view_indices, fut)))

    def _write_timed_frame_sync(
        self,
        index: int,
        stamp: float,
        grid_w: int,
        grid_h: int,
        view_indices: list[int],
        xyz: np.ndarray,
        obs_deg: np.ndarray,
        cam_slot: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        rgb_u8: np.ndarray,
    ):
        blob, tr_cnt, ob_cnt = encode_timed_frame(xyz, obs_deg, cam_slot, gx, gy, rgb_u8)
        if tr_cnt == 0 or ob_cnt == 0:
            return
        self._tmp_payload.write(blob)
        self.timed_frames.append(
            (
                int(index),
                float(stamp),
                int(grid_w),
                int(grid_h),
                [int(v) for v in view_indices],
                int(tr_cnt),
                int(ob_cnt),
                self.rel_offset,
                len(blob),
            )
        )
        self.rel_offset += len(blob)

    def write_depths(
        self,
        depth_output,
        depth_edge_relative: float = 0.0,
        target_grid: tuple[int, int] | None = None,
        max_dimension: int | None = None,
    ):
        self._flush_bg()
        from depth_output import depth_edge_mask

        views = sorted(depth_output.views)
        if not views:
            return

        def encode_view(view_idx):
            arr = np.asarray(depth_output.mapped(view_idx), dtype=np.float32)
            grid = target_grid
            if grid is None and max_dimension is not None and max(arr.shape) > max_dimension:
                scale = max_dimension/max(arr.shape)
                grid = tuple(max(1, round(n*scale)) for n in arr.shape[::-1])
            if grid is not None and (arr.shape[1] > grid[0] or arr.shape[0] > grid[1]):
                arr = downsample_depth_min(arr, *grid)
            if depth_edge_relative:
                arr = arr.copy()
                arr[depth_edge_mask(arr, depth_edge_relative)] = 0.0
            if not arr.any():
                return None
            blob, w, h = encode_depth_block(arr)
            return (view_idx, blob, w, h)

        workers = min(len(views), max(1, min(8, os.cpu_count() or 4)))
        if workers <= 1:
            encoded = [encode_view(v) for v in views]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                encoded = list(pool.map(encode_view, views))
        for item in encoded:
            if item is None:
                continue
            view_idx, blob, w, h = item
            self._tmp_payload.write(blob)
            self.depths.append((view_idx, self.rel_offset, len(blob), w, h))
            self.rel_offset += len(blob)

    def finish(self, camera_gain_records=None, overwrite: bool = True) -> list[tuple[int, int, int, int, int]]:
        """Finalize dense.bin and return [(view_idx, abs_offset, size, w, h), ...] for init.bin."""
        self._flush_bg()
        src_doc, _, _ = load_dataset_header(self.source, include_records=False)
        out_doc = clone_dataset_metadata(src_doc, camera_gain_records=camera_gain_records, clear_depths=True)
        if self.filter_settings is not None:
            out_doc["filter_settings"] = self.filter_settings
            out_doc["filter_batches"] = self.filter_batches
        if self.depths:
            out_doc["depth_blocks"] = [
                [int(view_idx), "", int(rel_off), int(sz), int(w), int(h)]
                for view_idx, rel_off, sz, w, h in self.depths
            ]
        if self.frames:
            out_doc["dense_frames"] = [
                [int(idx), float(stamp), int(st_c), int(mv_c), int(rel_off), int(sz)]
                for idx, stamp, st_c, mv_c, rel_off, sz in self.frames
            ]
        if self.timed_frames:
            out_doc["timed_frames"] = [
                [int(idx), float(stamp), int(gw), int(gh), views, int(tr_c), int(ob_c), int(rel_off), int(sz)]
                for idx, stamp, gw, gh, views, tr_c, ob_c, rel_off, sz in self.timed_frames
            ]
        header_json = json.dumps(out_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(header_json) + 2 <= self._HEADER_RESERVE:
            # Fast zero-copy path: write padded JSON header into the reserved prefix and rename in-place.
            pad = self._HEADER_RESERVE - len(header_json) - 2
            self._tmp_payload.seek(0)
            self._tmp_payload.write(header_json)
            if pad:
                self._tmp_payload.write(b" " * pad)
            self._tmp_payload.write(b"\n\x00")
            self._tmp_payload.close()
            base = self._HEADER_RESERVE
            try:
                if overwrite:
                    os.replace(self.payload_path, self.output)
                else:
                    os.link(self.payload_path, self.output)
                    self.payload_path.unlink(missing_ok=True)
            except BaseException:
                self.payload_path.unlink(missing_ok=True)
                raise
            return [(view_idx, base + rel_off, sz, w, h) for view_idx, rel_off, sz, w, h in self.depths]

        self._tmp_payload.close()
        header_bytes = header_json + b"\n\x00"
        base = len(header_bytes)
        pending = None
        try:
            with NamedTemporaryFile(
                mode="wb", dir=self.output.parent, prefix=".dense-out-", suffix=".pending", delete=False
            ) as out:
                pending = Path(out.name)
                out.write(header_bytes)
                with self.payload_path.open("rb") as payload_in:
                    payload_in.seek(self._HEADER_RESERVE)
                    shutil.copyfileobj(payload_in, out, length=16 * 1024 * 1024)
            if overwrite:
                os.replace(pending, self.output)
            else:
                os.link(pending, self.output)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
            self.payload_path.unlink(missing_ok=True)
        return [(view_idx, base + rel_off, sz, w, h) for view_idx, rel_off, sz, w, h in self.depths]

    def discard(self):
        try:
            if self._bg_thread.is_alive():
                while not self._bg_queue.empty():
                    try:
                        self._bg_queue.get_nowait()
                        self._bg_queue.task_done()
                    except queue.Empty:
                        break
                self._bg_queue.put(None)
                self._bg_thread.join(timeout=5.0)
        except Exception:
            pass
        try:
            self._tmp_payload.close()
        except Exception:
            pass
        self.payload_path.unlink(missing_ok=True)


_DENSE_FRAME_RE = re.compile(r"^\s*dense_frame\s+(\d+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)")
_DEPTH_BLOCK_RE = re.compile(r'^\s*depth_block\s+(\d+)\s+"((?:[^"\\]|\\.)*)"\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)')
_RAW_FRAME_RE = re.compile(r'^\s*raw_frame\s+"((?:[^"\\]|\\.)*)"\s+(\S+)\s+(\d+)')
_LEGACY_RECORD = np.dtype([("xyz", "<f4", 3), ("velocity", "<f4", 3), ("rgb", "u1", 3)], align=False)


def read_dense_header(manifest: Path):
    """Parse dense_frame / legacy raw_frame and depth_block metadata from a dense archive."""
    manifest = Path(manifest).resolve()
    raw, has_binary, payload_base = _read_header_prefix(manifest)
    stripped = raw.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith(b"{"):
        doc = json.loads(raw.decode("utf-8-sig"))
        dense_frames = [
            (int(r[0]), float(r[1]), int(r[2]), int(r[3]), int(payload_base + int(r[4])), int(r[5]))
            for r in doc.get("dense_frames", [])
        ]
        depth_blocks = {}
        for r in doc.get("depth_blocks", []):
            vi, dfile, off, sz, w, h = int(r[0]), str(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5])
            if not dfile:
                depth_blocks[vi] = (manifest, int(payload_base + off), sz, w, h)
            else:
                depth_blocks[vi] = ((manifest.parent / dfile).resolve(), off, sz, w, h)
        camera_gains = [
            f"camera_gain {int(g[0])} {float(g[1]):.9g} {float(g[2]):.9g} {float(g[3]):.9g}"
            for g in doc.get("camera_gains", [])
        ]
        if not camera_gains:
            for idx, v in enumerate(doc.get("views", [])):
                if v.get("camera_gain"):
                    g = v["camera_gain"]
                    camera_gains.append(f"camera_gain {idx} {float(g[0]):.9g} {float(g[1]):.9g} {float(g[2]):.9g}")
        return dense_frames, [], depth_blocks, camera_gains

    dense_frames = []
    legacy_frames = []
    depth_blocks = {}
    camera_gains = []
    with manifest.open("rb") as stream:
        for raw_line in stream:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "# binary_payload":
                break
            m = _DENSE_FRAME_RE.match(line)
            if m:
                dense_frames.append(
                    (
                        int(m.group(1)),
                        float(m.group(2)),
                        int(m.group(3)),
                        int(m.group(4)),
                        int(m.group(5)),
                        int(m.group(6)),
                    )
                )
                continue
            m = _DEPTH_BLOCK_RE.match(line)
            if m:
                rel = re.sub(r"\\(.)", r"\1", m.group(2))
                depth_blocks[int(m.group(1))] = (
                    (manifest.parent / rel).resolve(),
                    int(m.group(3)),
                    int(m.group(4)),
                    int(m.group(5)),
                    int(m.group(6)),
                )
                continue
            m = _RAW_FRAME_RE.match(line)
            if m:
                rel = re.sub(r"\\(.)", r"\1", m.group(1))
                legacy_frames.append((manifest.parent / rel, float(m.group(2)), int(m.group(3))))
                continue
            if line.lstrip().startswith("camera_gain "):
                camera_gains.append(line.strip())
    return dense_frames, legacy_frames, depth_blocks, camera_gains


def _decode_dense_chunk(stamp, st_c, mv_c, chunk, exposure, evidence):
    stamp_offsets = camera = known = None
    if chunk.startswith(_OWNER_COMPACT_MAGIC):
        n = st_c + mv_c
        raw, pos = decompress_planes(chunk, len(_OWNER_COMPACT_MAGIC), n, _OWNER_COMPACT_DTYPE.itemsize)
        rec = np.frombuffer(raw, dtype=_OWNER_COMPACT_DTYPE)
        xyz = rec["xyz"].astype(np.float32, copy=True)
        vel = rec["vel"].astype(np.float32, copy=True)
        rgb = rec["rgb"].astype(np.float32) * (1.0 / 255.0)
        if chunk[pos:pos+4] == b"OBS1":
            raw, pos = decompress_planes(chunk, pos+4, n, 2)
            labels = np.frombuffer(raw, dtype="<u2")
            known = (labels >> 15).astype(bool)
            camera = labels & 32767
            if np.all(camera == 32767): camera = None
        if pos < len(chunk):
            raw, pos = decompress_planes(chunk, pos, n, 8)
            stamp_offsets = np.frombuffer(raw, dtype="<f8").copy()
        if pos != len(chunk):
            raise ValueError("Unexpected data after dense owners")
    elif chunk.startswith(_OWNER_MAGIC):
        n = st_c + mv_c
        raw, pos = decompress_planes(chunk,len(_OWNER_MAGIC),n,36)
        rows = np.frombuffer(raw,dtype="<f4").reshape(n,9)
        xyz, vel, rgb = (part.copy() for part in np.hsplit(rows,3))
        if chunk[pos:pos+4] == b"VEL8":
            raw, pos = decompress_planes(chunk,pos+4,n,24)
            vel = np.frombuffer(raw, dtype="<f8").reshape(n,3).copy()
        if chunk[pos:pos+4] == b"OBS1":
            raw, pos = decompress_planes(chunk,pos+4,n,2)
            labels = np.frombuffer(raw,dtype="<u2")
            known = (labels >> 15).astype(bool)
            camera = labels & 32767
            if np.all(camera == 32767): camera = None
        if pos < len(chunk):
            raw, pos = decompress_planes(chunk,pos,n,8)
            stamp_offsets = np.frombuffer(raw,dtype="<f8").copy()
        if pos != len(chunk):
            raise ValueError("Unexpected data after dense owners")
    else:
        xyz, rgb, vel = decode_dense_frame(chunk, st_c, mv_c)
    row = stamp, xyz, rgb, vel
    if exposure: row += (stamp_offsets,)
    return (*row,known,camera) if evidence else row


def iter_dense_frames(manifest: Path, *, exposure=False, evidence=False):
    """Yield (stamp, xyz, rgb, velocity) from dense.bin (or legacy dense.blitzdata / raw-owners)."""
    manifest = Path(manifest).resolve()
    dense_frames, legacy_frames, _, _ = read_dense_header(manifest)
    if dense_frames:
        from collections import deque
        prefetch = 4
        with manifest.open("rb") as stream, ThreadPoolExecutor(max_workers=prefetch) as pool:
            inflight = deque()
            it = iter(dense_frames)
            def _enqueue():
                item = next(it, None)
                if item is None:
                    return False
                _, stamp, st_c, mv_c, offset, size = item
                stream.seek(offset)
                chunk = stream.read(size)
                inflight.append(pool.submit(_decode_dense_chunk, stamp, st_c, mv_c, chunk, exposure, evidence))
                return True
            for _ in range(prefetch):
                if not _enqueue():
                    break
            while inflight:
                fut = inflight.popleft()
                _enqueue()
                yield fut.result()
        return
    for path, stamp, count in legacy_frames:
        data = np.fromfile(path, dtype=_LEGACY_RECORD, count=count)
        row = stamp, data["xyz"].copy(), (data["rgb"].astype(np.float32) / 255.0), data["velocity"].copy()
        if exposure: row += (None,)
        yield (*row,None,None) if evidence else row


def read_dense_depth_group(depth_blocks: dict, view_indices: list[int], file_cache: dict | None = None) -> np.ndarray | None:
    """Load a stack of float16/float32 depth maps for the given view indices from packed depth_blocks."""
    raw_items = []
    opened = {} if file_cache is None else file_cache
    try:
        for vi in view_indices:
            info = depth_blocks.get(vi)
            if info is None:
                return None
            arch_path, offset, size, w, h = info
            fh = opened.get(arch_path)
            if fh is None:
                fh = arch_path.open("rb")
                opened[arch_path] = fh
            fh.seek(offset)
            raw_items.append((fh.read(size), w, h))
    finally:
        if file_cache is None:
            for fh in opened.values():
                fh.close()
    if not raw_items:
        return None
    if len(raw_items) >= 4:
        workers = min(len(raw_items), max(8, min(12, os.cpu_count() or 8)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            arrays = list(pool.map(lambda args: decode_depth_block(*args), raw_items))
    else:
        arrays = [decode_depth_block(*args) for args in raw_items]
    return np.stack(arrays)


def read_timed_header(manifest: Path) -> list[tuple[int, float, int, int, list[int], int, int, int, int]]:
    """Parse timed_frames metadata [(index, stamp, gw, gh, views, track_cnt, obs_cnt, abs_offset, size), ...]."""
    manifest = Path(manifest).resolve()
    raw, has_binary, payload_base = _read_header_prefix(manifest)
    if not has_binary:
        return []
    stripped = raw.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not stripped.startswith(b"{"):
        return []
    doc = json.loads(raw.decode("utf-8-sig"))
    return [
        (
            int(r[0]),
            float(r[1]),
            int(r[2]),
            int(r[3]),
            [int(v) for v in r[4]],
            int(r[5]),
            int(r[6]),
            int(payload_base + int(r[7])),
            int(r[8]),
        )
        for r in doc.get("timed_frames", [])
    ]


def iter_timed_frames(manifest: Path):
    """Yield (index, stamp, gw, gh, views, xyz, obs_deg, cam_slot, gx, gy, rgb_u8) from dense.bin."""
    manifest = Path(manifest).resolve()
    entries = read_timed_header(manifest)
    if not entries:
        return
    from collections import deque
    prefetch = 4
    def _decode_item(idx, stamp, gw, gh, views, tr_c, ob_c, chunk):
        xyz, deg, cam, gx, gy, rgb = decode_timed_frame(chunk, tr_c, ob_c)
        return idx, stamp, gw, gh, views, xyz, deg, cam, gx, gy, rgb
    with manifest.open("rb") as stream, ThreadPoolExecutor(max_workers=prefetch) as pool:
        inflight = deque()
        it = iter(entries)
        def _enqueue():
            item = next(it, None)
            if item is None:
                return False
            idx, stamp, gw, gh, views, tr_c, ob_c, offset, size = item
            stream.seek(offset)
            chunk = stream.read(size)
            inflight.append(pool.submit(_decode_item, idx, stamp, gw, gh, views, tr_c, ob_c, chunk))
            return True
        for _ in range(prefetch):
            if not _enqueue():
                break
        while inflight:
            fut = inflight.popleft()
            _enqueue()
            yield fut.result()

class SavedTracks:
    """Read one pre-verification solver batch at a time without loading a matcher."""

    def __init__(self, path):
        self.path = Path(path)
        doc, _, self.base = load_dataset_header(self.path)
        if not doc.get("filter_batches"):
            raise ValueError("This archive predates saved filter observations. Rebuild dense reconstruction once to enable filter editing.")
        self.settings = doc["filter_settings"]
        self.size = tuple(self.settings["grid"])
        self.batches = {tuple(views): arrays for views, arrays in doc["filter_batches"]}

    def read(self, frame, device):
        from subframe import Tracks
        import torch

        arrays = self.batches[tuple(index for index, _ in frame)]
        count = arrays[0][0][0]
        layout = [([count, 3], "<f4"), ([count, 3], "<f4"), ([count, len(frame), 2], "<f4"),
                  ([count], "<f4"), ([count], "<i2"), ([count, 3], "|u1")]
        if not isinstance(count, int) or count < 0 or len(arrays) != len(layout):
            raise ValueError("Invalid cached track count")
        tensors = []
        with self.path.open("rb") as stream:
            for (shape, dtype, offset, size), (expected, scalar) in zip(arrays, layout):
                dtype = np.dtype(dtype)
                if shape != expected or dtype != np.dtype(scalar) or offset < 0 or size < 0:
                    raise ValueError("Invalid cached track format")
                stream.seek(self.base + offset)
                stride = int(np.prod(shape[1:])) * dtype.itemsize
                raw = decompress_planes(memoryview(stream.read(size)), 0, shape[0], stride)[0] if shape[0] else b""
                array = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
                tensors.append(torch.from_numpy(array).to(device))
        return Tracks(*tensors)


KNN_CORRECTION_DTYPE = np.dtype([
    ("index", "<u4"),
    ("vx", "<f4"),
    ("vy", "<f4"),
    ("vz", "<f4"),
])


def read_init_trajectories(init_path: Path):
    """Read packed trajectory_blocks from init.bin into (xyz, rgb, velocity, time, duration, scale)."""
    init_path = Path(init_path).resolve()
    doc, has_bin, base = load_dataset_header(init_path, include_records=False)
    blocks = doc.get("trajectory_blocks") or []
    if not has_bin or not blocks:
        raise ValueError(f"No trajectory_blocks found in {init_path}")
    xyz_parts, rgb_parts, vel_parts, time_parts, dur_parts, scale_parts = [], [], [], [], [], []
    with init_path.open("rb") as f:
        for st_c, mv_c, rel_off, sz in blocks:
            total = int(st_c) + int(mv_c)
            if total == 0:
                continue
            f.seek(base + int(rel_off))
            chunk = f.read(int(sz))
            if len(chunk) >= 4 and chunk[:4] == b"BTR2":
                raw, _ = decompress_planes(memoryview(chunk)[4:], 0, total, 48)
                dt = np.dtype([
                    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                    ("t", "<f4"), ("d", "<f4"), ("s", "<f4"),
                    ("r", "<f4"), ("g", "<f4"), ("b", "<f4"),
                    ("vx", "<f4"), ("vy", "<f4"), ("vz", "<f4"),
                ])
                arr = np.frombuffer(raw, dtype=dt)
                xyz_parts.append(np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32))
                rgb_parts.append(np.column_stack((arr["r"], arr["g"], arr["b"])).astype(np.float32))
                vel_parts.append(np.column_stack((arr["vx"], arr["vy"], arr["vz"])).astype(np.float32))
                time_parts.append(arr["t"].astype(np.float32).copy())
                dur_parts.append(arr["d"].astype(np.float32).copy())
                scale_parts.append(arr["s"].astype(np.float32).copy())
            else:
                pos = 0
                mv = memoryview(chunk)
                if st_c > 0:
                    raw, pos = decompress_planes(mv, pos, int(st_c), 27)
                    dt_s = np.dtype([
                        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("t", "<f4"), ("d", "<f4"), ("s", "<f4"),
                        ("r", "u1"), ("g", "u1"), ("b", "u1"),
                    ])
                    arr = np.frombuffer(raw, dtype=dt_s)
                    xyz_parts.append(np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32))
                    rgb_parts.append(np.column_stack((arr["r"], arr["g"], arr["b"])).astype(np.float32) / 255.0)
                    vel_parts.append(np.zeros((int(st_c), 3), dtype=np.float32))
                    time_parts.append(arr["t"].astype(np.float32).copy())
                    dur_parts.append(arr["d"].astype(np.float32).copy())
                    scale_parts.append(arr["s"].astype(np.float32).copy())
                if mv_c > 0:
                    raw, pos = decompress_planes(mv, pos, int(mv_c), 33)
                    dt_m = np.dtype([
                        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("t", "<f4"), ("d", "<f4"), ("s", "<f4"),
                        ("r", "u1"), ("g", "u1"), ("b", "u1"),
                        ("vx", "<f2"), ("vy", "<f2"), ("vz", "<f2"),
                    ])
                    arr = np.frombuffer(raw, dtype=dt_m)
                    xyz_parts.append(np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32))
                    rgb_parts.append(np.column_stack((arr["r"], arr["g"], arr["b"])).astype(np.float32) / 255.0)
                    vel_parts.append(np.column_stack((arr["vx"], arr["vy"], arr["vz"])).astype(np.float32))
                    time_parts.append(arr["t"].astype(np.float32).copy())
                    dur_parts.append(arr["d"].astype(np.float32).copy())
                    scale_parts.append(arr["s"].astype(np.float32).copy())
    return (
        doc,
        np.concatenate(xyz_parts, axis=0),
        np.concatenate(rgb_parts, axis=0),
        np.concatenate(vel_parts, axis=0),
        np.concatenate(time_parts, axis=0),
        np.concatenate(dur_parts, axis=0),
        np.concatenate(scale_parts, axis=0),
    )


def write_knn_correction(path: Path, seed_count: int, indices: np.ndarray, velocities: np.ndarray) -> int:
    """Write a non-destructive KNN-after velocity correction sidecar file (init.knn.bin)."""
    path = Path(path).resolve()
    indices = np.asarray(indices, dtype=np.uint32).reshape(-1)
    velocities = np.asarray(velocities, dtype=np.float32).reshape(-1, 3)
    if len(indices) != len(velocities):
        raise ValueError("Index and velocity counts must match")
    updated = len(indices)
    payload = b""
    if updated > 0:
        arr = np.empty(updated, dtype=KNN_CORRECTION_DTYPE)
        arr["index"] = indices
        arr["vx"] = velocities[:, 0]
        arr["vy"] = velocities[:, 1]
        arr["vz"] = velocities[:, 2]
        payload = compress_planes(arr.tobytes(), updated, KNN_CORRECTION_DTYPE.itemsize)
    hdr = {
        "format": "blitz_knn_correction",
        "version": 1,
        "seed_count": int(seed_count),
        "updated_count": int(updated),
        "payload_size": len(payload),
    }
    hdr_bytes = json.dumps(hdr, indent=2).encode("utf-8") + b"\n\x00"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(hdr_bytes)
        if payload:
            f.write(payload)
    os.replace(tmp, path)
    return updated


def read_knn_correction(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Read a KNN-after velocity correction sidecar file."""
    path = Path(path).resolve()
    doc, has_bin, base = load_dataset_header(path, include_records=False)
    if doc.get("format") != "blitz_knn_correction" or doc.get("version") != 1:
        raise ValueError("Invalid KNN correction file")
    updated = int(doc.get("updated_count", 0))
    payload_size = int(doc.get("payload_size", 0))
    if updated == 0:
        return doc, np.empty((0,), dtype=np.uint32), np.empty((0, 3), dtype=np.float32)
    if not has_bin or payload_size <= 0:
        raise ValueError("Missing KNN correction binary payload")
    with path.open("rb") as f:
        f.seek(base)
        chunk = f.read(payload_size)
    raw, _ = decompress_planes(memoryview(chunk), 0, updated, KNN_CORRECTION_DTYPE.itemsize)
    arr = np.frombuffer(raw, dtype=KNN_CORRECTION_DTYPE)
    return doc, arr["index"].copy(), np.column_stack((arr["vx"], arr["vy"], arr["vz"])).astype(np.float32)
