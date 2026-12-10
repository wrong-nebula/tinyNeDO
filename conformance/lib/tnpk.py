"""TNPK reader/writer for Python runners; the format is described in tnpk.mjs."""
import struct
from pathlib import Path

import numpy as np

F32, U32, U8 = 0, 1, 2
_DTYPES = {F32: np.float32, U32: np.uint32, U8: np.uint8}


def _pad4(n):
    return (n + 3) & ~3


def decode(data: bytes) -> dict:
    if len(data) < 12 or data[:4] != b"TNPK":
        raise ValueError("TNPK: bad magic")
    version, count = struct.unpack_from("<II", data, 4)
    if version != 1:
        raise ValueError("TNPK: unsupported version")
    out, off = {}, 12
    for _ in range(count):
        (name_len,) = struct.unpack_from("<I", data, off); off += 4
        name = data[off:off + name_len].decode("utf-8"); off += _pad4(name_len)
        dtype, n = struct.unpack_from("<II", data, off); off += 8
        if dtype not in _DTYPES:
            raise ValueError(f"TNPK: unknown dtype {dtype} for record {name}")
        nbytes = n * (1 if dtype == U8 else 4)
        if off + nbytes > len(data):
            raise ValueError("TNPK: truncated file")
        out[name] = np.frombuffer(data, dtype=_DTYPES[dtype], count=n, offset=off).copy()
        off += _pad4(nbytes)
    return out


def read(path) -> dict:
    return decode(Path(path).read_bytes())


def encode(records: dict) -> bytes:
    parts = [b"TNPK", struct.pack("<II", 1, len(records))]
    for name, arr in records.items():
        if isinstance(arr, str):
            arr = np.frombuffer(arr.encode("utf-8"), dtype=np.uint8)
        arr = np.ascontiguousarray(arr)
        dtype = {np.dtype(np.float32): F32, np.dtype(np.uint32): U32, np.dtype(np.uint8): U8}[arr.dtype]
        nb, db = name.encode("utf-8"), arr.tobytes()
        parts += [struct.pack("<I", len(nb)), nb, b"\0" * (_pad4(len(nb)) - len(nb)),
                  struct.pack("<II", dtype, arr.size), db, b"\0" * (_pad4(len(db)) - len(db))]
    return b"".join(parts)


def write(path, records: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(records))


def fnv1a64_words(data: bytes) -> np.ndarray:
    """64-bit FNV-1a as [low, high] u32 words; ties a result file to its scene pack."""
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return np.array([h & 0xFFFFFFFF, h >> 32], dtype=np.uint32)


def text(arr) -> str:
    return bytes(arr).decode("utf-8")
