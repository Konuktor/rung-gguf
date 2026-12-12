"""Rung: byte-exact upgrade patches between standard GGUF files of the same model."""

import argparse
import collections
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import zstandard as zstd
from gguf import GGML_QUANT_SIZES as SIZES
from gguf import GGMLQuantizationType as Q
from gguf import GGUFReader, dequantize

# V1: both SHA-256 digests, target byte count, then a sequence of independent commands.
MAGIC = b"RUNG01\r\n"
HEADER = struct.Struct("<8s32s32sQ")
# Kind, quantization codes (base and goal), base offset, result and payload lengths
REC = struct.Struct("<cBBQII")
CHUNK = 1048576
WIDTH = {
    Q.Q5_K: (256, 176, 16),
    Q.Q5_1: (32, 24, 4),
    Q.Q8_0: (32, 34, 2),
    Q.Q6_K: (256, 210, 18),
}
FROM = {Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.Q4_0, Q.Q4_1, Q.Q5_0, Q.Q5_1, Q.Q8_0}
comp = zstd.ZstdCompressor(level=5)
decomp = zstd.ZstdDecompressor()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def half(a):
    return a.view("<f2").astype(np.float32)


def split_target(blocks, kind):
    """Separate the target block metadata from integer codes in weight order."""
    n = len(blocks)
    if kind == Q.Q8_0:
        return blocks[:, :2], blocks[:, 2:]
    if kind == Q.Q6_K:
        a = blocks[:, :128].reshape(n, 2, 64)
        lower = np.stack((a & 15, a >> 4), axis=2).reshape(n, 2, 4, 32)
        high = blocks[:, 128:192].reshape(n, 2, 1, 32)
        upper = (high >> np.array([0, 2, 4, 6], np.uint8)[:, None]) & 3
        return blocks[:, 192:], (lower | (upper << 4)).reshape(n, 256)
    if kind == Q.Q5_1:
        low = blocks[:, 8:]
        high = np.unpackbits(blocks[:, 4:8], axis=1, bitorder="little")
        return blocks[:, :4], np.hstack((low & 15, low >> 4)) | (high << 4)
    if kind == Q.Q5_K:
        low = blocks[:, 48:].reshape(n, 4, 32)
        low = np.stack((low & 15, low >> 4), axis=2).reshape(n, 8, 32)
        high = (blocks[:, None, 16:48] >> np.arange(8, dtype=np.uint8)[:, None]) & 1
        return blocks[:, :16], (low | (high << 4)).reshape(n, 256)
    raise ValueError(kind)


def join_target(meta, q, kind):
    n = len(meta)
    if kind == Q.Q8_0:
        return np.hstack((meta, q))
    if kind == Q.Q6_K:
        v = q.reshape(n, 2, 2, 64)
        low = (v[:, :, 0] & 15) | ((v[:, :, 1] & 15) << 4)
        upper = q.reshape(n, 2, 4, 32) >> 4
        hi = (
            upper[:, :, 0]
            | (upper[:, :, 1] << 2)
            | (upper[:, :, 2] << 4)
            | (upper[:, :, 3] << 6)
        )
        return np.hstack((low.reshape(n, 128), hi.reshape(n, 64), meta))
    if kind == Q.Q5_1:
        return np.hstack(
            (
                meta,
                np.packbits(q >> 4, axis=1, bitorder="little"),
                (q[:, :16] & 15) | ((q[:, 16:] & 15) << 4),
            )
        )
    if kind == Q.Q5_K:
        v = q.reshape(n, 4, 2, 32)
        lo = (v[:, :, 0] & 15) | ((v[:, :, 1] & 15) << 4)
        hi = np.packbits(q.reshape(n, 8, 32) >> 4, axis=1, bitorder="little")
        return np.hstack((meta, hi[:, 0], lo.reshape(n, 128)))
    raise ValueError(kind)


def predict(base, src, meta, kind):
    """Predict target integer codes. Both parties see exact target block scales."""
    weights = dequantize(base.reshape(1, -1), src)
    n = len(meta)
    if kind == Q.Q8_0:
        step = half(meta)
        offset = 0
        low, high = -128, 127
    elif kind == Q.Q5_1:
        step = half(meta[:, :2])
        offset = -half(meta[:, 2:4])[..., None]
        low, high = 0, 31
    elif kind == Q.Q6_K:
        step = half(meta[:, 16:]) * meta[:, :16].view(np.int8)
        offset = 0
        low, high = -32, 31
    elif kind == Q.Q5_K:
        a, b, c = meta[:, 4:8], meta[:, 8:12], meta[:, 12:16]
        mult = np.hstack((a & 63, (c & 15) | ((a >> 6) << 4)))
        bias = np.hstack((b & 63, (c >> 4) | ((b >> 6) << 4)))
        step = half(meta[:, :2]) * mult
        offset = (half(meta[:, 2:4]) * bias)[..., None]
        low, high = 0, 31
    else:
        raise ValueError(kind)
    v = weights.reshape(n, step.shape[1], -1) + offset
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = np.rint(v / np.where(step != 0, step, 1)[..., None]).clip(low, high)
    require(np.isfinite(estimate).all(), "nonfinite scales")
    if kind == Q.Q6_K:
        estimate += 32
    return estimate.astype(np.int16).astype(np.uint8).reshape(n, -1)


def prepare(base, src, goal, kind):
    _, stride, _ = WIDTH[kind]
    meta, actual = split_target(goal.reshape(-1, stride), kind)
    residual = actual - predict(base, src, meta, kind)
    # Bytes are modular. Group related metadata to help the general compressor.
    raw = meta.T.tobytes() + residual.tobytes()
    return comp.compress(raw)


def inflate(raw, expected):
    require(zstd.frame_content_size(raw) == expected, "unexpected payload size")
    return decomp.decompress(raw, max_output_size=expected)


def recover(base, src, kind, payload, size):
    block, stride, k = WIDTH[kind]
    require(size % stride == 0, "bad block length")
    n = size // stride
    blob = np.frombuffer(inflate(payload, n * (k + block)), dtype=np.uint8)
    meta = np.ascontiguousarray(blob[: k * n].reshape(k, n).T)
    residual = blob[k * n :].reshape(n, block)
    codes = predict(base, src, meta, kind) + residual
    return join_target(meta, codes, kind).tobytes()


def pack(old, new, out, baseline=False):
    A = GGUFReader(str(old))
    B = GGUFReader(str(new))
    index = {t.name: t for t in A.tensors}
    stats = collections.Counter()

    def emit(op, pos, num, payload=b"", s=0, t=0):
        out.write(REC.pack(op, s, t, pos, num, len(payload)))
        out.write(payload)
        name = {b"R": "literal", b"C": "reused", b"P": "predicted", b"X": "xor"}[op]
        stats[name + "_bytes"] += num
        stats[name + "_wire"] += REC.size + len(payload)

    def literal(lo, hi):
        for i in range(lo, hi, CHUNK):
            x = B.data[i : min(i + CHUNK, hi)]
            emit(b"R", 0, len(x), comp.compress(x))

    out.write(HEADER.pack(MAGIC, digest(old), digest(new), new.stat().st_size))
    offset = 0
    for b in sorted(B.tensors, key=lambda t: t.data_offset):
        require(offset <= b.data_offset, "unexpected tensor order")
        literal(offset, b.data_offset)
        offset = b.data_offset + b.n_bytes
        a = index.get(b.name)
        if a is None or tuple(a.shape) != tuple(b.shape):
            literal(b.data_offset, offset)
            continue
        s, t = a.tensor_type, b.tensor_type
        if a.n_bytes == b.n_bytes and np.array_equal(
            A.data[a.data_offset : a.data_offset + a.n_bytes],
            B.data[b.data_offset : offset],
        ):
            for k in range(0, b.n_bytes, CHUNK):
                emit(b"C", a.data_offset + k, min(CHUNK, b.n_bytes - k))
            continue
        if not baseline and s in FROM and t in WIDTH:
            ab, asize = SIZES[s]
            bb, bsize = SIZES[t]
            if b.n_elements % math.lcm(ab, bb) == 0:
                for i in range(0, b.n_elements, CHUNK):
                    n = min(CHUNK, b.n_elements - i)
                    x = a.data_offset + i // ab * asize
                    y = b.data_offset + i // bb * bsize
                    target = B.data[y : y + n // bb * bsize]
                    base = A.data[x : x + n // ab * asize].reshape(-1, asize)
                    p = prepare(base, s, target, t)
                    if len(p) < len(target):
                        emit(b"P", x, len(target), p, s, t)
                    else:
                        literal(y, y + len(target))
                continue
        if a.n_bytes == b.n_bytes:
            for i in range(0, b.n_bytes, CHUNK):
                n = min(CHUNK, b.n_bytes - i)
                x, y = a.data_offset + i, b.data_offset + i
                diff = B.data[y : y + n] ^ A.data[x : x + n]
                delta = comp.compress(diff)
                raw = comp.compress(B.data[y : y + n])
                if len(delta) < len(raw):
                    emit(b"X", x, n, delta)
                else:
                    emit(b"R", 0, n, raw)
        else:
            literal(b.data_offset, offset)
    literal(offset, new.stat().st_size)
    return dict(target_bytes=new.stat().st_size, **stats)


def read_exact(f, n):
    blob = f.read(n)
    require(len(blob) == n, "incomplete patch")
    return blob


def apply(old, delta, out):
    with delta.open("rb") as f, old.open("rb") as base:
        magic, source, goal, total = HEADER.unpack(read_exact(f, HEADER.size))
        require(magic == MAGIC, "unknown file format")
        require(source == digest(old), "different base file")
        h = hashlib.sha256()
        written = 0
        while written < total:
            op, s, t, pos, n, m = REC.unpack(read_exact(f, REC.size))
            require(
                0 < n <= 2 * CHUNK and m <= 3 * CHUNK and written + n <= total,
                "bad command size",
            )
            payload = read_exact(f, m)
            base.seek(pos)
            if op == b"C":
                data = read_exact(base, n)
            elif op == b"R":
                data = inflate(payload, n)
            elif op == b"X":
                a = np.frombuffer(read_exact(base, n), np.uint8)
                b = np.frombuffer(inflate(payload, n), np.uint8)
                data = (a ^ b).tobytes()
            elif op == b"P":
                s, t = Q(s), Q(t)
                require(s in FROM and t in WIDTH, "unknown quantization")
                bs, sz = SIZES[s]
                bt, stride, _ = WIDTH[t]
                weights = n // stride * bt
                require(weights <= CHUNK and weights % bs == 0, "invalid count")
                mat = np.frombuffer(
                    read_exact(base, weights // bs * sz), np.uint8
                ).reshape(-1, sz)
                data = recover(mat, s, t, payload, n)
            else:
                raise ValueError("unknown command")
            require(len(data) == n, "wrong size")
            out.write(data)
            h.update(data)
            written += n
        require(not f.read(1), "trailing bytes")
        require(h.digest() == goal, "result does not match the original")
        return dict(target_bytes=total, sha256=h.hexdigest(), exact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pack", "apply", "baseline"])
    p.add_argument("base", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    require(not args.output.exists(), "output already exists")
    require(sys.byteorder == "little", "little-endian only")
    start = time.perf_counter()
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as writer:
            if args.action == "apply":
                stats = apply(args.base, args.input, writer)
            else:
                stats = pack(args.base, args.input, writer, args.action == "baseline")
        os.link(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    patch = args.input if args.action == "apply" else args.output
    stats.update(
        action=args.action,
        patch_bytes=patch.stat().st_size,
        seconds=round(time.perf_counter() - start, 3),
    )
    stats["saved_percent"] = round(
        (1 - stats["patch_bytes"] / stats["target_bytes"]) * 100, 3
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
