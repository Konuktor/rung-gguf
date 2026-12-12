"""Read metadata and three *complete* attention query matrices. No full-file estimate."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from rung import CHUNK, REC, SIZES, GGUFReader, Q, prepare, recover

ROOT = "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031/"
FILES = [ROOT + f"Qwen2.5-7B-Instruct-Q{i}_K_M.gguf" for i in (4, 5)]
TENSORS = [f"blk.{i}.attn_q.weight" for i in (0, 14, 27)]


class Header(GGUFReader):
    def _build_tensors(self, start_offs, fields):
        self.lookup = {}
        for field in fields:
            _, name, _, dims, q, offset = field.parts
            quant = Q(int(q[0]))
            bs, stride = SIZES[quant]
            n = int(np.prod(dims))
            self.lookup[name.tobytes().decode()] = (
                int(start_offs) + int(offset[0]),
                n * stride // bs,
                quant,
                n,
            )


def part(url, lo, n):
    x = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "120",
            "--max-filesize",
            str(n),
            "-r",
            f"{lo}-{lo + n - 1}",
            url,
        ]
    )
    if len(x) != n:
        raise ValueError("wrong range length")
    return x


def index(url):
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "prefix"
        file.write_bytes(part(url, 0, 8 * 1024**2))
        return Header(file).lookup


def measure():
    a, b = map(index, FILES)
    import sys

    rows = []
    for name in TENSORS:
        x, size, s, n = a[name]
        y, total, t, nt = b[name]
        print(name, a[name], b[name], file=sys.stderr, flush=True)
        assert n == nt and s == Q.Q4_K and t == Q.Q5_K
        src = part(FILES[0], x, size)
        tgt = part(FILES[1], y, total)
        got = hashlib.sha256()
        ab, az = SIZES[s]
        bb, bz = SIZES[t]
        length = 0
        for i in range(0, n, CHUNK):
            num = min(CHUNK, n - i)
            mat = np.frombuffer(src, np.uint8, num // ab * az, i // ab * az).reshape(
                -1, az
            )
            wanted = np.frombuffer(tgt, np.uint8, num // bb * bz, i // bb * bz)
            payload = prepare(mat, s, wanted, t)
            length += len(payload) + REC.size
            recovered = recover(mat, s, t, payload, len(wanted))
            if recovered != wanted.tobytes():
                raise ValueError("different tensor data")
            got.update(recovered)
        rows.append(
            dict(
                name=name,
                source_offset=x,
                source_bytes=size,
                target_offset=y,
                target_bytes=total,
                patch_record_bytes=length,
                exact=True,
                source_sha256=hashlib.sha256(src).hexdigest(),
                target_sha256=got.hexdigest(),
            )
        )
    print(
        json.dumps(
            dict(
                urls=FILES,
                note="Three matrices only. Excludes shared patch header and GGUF metadata.",
                matrices=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    measure()
