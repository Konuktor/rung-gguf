"""Regenerate two tiny, valid GGUF containers with one real matrix slice. Requires curl."""

import hashlib
import json
from pathlib import Path

import gguf
import numpy as np

from sample7b import part


def run():
    root = Path(__file__).resolve().parent
    study = json.loads((root / "results/sample7b.json").read_text())
    row = study["matrices"][1]
    assert row["name"] == "blk.14.attn_q.weight"
    for kind, toff in enumerate(["source", "target"]):
        q = [gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q5_K][kind]
        width = gguf.GGML_QUANT_SIZES[q][1]
        data = part(study["urls"][kind], row[toff + "_offset"], row[toff + "_bytes"])
        if hashlib.sha256(data).hexdigest() != row[toff + "_sha256"]:
            raise ValueError("range mismatch")
        matrix = np.frombuffer(data, np.uint8).reshape(3584, 14 * width)[:32]
        path = root / "examples" / ("rows-q" + str(kind + 4) + ".gguf")
        w = gguf.GGUFWriter(path, "qwen2")
        w.add_name("Demo fixture only, 32 rows of an attention tensor")
        w.add_tensor(row["name"], matrix, raw_dtype=q)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        print(
            path.name,
            path.stat().st_size,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    run()
