"""Compare traffic using local files. zstd CLI needed only for the generic patch column."""

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measure(a, b):
    tool = Path(__file__).with_name("rung.py")
    res = dict(
        base=a.name,
        target=b.name,
        base_bytes=a.stat().st_size,
        base_sha256=sha(a),
        target_sha256=sha(b),
    )
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        patch = Path(tmp) / "r.rung"
        restored = Path(tmp) / "rebuilt.gguf"

        def call(command, i, o):
            return json.loads(
                subprocess.check_output(
                    [sys.executable, str(tool), command, str(a), str(i), str(o)]
                )
            )

        res["pack"] = call("pack", b, patch)
        res["patch_sha256"] = sha(patch)
        res["apply"] = call("apply", patch, restored)
        if sha(restored) != res["target_sha256"]:
            raise ValueError("different bytes")
        print(
            "Verified",
            b.name,
            res["pack"],
            res["apply"]["seconds"],
            file=sys.stderr,
            flush=True,
        )
        restored.unlink()
        patch.unlink()
        res["copy_and_zstd_bytes"] = call("baseline", b, patch)["patch_bytes"]
        patch.unlink()
        res["zstd_version"] = subprocess.check_output(
            ["zstd", "--version"], text=True
        ).strip()
        subprocess.run(
            [
                "zstd",
                "-q",
                "-5",
                "--single-thread",
                "--patch-from=" + str(a),
                str(b),
                "-o",
                str(patch),
            ],
            check=True,
        )
        res["zstd_patch_bytes"] = patch.stat().st_size
        subprocess.run(
            [
                "zstd",
                "-q",
                "-d",
                "--memory=1024MB",
                "--patch-from=" + str(a),
                str(patch),
                "-o",
                str(restored),
            ],
            check=True,
        )
        if sha(restored) != res["target_sha256"]:
            raise ValueError("zstd produced different bytes")
    print("Duration", round(time.monotonic() - start, 2), file=sys.stderr)
    return res


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
