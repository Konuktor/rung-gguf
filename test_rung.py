"""Run with python -m unittest. No network or model downloads."""

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

import rung as r

D = Path(__file__).resolve().parent / "examples"
Q4 = D / "rows-q4.gguf"
Q5 = D / "rows-q5.gguf"


class Cases(unittest.TestCase):
    def test_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            for simple in (True, False):
                buf = io.BytesIO()
                r.pack(Q4, Q5, buf, baseline=simple)
                p = Path(d) / "demo.rung"
                p.write_bytes(buf.getvalue())
                out = io.BytesIO()
                r.apply(Q4, p, out)
                self.assertEqual(out.getvalue(), Q5.read_bytes())
            out = io.BytesIO()
            r.apply(Q4, D / "rows.rung", out)
            self.assertEqual(out.getvalue(), Q5.read_bytes())

    def test_different_base(self):
        with self.assertRaisesRegex(ValueError, "different base"):
            r.apply(Q5, D / "rows.rung", io.BytesIO())

    def test_short(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "part"
            p.write_bytes((D / "rows.rung").read_bytes()[:-4])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                r.apply(Q4, p, io.BytesIO())

    def test_block_layout(self):
        rng = np.random.default_rng(89)
        for kind, (_, width, _) in r.WIDTH.items():
            raw = rng.integers(0, 256, (39, width), dtype=np.uint8)
            m, c = r.split_target(raw, kind)
            self.assertTrue(np.array_equal(raw, r.join_target(m, c, kind)))

    def test_prediction_roundtrip(self):
        rng = np.random.default_rng(57)
        for src in r.FROM:
            block, n = r.SIZES[src]
            x = rng.integers(0, 256, (2048 // block, n), dtype=np.uint8)
            # Use finite half-precision scales on every path.
            x[:, 0:4] = [0, 56, 0, 51]
            if src == r.Q.Q6_K:
                x[:, -2:] = [0, 56]
            for kind, (block, n, _) in r.WIDTH.items():
                y = rng.integers(0, 256, (2048 // block, n), dtype=np.uint8)
                y[:, 0:4] = [0, 56, 0, 51]
                if kind == r.Q.Q6_K:
                    y[:, -2:] = [0, 56]
                msg = r.prepare(x, src, y, kind)
                self.assertEqual(y.tobytes(), r.recover(x, src, kind, msg, y.size))


if __name__ == "__main__":
    unittest.main()
