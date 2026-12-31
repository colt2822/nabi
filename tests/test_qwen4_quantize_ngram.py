"""Streaming Qwen4 n-gram conversion. No checkpoint, PyTorch or CUDA required."""
import contextlib
import io
import pathlib
import struct
import sys
import tempfile
import unittest
import zlib

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("needs numpy")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import qwen4_quantize_ngram as q


def bf16(x):
    return (np.asarray(x, dtype="<f4").view("<u4") >> 16).astype("<u2")


def sidecar(x):
    """Encode the same header as qwen4_export.py, independently of the converter."""
    parts, height, dim = x.shape
    header = struct.pack("<8s4I3Q", b"NABINGR1", 1, parts, dim, 4, parts * height, height, 4096)
    header += struct.pack("<128I", *(zlib.crc32(part) for part in x))
    return (header + struct.pack("<I", zlib.crc32(header))).ljust(4096, b"\0") + x.tobytes()


def decode(p):
    scales = p[:, :2].copy().view("<f2").astype(np.float32)
    codes = np.empty((len(p), 128), dtype=np.int16)
    codes[:, ::2] = p[:, 2:] % 16
    codes[:, 1::2] = p[:, 2:] // 16
    codes[codes >= 8] -= 16
    return scales, codes


class QuantizeTest(unittest.TestCase):
    def test_signed_levels_zero_and_tiny(self):
        x = np.resize(np.arange(-7, 8, dtype=np.float32), (5, 128))
        x[0] = 0
        x[1] *= 2. ** -24
        x[2] *= .125
        x[3] *= 64.
        p, error, _ = q.quantize_rows(bf16(x))
        scale, codes = decode(p)
        self.assertEqual(error, 0.)
        self.assertEqual(scale[0, 0], 0.)
        self.assertTrue((codes[0] == 0).all())
        self.assertEqual((codes.min(), codes.max()), (-7, 7))
        np.testing.assert_array_equal(scale * codes, x)

    def test_quality(self):
        x = bf16(np.random.default_rng(33).normal(0, .25, (512, 128)))
        p, error, energy = q.quantize_rows(x)
        x = (x.astype(np.uint32) << 16).view(np.float32)
        scales, codes = decode(p)
        self.assertTrue((np.abs(codes) <= 7).all())
        self.assertAlmostEqual(float(np.square(scales * codes - x).sum(dtype=np.float64) / energy), error / energy, places=8)
        # The scale search must not make any row worse than plain absmax/7.
        s = (np.abs(x).max(axis=1, keepdims=True) / 7).astype("<f2").astype(np.float32)
        base = np.rint(x / s).clip(-7, 7) * s
        self.assertTrue((np.square(scales * codes - x).sum(1) <= np.square(base - x).sum(1) + 1e-6).all())

    def test_invalid_values(self):
        for value in (np.nan, np.inf, -np.inf, 1e10):
            with self.subTest(value=value), self.assertRaises(ValueError):
                q.quantize_rows(bf16(np.full((1, 128), value)))

    def test_stream_and_verify(self):
        x = bf16(np.random.default_rng(876).normal(size=(128, 5, 128)))
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            src, out, other = (pathlib.Path(d, name) for name in ("in", "out", "other"))
            src.write_bytes(sidecar(x))
            result = q.quantize(src, out, chunk_rows=2, workers=3)
            self.assertEqual(result["bytes"], 4096 + 640 * 66)
            self.assertEqual(q.verify(out)["rows"], 640)
            data = out.read_bytes()
            self.assertEqual(struct.unpack_from("<8s4I3Q", data), (b"NABINGQ4", 1, 128, 128, 12, 640, 5, 4096))
            self.assertEqual(struct.unpack_from("<I", data, 560)[0], zlib.crc32(data[:560]))
            rows = np.frombuffer(data, dtype=np.uint8, offset=4096).reshape(128, 5, 66)
            self.assertEqual(struct.unpack_from("<128I", data, 48), tuple(zlib.crc32(part) for part in rows))
            np.testing.assert_array_equal(rows.reshape(-1, 66), q.quantize_rows(x)[0])
            q.quantize(src, other, chunk_rows=16, workers=1)
            self.assertEqual(other.read_bytes(), data)
            with self.assertRaises(FileExistsError):
                q.quantize(src, out)
            self.assertEqual(out.read_bytes(), data)
            out.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "part 127"):
                q.verify(out)
            with self.assertRaises(ValueError):
                q.verify(src)

    def test_bad_input_never_published(self):
        good = sidecar(bf16(np.ones((128, 2, 128))))
        wrong = bytearray(good)
        struct.pack_into("<I", wrong, 16, 64)
        struct.pack_into("<I", wrong, 560, zlib.crc32(wrong[:560]))
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            src, out = pathlib.Path(d, "in"), pathlib.Path(d, "out")
            for bad in (good[:80], good[:-1], b"x" + good[1:], good[:-1] + bytes([good[-1] ^ 1]), wrong):
                src.write_bytes(bad)
                with self.assertRaises(ValueError):
                    q.quantize(src, out, chunk_rows=1, workers=2)
                self.assertEqual(list(pathlib.Path(d).iterdir()), [src])


if __name__ == "__main__":
    unittest.main()
