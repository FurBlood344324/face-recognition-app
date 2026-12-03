"""wire.py is pure: no engine, no camera, no network. `python test_wire.py`."""
import numpy as np

import _bootstrap  # noqa: F401  (puts the project root on sys.path)
import wire

rng = np.random.RandomState(7)


def face(i):
    e = rng.randn(512).astype(np.float32)
    e /= np.linalg.norm(e)
    return {"score": 0.9 - i * 0.1, "bbox": [10.5, 20.25, 110.0, 150.5], "kps": [[30.0 + j, 40.5 + j] for j in range(5)],
            "embedding": e.tolist(), "pad": [0.875, None][i]}


r = {"frame_id": 123456, "width": 640, "height": 360, "ts": 1789876543.123456, "ms": 29.5, "faces": [face(0), face(1)]}
b = wire.pack_result(r)
assert len(b) == wire.HEAD.size + 2 * (wire.FACE.size + 1024) and len(b) < 2 * 1500 + 30, len(b)
u = wire.unpack_result(b)
assert (u["frame_id"], u["width"], u["height"], u["ts"], len(u["faces"])) == (123456, 640, 360, r["ts"], 2)
assert abs(u["ms"] - 29.5) < 1e-6
for a, c in zip(r["faces"], u["faces"]):
    assert np.allclose(c["bbox"], a["bbox"]) and np.allclose(c["kps"], a["kps"]) and abs(c["score"] - a["score"]) < 1e-6
    ea = np.asarray(a["embedding"], np.float32)
    assert float(ea.dot(c["embedding"]) / np.linalg.norm(c["embedding"])) > 0.99999      # f16 drift stays tiny
    assert np.abs(c["embedding"] - ea).max() < 1e-3
assert u["faces"][0]["pad"] == 0.875 and u["faces"][1]["pad"] is None      # NaN on the wire = no score
assert wire.unpack_result(wire.pack_result(dict(r, faces=[])))["faces"] == []
try:
    wire.unpack_result(b + b"x")
    raise SystemExit("trailing bytes must be refused")
except ValueError:
    pass

fid, ts, jpg = wire.unpack_video(wire.pack_video(77, 12.5, b"\xff\xd8abc"))
assert (fid, ts, jpg) == (77, 12.5, b"\xff\xd8abc")

# messages split cleanly however the transport chops the bytes
stream = wire.message(b"one") + wire.message(b"") + wire.message(b"three!")
for cut in range(len(stream) + 1):
    got, rest = wire.split_messages(stream[:cut])
    got2, rest2 = wire.split_messages(rest + stream[cut:])
    assert got + got2 == [b"one", b"", b"three!"] and rest2 == b"", cut
print("test_wire ok")
