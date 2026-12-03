"""Compact wire format for the opt-in routes (`?fmt=bin`, `/stream`, `/video`). The JSON routes do not use it.

A result is ~1.1 KB per face instead of ~11 KB of JSON: the 512-d embedding goes as float16
(cosine drift against the float32 vector is ~1e-4, far below any threshold), box/landmarks/score stay float32.

    result  = <u32 frame_id> <u16 width> <u16 height> <f64 ts> <f32 ms> <u8 n>
              n * ( <f32 score> <4 x f32 bbox> <10 x f32 kps> <f32 pad> <512 x f16 embedding> )
    video   = <u32 frame_id> <f64 ts> <jpeg bytes>
    message = <u32 length> <payload>          (a stream is a sequence of messages; little endian)

`pad` = p_live of the face (log 0353), NaN when the service has no PAD engine or the crop was unusable.
It was missing until log 0378, so the live door's liveness gate never had evidence.
`ts` is the capture time of the frame (server epoch seconds), so a client on the same clock can read the result latency.
"""
import struct

import numpy as np

HEAD = struct.Struct("<IHHdfB")
FACE = struct.Struct("<16f")
VHEAD = struct.Struct("<Id")
LEN = struct.Struct("<I")
EMB = 512


def pack_result(r):
    """dict {frame_id, width, height, ts, ms, faces:[{score,bbox,kps,embedding,pad?}]} -> bytes."""
    faces = r["faces"][:255]
    out = [HEAD.pack(r["frame_id"], r["width"], r["height"], r["ts"], r["ms"], len(faces))]
    for f in faces:
        pad = f.get("pad")
        out.append(FACE.pack(f["score"], *f["bbox"], *[v for p in f["kps"] for v in p],
                             float("nan") if pad is None else pad))
        out.append(np.asarray(f["embedding"], dtype=np.float32).astype("<f2").tobytes())
    return b"".join(out)


def unpack_result(b):
    fid, w, h, ts, ms, n = HEAD.unpack_from(b, 0)
    off, faces = HEAD.size, []
    for _ in range(n):
        v = FACE.unpack_from(b, off)
        off += FACE.size
        emb = np.frombuffer(b, dtype="<f2", count=EMB, offset=off).astype(np.float32)
        off += EMB * 2
        faces.append({"score": v[0], "bbox": list(v[1:5]), "kps": [list(v[5 + 2 * i:7 + 2 * i]) for i in range(5)],
                      "pad": None if v[15] != v[15] else v[15], "embedding": emb})
    if off != len(b):
        raise ValueError("result has %d trailing bytes" % (len(b) - off))
    return {"frame_id": fid, "width": w, "height": h, "ts": ts, "ms": ms, "faces": faces}


def pack_video(fid, ts, jpeg):
    return VHEAD.pack(fid, ts) + jpeg


def unpack_video(b):
    fid, ts = VHEAD.unpack_from(b, 0)
    return fid, ts, b[VHEAD.size:]


def message(payload):
    return LEN.pack(len(payload)) + payload


def split_messages(buf):
    """bytes -> ([payload, ...], rest): every complete message in `buf`, and the unfinished tail."""
    out, off = [], 0
    while len(buf) - off >= LEN.size:
        n = LEN.unpack_from(buf, off)[0]
        if len(buf) - off - LEN.size < n:
            break
        out.append(bytes(buf[off + LEN.size:off + LEN.size + n]))
        off += LEN.size + n
    return out, bytes(buf[off:])
