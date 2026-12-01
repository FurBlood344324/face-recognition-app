#!/usr/bin/env python
"""PAD separation pre-test on the recorded debug frames (log 0352).

Scores every metrics/frames/DAY/f<ref>.jpg with MiniFASNet through the PRODUCTION
detector (POST /v1/analyze on the running service), groups the frames by the
genuine/attack windows given on the command line, and prints the separation plus a
threshold proposal. No identity names are printed; frames stay where they are.

Usage (on the box):
  .venv/bin/python scripts/pad_probe.py --day 2026-11-30 \
      --genuine 12:54-12:55 --attacks 13:03-13:04,13:44-13:48

The windows come from the day's journal/experiment notes - the probe never guesses
which visit was an attack. A day with no separation says "kapı bağlanmaz", not a
threshold.
"""
import argparse
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402
from pad import PadRunner  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8765"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=time.strftime("%Y-%m-%d"))
    ap.add_argument("--genuine", required=True, help="12:54-12:55[,13:00-13:05]")
    ap.add_argument("--attacks", required=True)
    import os
    _eng = HERE / "pad" / "antispoof_mn3.fp16.engine"   # MN3, log 0353 (MiniFASNet weights are dead)
    ap.add_argument("--model", default=str(_eng))
    return ap.parse_args()


def windows(spec):
    out = []
    for w in spec.split(","):
        a, b = w.strip().split("-")
        sh, sm = [int(v) for v in a.split(":")]
        eh, em = [int(v) for v in b.split(":")]
        out.append((sh * 60 + sm, eh * 60 + em))
    return out


def classify(ts, win):
    m = time.localtime(ts / 1000)
    t = m.tm_hour * 60 + m.tm_min
    for kind, ws in win.items():
        for a, b in ws:
            if a <= t <= b:
                return kind
    return None


def analyze(img_bytes):
    b = uuid.uuid4().hex
    body = (("--%s\r\nContent-Disposition: form-data; name=\"image\"; filename=\"f.jpg\"\r\n"
             "Content-Type: image/jpeg\r\n\r\n" % b).encode() + img_bytes +
            ("\r\n--%s--\r\n" % b).encode())
    req = urllib.request.Request(BASE + "/v1/analyze", data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def main():
    args = parse_args()
    win = {"genuine": windows(args.genuine), "attack": windows(args.attacks)}
    fdir = HERE / "metrics" / "frames" / args.day
    if not fdir.is_dir():
        sys.exit("kare dizini yok: %s" % fdir)
    runner = PadRunner(args.model)
    rows = []
    for f in sorted(fdir.glob("f*.jpg")):
        ts = int(f.stem[1:])
        kind = classify(ts, win)
        if kind is None:
            continue
        img = cv2.imread(str(f))
        res = analyze(f.read_bytes())
        faces = res.get("faces") or []
        if not faces:
            rows.append({"ts": ts, "kind": kind, "face": False, "pad": None})
            continue
        big = max(faces, key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]))
        rows.append({"ts": ts, "kind": kind, "face": True,
                     "pad": runner.score(img, big["bbox"])})
    for r in rows:
        t = time.strftime("%H:%M:%S", time.localtime(r["ts"] / 1000))
        print("%s %-7s %s" % (t, r["kind"],
                              "yüz yok" if not r["face"] else
                              ("pad=%.3f" % r["pad"] if r["pad"] is not None else "kırpma yok")))
    groups = {}
    for r in rows:
        if r["pad"] is not None:
            groups.setdefault(r["kind"], []).append(r["pad"])
    print()
    for kind in ("genuine", "attack"):
        xs = groups.get(kind) or []
        if xs:
            print("%s: n=%d min=%.3f med=%.3f max=%.3f" % (kind, len(xs), min(xs), med(xs), max(xs)))
    g, a = groups.get("genuine") or [], groups.get("attack") or []
    if g and a:
        if max(a) < min(g):
            thr = (max(a) + min(g)) / 2.0
            print("AYRIŞIYOR: önerilen eşik pad >= %.3f (attack max %.3f < genuine min %.3f)"
                  % (thr, max(a), min(g)))
        else:
            print("ÇAKIŞIYOR: attack max %.3f >= genuine min %.3f -> kapı bağlanmaz, model/sahne uyuşmaz"
                  % (max(a), min(g)))
    else:
        print("iki sınıfta da pad yok -> ölçüm geçersiz")


if __name__ == "__main__":
    main()
