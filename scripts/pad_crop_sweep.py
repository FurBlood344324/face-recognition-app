#!/usr/bin/env python3
"""Kayıpsız PAD kırpmaları üzerinde sıkıştırma + loş ışık taraması (log 0410).

Girdi: padcap biçimi (GÜN/index.jsonl + PNG). Yerel kayıt (scripts/pad_local_capture.py) ya da
kutudaki metrics/pad/GÜN. Etiket cam alanından gelir: local-real -> real, local-phone -> phone;
diğerleri --label CAM=ETİKET ile verilir.

Her kırpma her dönüşümden geçirilip PAD (MN3) kaydın kutusunda yeniden puanlanır:
  ham             : dönüşüm yok (canlı puanla aynı olmalı: sağlama)
  jpeg qN         : bir kez JPEG (akış/önizleme sıkıştırması vekili; H.264 değil)
  jpeg2           : q80 + q90 (debug karesinin geçtiği yol, log 0409)
  yarı çözünürlük : 0.5x küçült + büyüt
  dark/agc kN     : doğrusal ışık k ile çarpılır + foton/okuma gürültüsü; agc kazançla geri getirir
  gece            : agc + JPEG q70 (gece kipinde gürültü + sıkıştırma birlikte)
Çıktı: dönüşüm x etiket için PAD medyanı, p>=0.5 oranı, 5 s pencere medyan kuralının geçtiği
pencere sayısı. Kimlik adı yoktur; görüntü yazılmaz.

  python3 scripts/pad_crop_sweep.py ~/.local/share/yuz-padcap-local/2026-12-08
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pad import PadRunner  # noqa: E402

THR = 0.5
WIN_MS = 5000


class FacenoxRunner:
    """İkinci PAD (facenox MiniFASNetV2-SE, 128x128, Apache-2.0); yalnızca çevrimdışı karşılaştırma.
    Sözleşme upstream src/inference/preprocess.py: kutudan 1.5x kare kırpma (reflect-101),
    letterbox 128, /255 (ortalama/std yok), BGR olduğu gibi; çıktı [gerçek, sahte] logit."""

    def __init__(self, path, expand=1.5):
        if str(path).endswith(".engine"):  # Jetson'da ORT CPU oturumu açılışta çöküyor (log 0352): TRT kullan
            from facecore.trt import TrtRunner
            r = TrtRunner(str(path))
            self.run = lambda x: r(x)[0]
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            self.run = lambda x: sess.run([], {sess.get_inputs()[0].name: x})[0]
        self.expand = expand

    def score(self, img, box):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            return None
        m = max(w, h)
        cx, cy = x1 + w / 2, y1 + h / 2
        size = int(m * self.expand)
        x, y = int(cx - m * self.expand / 2), int(cy - m * self.expand / 2)
        H, W = img.shape[:2]
        c = img[max(0, y):min(H, y + size), max(0, x):min(W, x + size)]
        c = cv2.copyMakeBorder(c, max(0, -y), max(0, y + size - H), max(0, -x), max(0, x + size - W),
                               cv2.BORDER_REFLECT_101)
        r = 128.0 / max(c.shape[:2])
        sh = (int(c.shape[1] * r), int(c.shape[0] * r))
        c = cv2.resize(c, sh, interpolation=cv2.INTER_LANCZOS4 if r > 1 else cv2.INTER_AREA)
        dw, dh = 128 - c.shape[1], 128 - c.shape[0]
        c = cv2.copyMakeBorder(c, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_REFLECT_101)
        x_in = (c.transpose(2, 0, 1).astype(np.float32) / 255.0)[None]
        lg = self.run(x_in)[0]
        return float(1.0 / (1.0 + np.exp(-(lg[0] - lg[1]))))


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def darken(img, k, agc, rng):
    lin = (img.astype(np.float32) / 255.0) ** 2.2 * k
    e = lin * 2000.0  # tam ölçek ~2000 e- varsayımı
    e = e + rng.normal(0, 1, e.shape) * np.sqrt(np.maximum(e, 0)) + rng.normal(0, 4.0, e.shape)
    lin = np.clip(e / 2000.0, 0, 1)
    if agc:
        lin = np.clip(lin / k, 0, 1)
    return np.clip(lin ** (1 / 2.2) * 255.0, 0, 255).astype(np.uint8)


def half(img):
    h, w = img.shape[:2]
    return cv2.resize(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h),
                      interpolation=cv2.INTER_LINEAR)


def transforms(rng):
    t = [("ham", lambda im: im)]
    t += [("jpeg q%d" % q, (lambda q: lambda im: jpeg(im, q))(q)) for q in (95, 90, 80, 70, 50, 30)]
    t += [("jpeg2 q80+q90", lambda im: jpeg(jpeg(im, 80), 90)),
          ("yarı çözünürlük", half)]
    for k in (0.5, 0.25, 0.12, 0.06):
        t.append(("dark k%.2f" % k, (lambda k: lambda im: darken(im, k, False, rng))(k)))
        t.append(("agc k%.2f" % k, (lambda k: lambda im: darken(im, k, True, rng))(k)))
    for k in (0.25, 0.12):
        t.append(("gece agc k%.2f+q70" % k, (lambda k: lambda im: jpeg(darken(im, k, True, rng), 70))(k)))
    return t


def windows(rows, pads):
    """aynı etiketteki kayıtları zamana göre ardışık 5 s pencerelere böl; medyan kuralı."""
    by = collections.defaultdict(list)
    for r, p in zip(rows, pads):
        if p is not None:
            by[r["cam"]].append((r["ts"] * 1000.0 if r["ts"] < 1e11 else r["ts"], p))
    ok = n = 0
    for seq in by.values():
        seq.sort()
        i = 0
        while i < len(seq):
            j = i
            while j < len(seq) and seq[j][0] - seq[i][0] < WIN_MS:
                j += 1
            if seq[j - 1][0] - seq[i][0] >= WIN_MS * 0.8:  # yarım pencere sayılmaz
                n += 1
                ok += statistics.median(p for _, p in seq[i:j]) >= THR
            i = j
    return ok, n


def windows_min(rows, p1, p2):
    """window-level fusion: a window passes only when the median of EACH model passes (not the median of the
    per-frame min). Same 5 s windows as windows(); frames where either model gave None are dropped."""
    by = collections.defaultdict(list)
    for r, a_, b_ in zip(rows, p1, p2):
        if a_ is not None and b_ is not None:
            by[r["cam"]].append((r["ts"] * 1000.0 if r["ts"] < 1e11 else r["ts"], a_, b_))
    ok = n = 0
    for seq in by.values():
        seq.sort()
        i = 0
        while i < len(seq):
            j = i
            while j < len(seq) and seq[j][0] - seq[i][0] < WIN_MS:
                j += 1
            if seq[j - 1][0] - seq[i][0] >= WIN_MS * 0.8:
                n += 1
                ok += (statistics.median(x[1] for x in seq[i:j]) >= THR
                       and statistics.median(x[2] for x in seq[i:j]) >= THR)
            i = j
    return ok, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day_dir", nargs="+")
    ap.add_argument("--model", default=str(HERE / "pad/upstream/anti-spoof-mn3.onnx"), help=".onnx ya da kutudaki .engine")
    ap.add_argument("--label", action="append", default=[], help="CAM=ETİKET")
    ap.add_argument("--labels", help="JSON {etiket: [png adları]} (elle onaylı aralıklar); cam etiketinin yerine geçer")
    ap.add_argument("--second", help="ikinci PAD .onnx (facenox); verilirse tek başına ve min() birleşimi de raporlanır")
    ap.add_argument("--since", type=float, default=0.0, help="bu ts (saniye) öncesi satırları atla: servis yeniden başlayınca dosya adları (cam_fid_i) çakışabilir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-chroma", action="store_true", help="switch the colourless-crop gate off (pad.MIN_CHROMA=0): shows what the models alone do in the dark rows")
    a = ap.parse_args()
    if a.no_chroma:
        import pad as _pad
        _pad.MIN_CHROMA = 0.0
    extra = dict(x.split("=", 1) for x in a.label)
    pad = PadRunner(a.model)
    fx = FacenoxRunner(a.second) if a.second else None
    data = collections.defaultdict(list)  # etiket -> [(row, img)]
    chosen = {}
    if a.labels:
        for lab, fs in json.load(open(a.labels)).items():
            for f in fs:
                chosen[f] = lab
    for d in map(Path, a.day_dir):
        for line in open(d / "index.jsonl"):
            r = json.loads(line)
            if r["ts"] < a.since:
                continue
            if a.labels:
                lab = chosen.get(r["file"])
            else:
                lab = extra.get(r["cam"]) or (r["cam"][6:] if r["cam"].startswith("local-") else None)
            if lab is None:
                continue
            img = cv2.imread(str(d / r["file"]))
            if img is not None:
                data[lab].append((r, img))
    if not data:
        sys.exit("etiketli kırpma yok")
    for lab, xs in data.items():
        print("# %s: %d kırpma, kayıtlı canlı pad medyanı %.3f" % (
            lab, len(xs), statistics.median(r["pad"] for r, _ in xs)))
    labs = sorted(data, key=lambda s: (s != "real", s))
    print("\ndönüşüm | " + " | ".join("%s medyan · p>=0.5 · 5 s geçer" % l for l in labs))
    rng = np.random.default_rng(a.seed)
    def cell(rows, pads):
        v = [p for p in pads if p is not None]
        ok, n = windows(rows, pads)
        return ("%.3f · %3.0f%% · %d/%d" % (statistics.median(v), 100 * sum(p >= THR for p in v) / len(v), ok, n)
                if v else "-")

    for name, fn in transforms(rng):
        cells, cells_fx, cells_min, cells_wmin = [], [], [], []
        for lab in labs:
            rows = [r for r, _ in data[lab]]
            ims = [fn(img) for _, img in data[lab]]
            pads = [pad.score(im, r["box"]) for r, im in zip(rows, ims)]
            cells.append(cell(rows, pads))
            if fx:
                p2 = [fx.score(im, r["box"]) for r, im in zip(rows, ims)]
                cells_fx.append(cell(rows, p2))
                cells_min.append(cell(rows, [None if (a_ is None or b_ is None) else min(a_, b_)
                                             for a_, b_ in zip(pads, p2)]))
                v = [min(a_, b_) for a_, b_ in zip(pads, p2) if a_ is not None and b_ is not None]
                ok, n = windows_min(rows, pads, p2)
                cells_wmin.append("%.3f · %3.0f%% · %d/%d" % (statistics.median(v), 100 * sum(x >= THR for x in v) / len(v), ok, n)
                                  if v else "-")
        print("%s | %s" % (name, " | ".join(cells)))
        if fx:
            print("  facenox | %s" % " | ".join(cells_fx))
            print("  min(MN3,fx) | %s" % " | ".join(cells_min))
            print("  min(medyanlar) | %s" % " | ".join(cells_wmin))

if __name__ == "__main__":
    main()
