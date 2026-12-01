#!/usr/bin/env python3
"""metrics_report.py — daily analysis over the recognition metrics JSONL (log 0345).

Reads the rows the page wrote through POST /v1/metrics (decision always, vote behind the
'metrik kaydı' switch, operator feedback) and prints, in Turkish:
  1) counts and door decisions by reason;
  2) genuine (above-threshold) vs impostor (below) score histograms of vote rows, with the
     separation the threshold policy needs to survive;
  3) score ~ quality correlations from the vote rows (face_pct, det_ms) — the evidence for
     a recognition-time quality gate (recon gap #2: measure first, then build);
  4) identity confusion: decision rows with names_seen > 1, top-3 + margin;
  5) feedback verdicts joined back to decisions — wrong-accept (verdict=wrong on allow) is
     the headline failure rate; person-wise false-reject lists the chronically rejected.

The rows carry identity names: run this ON THE BOX (the metrics dir never leaves it).

Usage:  .venv/bin/python scripts/metrics_report.py [--dir ./metrics] [--day YYYY-MM-DD]
        .venv/bin/python scripts/metrics_report.py --prune-days 90   # deletes older day files
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


def load_day(mdir, day=None):
    if day is None:
        files = sorted(mdir.glob("metrics-*.jsonl"))
        if not files:
            sys.exit("metrics dosyası yok: %s" % mdir)
        day = files[-1].name[len("metrics-"):-len(".jsonl")]
    p = mdir / ("metrics-%s.jsonl" % day)
    if not p.is_file():
        sys.exit("yok: %s" % p)
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # a torn line (a POST mid-write) is dropped, not fatal
    return day, rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def pearson(a, b):
    if len(a) < 3:
        return None
    A, B = np.asarray(a), np.asarray(b)
    if A.std() == 0 or B.std() == 0:
        return None
    return float(np.corrcoef(A, B)[0, 1])


def hist(xs, lo, hi, n=10):
    xs = [x for x in xs if x is not None]
    if not xs:
        return []
    edges = np.linspace(lo, hi, n + 1)
    H, _ = np.histogram(xs, bins=edges)
    return [("%.*f-%.*f" % (2, edges[i], 2, edges[i + 1]), int(H[i])) for i in range(n) if H[i] > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "metrics"))
    ap.add_argument("--day", default=None)
    ap.add_argument("--prune-days", type=int, default=None,
                    help="bu sayıdan eski metrics-*.jsonl dosyalarını siler (saklama süresi düğmesi)")
    args = ap.parse_args()
    mdir = Path(args.dir)

    if args.prune_days is not None:
        cutoff = time.time() - args.prune_days * 86400
        gone = 0
        for p in sorted(mdir.glob("metrics-*.jsonl")):
            if p.stat().st_mtime < cutoff:
                p.unlink()
                gone += 1
        fdir = mdir / "frames"           # debug kareleri (log 0346) aynı saklama süresine tabi
        dgone = 0
        if fdir.is_dir():
            for d in fdir.iterdir():
                if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d.name) and d.stat().st_mtime < cutoff:
                    for f in d.iterdir():
                        f.unlink()
                    d.rmdir()
                    dgone += 1
        print("prune: %d gün eşiği · %d günlük dosya · %d kare günü silindi" % (args.prune_days, gone, dgone))
        if not args.day:
            return

    day, rows = load_day(mdir, args.day)
    votes = [r for r in rows if r.get("type") == "vote"]
    decs = [r for r in rows if r.get("type") == "decision"]
    fbs = [r for r in rows if r.get("type") == "feedback"]
    # label resolution, last-wins by ref: the log is append-only, a mislabel is corrected by
    # appending another feedback row for the same ref, never by rewriting (log 0351)
    last_fb = {}
    for f in fbs:
        last_fb[f.get("ref")] = f
    fbs = list(last_fb.values())
    fdir = mdir / "frames" / day
    nfr = len(list(fdir.iterdir())) if fdir.is_dir() else 0
    print("== %s · %d satır (oy %d · karar %d · etiket %d)%s"
          % (day, len(rows), len(votes), len(decs), len(fbs),
             " · %d debug karesi" % nfr if nfr else ""))

    # 1) karar dağılımı
    reasons = {}
    for d in decs:
        reasons[d.get("reason")] = reasons.get(d.get("reason"), 0) + 1
    print("ziyaret kararları:", " · ".join("%s %d" % (k, v) for k, v in sorted(reasons.items())) or "yok")

    # 2) genuine/impostor ayrışması (oy satırlarından)
    above = [v["score"] for v in votes if v.get("above")]
    below = [v["score"] for v in votes if v.get("above") is False]
    if above or below:
        print("oy skorları: above n=%d median %.3f p10 %.3f · below n=%d median %.3f p90 %.3f"
              % (len(above), med(above) or 0, np.percentile(above, 10) if above else 0,
                 len(below), med(below) or 0, np.percentile(below, 90) if below else 0))
        h_above, h_below = hist(above, -0.2, 1.0), hist(below, -0.2, 1.0)
        print("  above:", " ".join("%s:%d" % kv for kv in h_above))
        print("  below:", " ".join("%s:%d" % kv for kv in h_below))
        if above and below:
            sep = "TEMİZ" if max(below) < min(above) else "ÇAKIŞIYOR (below max %.3f ≥ above min %.3f)" % (max(below), min(above))
            print("  ayrışma: %s" % sep)

    # 3) kalite korelasyonu — kalite kapısı kanıtı (recon açık #2)
    for qk in ("face_pct",):
        qs = [(v[qk], v["score"]) for v in votes if qk in v and v.get(qk) is not None and v.get("score") is not None]
        if qs:
            r = pearson([q for q, _ in qs], [s for _, s in qs])
            print("skor ~ %s: r=%s (n=%d) %s" % (qk, "yok" if r is None else "%.2f" % r, len(qs),
                  "→ küçük yüz skoyu düşürüyor, kapı adayı" if r is not None and r > 0.2 else ""))
    lowq = [v for v in votes if v.get("face_pct") is not None and v["face_pct"] < 8]
    if lowq:
        n_ab = sum(1 for v in lowq if v.get("above"))
        print("  küçük yüz (<8%%): n=%d · above oranı %.2f (genel: %s)"
              % (len(lowq), n_ab / len(lowq), "%.2f" % (len(above) / max(1, len(votes))) if votes else "-"))

    # 4) kimlik karışması (karar satırlarından)
    for d in decs:
        if d.get("names_seen", 0) > 1:
            top = d.get("top") or []
            print("karışan: %s (karar %s) → %s" % (d.get("identity"), d.get("decision"),
                  " · ".join("%s %.3f" % (t.get("name"), t.get("score")) for t in top[:3])))

    # 5) etiket geri bildirimi — doğru/yanlış kabul oranları
    by_id = {d["id"]: d for d in decs if d.get("id") is not None}
    verd = {}
    for f in fbs:
        verd[f.get("verdict")] = verd.get(f.get("verdict"), 0) + 1
    print("etiketler:", " · ".join("%s %d" % kv for kv in sorted(verd.items())) or "yok")
    wrong_accept = [f for f in fbs if f.get("verdict") == "wrong" and f.get("decision") == "allow"]
    if wrong_accept:
        print("  ⚠ YANLIŞ KABUL etiketli: %d" % len(wrong_accept))
    for f in fbs:
        if f.get("verdict") == "correct" and f.get("decision") == "deny":
            d = by_id.get(f.get("ref")) or f
            print("  yanlış red adayı: %s (%s)" % (f.get("identity"), d.get("reason")))
    # kişi başı ret oranı (demografik denetimin bizim ölçeğe uyan karşılığı)
    per = {}
    for d in decs:
        if d.get("identity"):
            per.setdefault(d["identity"], []).append(d.get("decision"))
    for name, ds in sorted(per.items()):
        nr = sum(1 for x in ds if x == "deny")
        if ds.count("deny") and len(ds) >= 2:
            print("kişi: %-12s %d/%d red" % (name, nr, len(ds)))


if __name__ == "__main__":
    main()
