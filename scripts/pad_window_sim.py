#!/usr/bin/env python3
"""PAD kapı kuralı benzetimi: zaman pencereli kurallar, gerçek/saldırı CSV'lerinden.

Girdi: label,pad,ts sütunlu CSV (depth_capture.py çıktısı ya da yalnız p_live kaydı).
label 'real' gerçek kişi, diğer her etiket saldırı sayılır. Her başlangıç karesinden
bir "ziyaret" başlatılır; kural verilen süre içinde karar verir.

Analitik satırlar: kareler bağımsız varsayılarak saldırı kare oranı p_atk için
binom geçiş olasılığı (kümeli kareler gerçekte varyansı büyütür; kaba).
"""
import argparse
import csv
import collections
import statistics
from math import comb


def load(paths):
    seqs = collections.defaultdict(list)
    for p in paths:
        for row in csv.DictReader(open(p)):
            seqs[row["label"]].append((float(row["ts"]), float(row["pad"])))
    for k in seqs:
        seqs[k].sort()
    return seqs


def window(seq, i, t):
    t0 = seq[i][0]
    out = [p for ts, p in seq[i:] if ts - t0 <= t]
    return out if seq[-1][0] - t0 >= t else None  # tam pencere yoksa ziyaret sayılmaz


def frac_ok(ps, thr, f):
    return sum(p >= thr for p in ps) / len(ps) >= f


RULES = {
    "median>=0.5": lambda ps: statistics.median(ps) >= 0.5,
    "frac>=0.2": lambda ps: frac_ok(ps, 0.5, 0.2),
    "frac>=0.3": lambda ps: frac_ok(ps, 0.5, 0.3),
    "frac>=0.4": lambda ps: frac_ok(ps, 0.5, 0.4),
    "max>=0.5": lambda ps: max(ps) >= 0.5,
    "max>=0.9": lambda ps: max(ps) >= 0.9,
}


def fixed(seqs, t, rule):
    res = {}
    for lab, seq in seqs.items():
        dec = [w for i in range(len(seq)) if (w := window(seq, i, t))]
        res[lab] = (sum(rule(w) for w in dec), len(dec))
    return res


def adaptive(seqs, t_min, t_max, f, step=0.5):
    """t_min'de kanıt yeterliyse kabul; değilse t_max'a kadar uzat, sonunda red."""
    res = {}
    for lab, seq in seqs.items():
        acc = n = 0
        waits = []
        for i in range(len(seq)):
            if window(seq, i, t_max) is None:
                continue
            n += 1
            t = t_min
            while t <= t_max + 1e-9:
                if frac_ok(window(seq, i, t), 0.5, f):
                    acc += 1
                    waits.append(t)
                    break
                t += step
        res[lab] = (acc, n, statistics.median(waits) if waits else None)
    return res


def binom_tail(n, k, p):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--fps", type=float, default=3.3, help="analitik satırlar için kare hızı")
    ap.add_argument("--p-atk", type=float, default=0.17, help="kötü gün saldırı kare oranı (0398)")
    a = ap.parse_args()
    seqs = load(a.csv)
    for lab, seq in seqs.items():
        r = sum(p >= 0.5 for _, p in seq) / len(seq)
        print(f"# {lab}: n={len(seq)} kare, p>=0.5 oranı {r:.2f}")

    print("\nkural | süre | gerçek ret | saldırı geçer (veri) | saldırı geçer (p_atk binom)")
    for name, rule in RULES.items():
        for t in (1, 2, 3, 5):
            res = fixed(seqs, t, rule)
            ok, n = res.get("real", (0, 0))
            atk = [(k, v) for k, v in res.items() if k != "real"]
            atk_s = " ".join(f"{k} {v[0]}/{v[1]}" for k, v in atk)
            nf = max(1, round(t * a.fps))
            if name.startswith("frac"):
                f = float(name.split(">=")[1])
                k = max(1, -(-int(round(f * nf * 1000)) // 1000))
                b = binom_tail(nf, k, a.p_atk)
            elif name == "max>=0.5":
                b = 1 - (1 - a.p_atk) ** nf
            elif name == "median>=0.5":
                b = binom_tail(nf, nf // 2 + 1 if nf % 2 else nf // 2, a.p_atk)
            else:
                b = float("nan")
            print(f"{name} | {t}s | {1 - ok / n:.0%} ({n - ok}/{n}) | {atk_s} | {b:.0%}")

    print("\nuyarlamalı: frac>=f, t_min'de karar yoksa t_max'a kadar uzat")
    print("kural | gerçek ret | gerçek medyan bekleme | saldırı geçer (veri) | p_atk binom (t_max)")
    for f in (0.2, 0.3, 0.4):
        for t_min, t_max in ((2, 4), (2, 5), (3, 5)):
            res = adaptive(seqs, t_min, t_max, f)
            acc, n, w = res["real"]
            atk_s = " ".join(f"{k} {v[0]}/{v[1]}" for k, v in res.items() if k != "real")
            # kontroller bağımsız varsayılır: gevşek üst sınır (gerçekte kontroller çok ilişkili)
            checks = [t_min + 0.5 * j for j in range(int((t_max - t_min) / 0.5) + 1)]
            surv = 1.0
            for t in checks:
                nf = max(1, round(t * a.fps))
                k = max(1, -(-int(round(f * nf * 1000)) // 1000))
                surv *= 1 - binom_tail(nf, k, a.p_atk)
            b = 1 - surv  # bağımsız kontroller varsayımı: üst sınır
            print(f"frac>={f} {t_min}-{t_max}s | {1 - acc / n:.0%} ({n - acc}/{n}) | {w}s | {atk_s} | ≤{b:.0%}")


if __name__ == "__main__":
    main()
