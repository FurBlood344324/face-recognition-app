#!/usr/bin/env python
"""APCER / BPCER per attempt from the metrics day file(s) (trials.py does the counting).

Prints, in Turkish, one row per PAI species: attempts, door opened / denied / no decision,
how often the attack target was actually recognised, liveness denies, the error rate and its
one-sided 95% upper bound; then the worst attack species (the APCER that counts) and every
warning (unpaired stamps, threshold changed mid-session, clock fallback, fail-open allows).
No identity names are printed. Run ON THE BOX: the day files carry names.

Usage:  .venv/bin/python scripts/pad_eval.py [--dir ./metrics] --day 2026-12-04 [--day ...] [--attempts]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trials  # noqa: E402


def load(mdir, days):
    rows = []
    for d in days:
        p = mdir / ("metrics-%s.jsonl" % d)
        if not p.is_file():
            sys.exit("yok: %s" % p)
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def pct(x):
    return "-" if x is None else "%.1f%%" % (100 * x)


def render(rep, show_attempts=False, out=print):
    if show_attempts:
        for o in rep["attempts"]:
            out("%-12s %-13s %-5s karar=%d hedef=%s pad=%s %s" % (
                o["aid"], o["pai"], o["outcome"], o["decisions"], "evet" if o["target_seen"] else "hayır",
                "-" if o["pad_med"] is None else "%.3f" % o["pad_med"], ",".join(o["reasons"])))
        out("")
    out("%-10s %-14s %4s %6s %5s %6s %6s %6s %8s %9s" % (
        "tür", "pai", "n", "allow", "deny", "kararyok", "hedef", "canlılık", "hata", "üst%95"))
    for s in rep["species"]:
        out("%-10s %-14s %4d %6d %5d %6d %6d %6d %8s %9s" % (
            s["kind"], s["pai"], s["n"], s["allow"], s["deny"], s["none"], s["target_seen"],
            s["liveness_deny"], pct(s["rate"]), pct(s["upper95"])))
    out("")
    w = rep["apcer_max"]
    if w:
        out("APCER (en kötü saldırı türü): %s = %s, %%95 üst sınır %s" % (w["pai"], pct(w["rate"]), pct(w["upper95"])))
        weak = [s["pai"] for s in rep["species"] if s["kind"] == "attack" and s["target_seen"] < s["n"] / 2]
        if weak:
            out("UYARI: hedefin yarıdan azında tanındığı türler %s: kapıyı tanıma durdurdu, canlılık değil" % weak)
    bf = [s for s in rep["species"] if s["kind"] == "bona_fide"]
    for s in bf:
        out("BPCER: %s, %%95 üst sınır %s (karar yok %d dahil)" % (pct(s["rate"]), pct(s["upper95"]), s["none"]))
    nopad = sum(s["allow_no_pad"] for s in rep["species"])
    if nopad:
        out("UYARI: %d deneme pad kanıtı olmadan allow aldı (kapı kanıt yoksa açık kalır)" % nopad)
    if rep["thresholds"]:
        out("tanıma eşiği: %s · canlılık eşiği istemcide 0.50 (karar satırında yok)" % rep["thresholds"])
    for m in rep["warnings"]:
        out("UYARI: " + m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "metrics"))
    ap.add_argument("--day", action="append", required=True)
    ap.add_argument("--attempts", action="store_true", help="deneme deneme listele")
    a = ap.parse_args()
    rep = trials.evaluate(load(Path(a.dir), a.day))
    if not rep["attempts"]:
        sys.exit("damgalı deneme yok (pad_session.py ile kaydedildi mi?)")
    render(rep, a.attempts)


if __name__ == "__main__":
    main()
