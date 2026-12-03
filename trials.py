"""PAD trial bookkeeping: attempt rows -> per-attempt outcome -> APCER/BPCER (ISO/IEC 30107-3 style).

Pure: no engine, no camera, no network. The rows are the metrics day file (metrics-DAY.jsonl):
the page writes `decision` (one per visit) and `vote` (one per analysed frame) rows, and
scripts/pad_session.py writes `attempt` rows around each physical presentation:

  {"type": "attempt", "event": "start", "aid": "s1-003", "kind": "attack" | "bona_fide",
   "pai": "replay_photo", "subject": "<gallery name>", "device": "...", "light": "...", "note": ""}
  {"type": "attempt", "event": "end" | "void", "aid": "s1-003"}

Why attempt rows instead of time windows from the journal (log 0353's pad_probe): with ~100
attempts a hand-written window is a guess about which visit belonged to which presentation;
a start/end stamp written while it happens is not.

Counting is per ATTEMPT (transaction level), because the door decides per visit, not per frame:
  attack     -> "accepted" when ANY decision inside the attempt is allow (the door opened once)
  bona fide  -> "rejected" when NO decision inside the attempt is allow
An attempt with no decision at all ("none") is reported separately: for an attack it means the
PAD was never asked (no face / no recognition), for a bona fide it is a failure to acquire.

Time base: the server stamps `rx_ts` (ms, box clock) on every row it receives. The page's own
`ts` is the BROWSER clock, which need not agree with the box; attempt rows are stamped by the
box. So windows use rx_ts whenever both sides carry it and fall back to ts with a warning.
"""
from __future__ import annotations

import math

BONA_FIDE = "bona_fide"
ATTACK = "attack"


def row_time(row, use_rx=True):
    if use_rx and row.get("rx_ts") is not None:
        return int(row["rx_ts"])
    return int(row["ts"]) if row.get("ts") is not None else None


def pair_attempts(rows, use_rx=None):
    """-> (attempts, problems). An attempt = its start row's fields + start/end times.

    Voided attempts are dropped (the operator said the presentation went wrong). A start
    without an end, an end without a start, or a start while another attempt is open are
    problems: those attempts are excluded rather than guessed."""
    open_ = None
    attempts, problems = [], []
    if use_rx is None:
        use_rx = all(r.get("rx_ts") is not None for r in rows if r.get("type") == "attempt")
    for r in rows:
        if r.get("type") != "attempt":
            continue
        ev, aid, t = r.get("event"), r.get("aid"), row_time(r, use_rx)
        if ev == "start":
            if open_ is not None:
                problems.append("%s: bitmeden %s başladı, dışarıda" % (open_["aid"], aid))
            if r.get("kind") not in (ATTACK, BONA_FIDE):
                problems.append("%s: kind geçersiz (%r), dışarıda" % (aid, r.get("kind")))
                open_ = None
                continue
            open_ = dict(r, start=t)
        elif ev in ("end", "void"):
            if open_ is None or open_["aid"] != aid:
                problems.append("%s: başlangıcı olmayan %s" % (aid, ev))
                continue
            if ev == "end":
                if open_["start"] is None or t is None:
                    problems.append("%s: zaman damgası yok, dışarıda" % aid)
                else:
                    attempts.append(dict(open_, end=t))
            open_ = None
    if open_ is not None:
        problems.append("%s: bitişi yok, dışarıda" % open_["aid"])
    return attempts, problems


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2.0


def attempt_outcome(att, rows, use_rx=True):
    """One attempt -> what the door did inside [start, end]."""
    lo, hi = att["start"], att["end"]
    # an uploaded file's decision (src 'upload') is not a presentation to the camera
    inside = [r for r in rows if r.get("type") in ("decision", "vote") and r.get("src") != "upload"
              and row_time(r, use_rx) is not None and lo <= row_time(r, use_rx) <= hi]
    dec = [r for r in inside if r["type"] == "decision"]
    votes = [r for r in inside if r["type"] == "vote"]
    allows = [d for d in dec if d.get("decision") == "allow"]
    if not dec:
        outcome = "none"
    else:
        outcome = "allow" if allows else "deny"
    subject = att.get("subject")
    target_seen = bool(subject) and any(d.get("identity") == subject and d.get("identified") for d in dec)
    pads = [v.get("pad") for v in votes if v.get("above") and (not subject or v.get("name") == subject)]
    return {
        "aid": att["aid"], "kind": att["kind"], "pai": att.get("pai") or att["kind"],
        "outcome": outcome, "decisions": len(dec),
        "reasons": sorted(set(d.get("reason") for d in dec if d.get("reason"))),
        "target_seen": target_seen,
        "pad_med": median(pads),
        # an allow with no pad evidence at all: the gate is fail-open on missing evidence
        "allow_no_pad": bool(allows) and not any(p is not None for p in pads),
        "thresholds": sorted(set(d.get("threshold") for d in dec if d.get("threshold") is not None)),
    }


def _binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def upper95(k, n):
    """One-sided 95% Clopper-Pearson upper bound on an error rate seen k times in n.
    k=0 gives 1-0.05**(1/n), the exact form of the 'rule of three' (~3/n)."""
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def evaluate(rows):
    """rows of one or more day files -> report dict (no identity names in it)."""
    use_rx = all(r.get("rx_ts") is not None for r in rows
                 if r.get("type") in ("attempt", "decision", "vote"))
    attempts, problems = pair_attempts(rows, use_rx)
    outs = [attempt_outcome(a, rows, use_rx) for a in attempts]
    warnings = list(problems)
    if not use_rx:
        warnings.append("rx_ts eksik satır var: pencereler ts ile (tarayıcı saati ≠ kutu saati olabilir)")
    thr = sorted(set(t for o in outs for t in o["thresholds"]))
    if len(thr) > 1:
        warnings.append("oturumda eşik değişti %s: eşik dondurulmamış, sonuç tek eşiğe ait değil" % thr)

    nolive = sum(1 for o in outs if "no_liveness" in o["reasons"])
    if nolive:
        warnings.append("%d denemede 'no_liveness': servis PAD açık dedi ama skor gelmedi (kırık yol, log 0378)" % nolive)

    species = {}
    for o in outs:
        s = species.setdefault((o["kind"], o["pai"]), {
            "kind": o["kind"], "pai": o["pai"], "n": 0, "allow": 0, "deny": 0, "none": 0,
            "target_seen": 0, "allow_no_pad": 0, "liveness_deny": 0})
        s["n"] += 1
        s[o["outcome"]] += 1
        s["target_seen"] += o["target_seen"]
        s["allow_no_pad"] += o["allow_no_pad"]
        s["liveness_deny"] += (o["outcome"] == "deny" and "liveness" in o["reasons"])
    for s in species.values():
        err = s["allow"] if s["kind"] == ATTACK else s["deny"] + s["none"]
        s["errors"] = err
        s["rate"] = err / s["n"] if s["n"] else None
        s["upper95"] = upper95(err, s["n"])
    attacks = [s for s in species.values() if s["kind"] == ATTACK]
    worst = max(attacks, key=lambda s: s["rate"]) if attacks else None
    return {"attempts": outs, "species": sorted(species.values(), key=lambda s: (s["kind"], s["pai"])),
            "apcer_max": worst, "thresholds": thr, "warnings": warnings}
