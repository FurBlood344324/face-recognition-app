#!/usr/bin/env python
"""Stamp physical PAD trial attempts into the metrics day file (trials.py has the row format).

One run = one block of attempts of ONE kind: one presentation-attack instrument (PAI) species,
one subject, one device, one light condition. The operator presses Enter when the presentation
starts and again when the door has decided (or the attempt is over), so every decision row the
page writes falls inside a stamped window - no guessing afterwards which visit was which.

Usage (on the box, the page running on the door camera, the threshold frozen):
  .venv/bin/python scripts/pad_session.py --kind attack --pai replay_photo \
      --subject <gallery name> --device phoneA --light day --n 30
  .venv/bin/python scripts/pad_session.py --kind bona_fide --subject <gallery name> --light day --n 20

Keys while an attempt is open:  Enter = end   ·  v + Enter = void (presentation went wrong;
it is not counted)   ·  q + Enter (between attempts) = stop the block.

Rows go through POST /v1/metrics, so they land in the same file, with the same server-side
rx_ts clock, as the page's decision rows. Afterwards: scripts/pad_eval.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

PAI_HINT = "print_glossy, print_matte, replay_photo, replay_video, mask_paper"


def post(base, row):
    req = urllib.request.Request(base.rstrip("/") + "/v1/metrics", data=json.dumps(row).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        if r.status != 200:
            raise RuntimeError("HTTP %d" % r.status)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="PAD deneme damgası")
    ap.add_argument("--kind", required=True, choices=["attack", "bona_fide"])
    ap.add_argument("--pai", default="", help="saldırı türü (attack için zorunlu): " + PAI_HINT)
    ap.add_argument("--subject", required=True, help="galerideki isim (saldırının hedefi / gerçek kişi)")
    ap.add_argument("--device", default="", help="saldırı aracı: phoneA, tabletB, a4_glossy ...")
    ap.add_argument("--light", default="", help="ortam ışığı: day, evening, lamp ...")
    ap.add_argument("--n", type=int, default=30, help="bu bloktaki deneme sayısı")
    ap.add_argument("--note", default="")
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    a = ap.parse_args(argv)
    if a.kind == "attack" and not a.pai:
        ap.error("--kind attack için --pai gerekli (%s)" % PAI_HINT)
    if a.kind == "bona_fide":
        a.pai = "bona_fide"
    return a


def run(a, send=None, ask=input, out=print):
    # ts = the box clock too (fallback when a day file predates the server's rx_ts)
    send = send or (lambda row: post(a.base, dict(row, ts=int(time.time() * 1000))))
    block = time.strftime("%H%M%S")
    done = voided = 0
    i = 0
    while done < a.n:
        i += 1
        if ask("[%d/%d] %s · Enter = başlat, q = bitir: " % (done + 1, a.n, a.pai)).strip().lower() == "q":
            break
        aid = "%s-%03d" % (block, i)
        send({"type": "attempt", "event": "start", "aid": aid, "kind": a.kind, "pai": a.pai,
              "subject": a.subject, "device": a.device, "light": a.light, "note": a.note})
        ans = ask("    sunum sürüyor · Enter = bitti, v = geçersiz: ").strip().lower()
        if ans == "v":
            send({"type": "attempt", "event": "void", "aid": aid})
            voided += 1
            out("    geçersiz sayıldı")
        else:
            send({"type": "attempt", "event": "end", "aid": aid})
            done += 1
    out("blok %s: %d deneme kaydedildi, %d geçersiz" % (block, done, voided))
    return done, voided


def main():
    a = parse_args()
    try:
        run(a)
    except (OSError, RuntimeError) as e:
        sys.exit("kayıt gönderilemedi (%s): servis çalışıyor mu? %s" % (a.base, e))
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nkesildi: açık kalan deneme pad_eval'de 'bitişi yok' olarak dışarıda kalır")


if __name__ == "__main__":
    main()
