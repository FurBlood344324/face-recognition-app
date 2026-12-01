#!/usr/bin/env python3
"""golden_run.py — golden-set regression for the face door (log 0345).

Answers ONE question on demand: "after this engine/model/threshold change, is the door
better or worse than before?" — offline, on a fixed, versioned frame set, in the NIST
spirit (FNIR@rank-1, genuine/impostor separation) at OUR scale (10-30 identities, one
door, 3-5 frames per visit). The golden set is COMPANY DATA: it lives in GOLDEN_DIR on
the box (default ./golden next to the service, never in the repo, never deployed);
run results land next to it in runs/. The script itself is code and lives in the repo.

Threshold and vote policies are REPLICATED from the page (client/index.html):
  thresholdStats: raw = maxImpostorPair + 0.02, clamp [0.28, 0.62], fallback 0.36 when
  no impostor pair exists (single identity).
  decideVisit: votes = frames with score >= threshold; winner = first max (insertion
  order); no winner -> below_threshold; count*2 <= n -> no_majority; then the liveness
  gate (median pad of the winner's frames < 0.50 -> deny liveness); else allow.

Set layout (GOLDEN_DIR):
  refs/<identity>/*.{jpg,png}     reference/enrollment frames, a few per person
  probes/<visit>/*.{jpg,png}      3-5 frames of one golden visit
  truth.json                      {"<visit>": "<identity>" | "unknown"}

Run:  .venv/bin/python scripts/golden_run.py            # box, service up
      .venv/bin/python scripts/golden_run.py --diff-only
Exit code: 0 always (a regression is a finding, not a crash); 2 on setup errors.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np

TH_MARGIN = 0.02          # client policy, replicated exactly
TH_MIN, TH_MAX = 0.28, 0.62
TH_FALLBACK = 0.36
IMG_EXT = (".jpg", ".jpeg", ".png")


def fail(msg):
    print("HATA: " + msg)
    sys.exit(2)


def http_json(url, payload=None, timeout=30):
    if payload is None:
        r = urllib.request.urlopen(url, timeout=timeout)
        return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    r = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(r.read().decode("utf-8"))


def http_post_image(url, path, timeout=60):
    data = Path(path).read_bytes()
    head = ("--b\r\nContent-Disposition: form-data; name=\"image\"; filename=\"%s\"\r\n"
            "Content-Type: image/jpeg\r\n\r\n" % os.path.basename(path)).encode("utf-8")
    body = head + data + b"\r\n--b--\r\n"
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=b"}, method="POST")
    r = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(r.read().decode("utf-8"))


def analyze_file(base, path):
    """one image -> (face dict of the largest face or None, ms, http_ms)"""
    t0 = time.time()
    r = http_post_image(base + "/v1/analyze", path)
    http_ms = (time.time() - t0) * 1000.0
    faces = r.get("faces") or []
    if not faces:
        return None, r.get("ms"), http_ms
    best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
    return best, r.get("ms"), http_ms


def threshold_from(templates):
    """replicates thresholdStats: (threshold, stats) over cross-person template pairs"""
    ids, vecs = [], []
    for name, tl in templates.items():
        for v in tl:
            vecs.append(v)
            ids.append(name)
    if len(vecs) < 2:
        return TH_FALLBACK, {"fallback": True, "pairs": 0, "maxImp": None}
    M = np.stack(vecs)
    S = M @ M.T
    max_imp, pairs = -1.0, 0
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            if ids[i] == ids[j]:
                continue
            pairs += 1
            if S[i, j] > max_imp:
                max_imp = float(S[i, j])
    if pairs == 0:
        return TH_FALLBACK, {"fallback": True, "pairs": 0, "maxImp": None}
    raw = max_imp + TH_MARGIN
    return min(TH_MAX, max(TH_MIN, raw)), {"fallback": False, "pairs": pairs, "maxImp": round(max_imp, 4)}


def best_match(emb, templates):
    """(name, score) over ALL templates (max cosine), the page's vectorstore search"""
    name, score = None, -2.0
    for n, tl in templates.items():
        for v in tl:
            s = float(np.dot(v, emb))
            if s > score:
                name, score = n, s
    return name, score


def decide_visit(frames, threshold):
    """replicates decideVote/decideVisit: returns (decision, reason, identity, votes, n)"""
    votes = OrderedDict()
    for f in frames:
        if f["above"]:
            votes[f["name"]] = votes.get(f["name"], 0) + 1
    winner, count = None, 0
    for k, c in votes.items():
        if c > count:
            winner, count = k, c
    if winner is None:
        return ("deny", "below_threshold", None, 0, len(frames))
    if count * 2 <= len(frames):
        return ("deny", "no_majority", winner, count, len(frames))
    # liveness gate (log 0353): the client's gate, replicated - median pad of the winner's
    # above-threshold frames; no pad evidence (model off) leaves the gate silent.
    pads = sorted(f["pad"] for f in frames
                  if f["name"] == winner and f["above"] and f.get("pad") is not None)
    if pads and pads[len(pads) // 2] < 0.5:
        return ("deny", "liveness", winner, count, len(frames))
    return ("allow", "majority", winner, count, len(frames))


def imgs(folder):
    return sorted(str(p) for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "golden"),
                    help="golden set dir (refs/, probes/, truth.json)")
    ap.add_argument("--url", default=os.environ.get("YUZ_URL", "http://127.0.0.1:8765"))
    ap.add_argument("--diff-only", action="store_true", help="only diff the last two runs")
    args = ap.parse_args()
    G = Path(args.dir)
    runs = G / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    if args.diff_only:
        sys.exit(diff_latest(runs))

    base = args.url.rstrip("/")
    refs, probes = G / "refs", G / "probes"
    if not refs.is_dir() or not probes.is_dir():
        fail("golden set yok: %s (refs/ ve probes/ gerekli; şirket verisi kutuda kalır)" % G)
    truth_path = G / "truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.is_file() else fail("truth.json yok")

    health = http_json(base + "/v1/health", timeout=10)
    engine = {"engine_id": health.get("engine_id"), "runner": health.get("runner"), "api": health.get("api")}

    # 1) reference templates
    templates, skipped = OrderedDict(), []
    for person in sorted(p.name for p in refs.iterdir() if p.is_dir()):
        templates[person] = []
        for f in imgs(refs / person):
            face, _, _ = analyze_file(base, f)
            if face is None:
                skipped.append(f)
                continue
            templates[person].append(np.asarray(face["embedding"], dtype=np.float32))
    if any(len(t) == 0 for t in templates.values()):
        dead = [n for n, t in templates.items() if not t]
        fail("şu kimliklerin hiç şablonu çıkmadı: %s (kareler bozuk mu?)" % ", ".join(dead))
    threshold, th_stats = threshold_from(templates)

    # 2) golden visits
    visits = []
    g_scores, i_scores = [], []
    frames_all = []
    for visit in sorted(p.name for p in probes.iterdir() if p.is_dir()):
        if visit not in truth:
            fail("truth.json eksik: '%s' ziyareti tanımsız" % visit)
        want = truth[visit]
        frames = []
        for f in imgs(probes / visit):
            face, ms, http_ms = analyze_file(base, f)
            if face is None:
                skipped.append(f)
                continue
            emb = np.asarray(face["embedding"], dtype=np.float32)
            name, score = best_match(emb, templates)
            frames.append({"name": name, "score": round(score, 4), "above": score >= threshold,
                           "pad": face.get("pad"), "ms": ms, "http_ms": round(http_ms, 1)})
            frames_all.append(frames[-1])
            if want != "unknown" and want in templates:
                own = max(float(np.dot(v, emb)) for v in templates[want])
                g_scores.append(round(own, 4))
                if name != want and name in templates:
                    i_scores.append(round(score, 4))
        decision, reason, identity, votes, n = decide_visit(frames, threshold)
        top = []
        per = {}
        for fr in frames:
            if fr["name"] and (fr["name"] not in per or fr["score"] > per[fr["name"]]):
                per[fr["name"]] = fr["score"]
        for nme, sc in sorted(per.items(), key=lambda kv: -kv[1])[:3]:
            top.append({"name": nme, "score": sc})
        if not frames:
            verdict = "no-frames"          # a visit whose every frame lost its face is a set problem, not a door verdict
        elif want == "unknown":
            verdict = "correct-reject" if decision == "deny" else "FALSE-ACCEPT"
        else:
            if decision == "allow" and identity == want:
                verdict = "correct"
            elif decision == "allow":
                verdict = "WRONG-ACCEPT(%s)" % identity
            else:
                verdict = "false-reject"
        rank1 = [fr["name"] == want for fr in frames if want != "unknown"]
        visits.append({"visit": visit, "truth": want, "decision": decision, "reason": reason,
                       "identity": identity, "verdict": verdict, "votes": votes, "n": len(frames),
                       "rank1_frames": sum(rank1), "top": top,
                       "margin": round(top[0]["score"] - top[1]["score"], 4) if len(top) > 1 else None,
                       "frames": frames})

    # 3) summary + save + diff
    known = [v for v in visits if v["truth"] != "unknown" and v["verdict"] != "no-frames"]
    res = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "engine": engine,
        "n_identities": len(templates), "n_templates": sum(len(t) for t in templates.values()),
        "threshold": round(threshold, 4), "threshold_stats": th_stats,
        "per_frame": {
            "n": len(frames_all),
            "rank1": sum(v["rank1_frames"] for v in known),
            "fnir_rank1": (round(1 - sum(v["rank1_frames"] for v in known) / sum(v["n"] for v in known), 4)
                           if sum(v["n"] for v in known) else None),
            "median_ms": _med([f["ms"] for f in frames_all if f["ms"] is not None]),
            "median_http_ms": _med([f["http_ms"] for f in frames_all]),
        },
        "per_visit": {
            "correct": sum(v["verdict"] == "correct" for v in visits),
            "false_reject": sum(v["verdict"] == "false-reject" for v in visits),
            "wrong_accept": sum(str(v["verdict"]).startswith("WRONG-ACCEPT") for v in visits),
            "unknown_correct_reject": sum(v["verdict"] == "correct-reject" for v in visits),
            "unknown_false_accept": sum(v["verdict"] == "FALSE-ACCEPT" for v in visits),
            "n": len(visits),
        },
        "genuine": {"n": len(g_scores), "p10": _p(g_scores, 10), "median": _med(g_scores), "min": _min(g_scores)},
        "impostor": {"n": len(i_scores), "p90": _p(i_scores, 90), "median": _med(i_scores), "max": _max(i_scores)},
        "skipped": len(skipped), "visits": visits,
    }
    res["confused"] = [{"visit": v["visit"], "truth": v["truth"], "top": v["top"], "margin": v["margin"],
                        "verdict": v["verdict"]}
                       for v in visits
                       if v["truth"] != "unknown" and (v["rank1_frames"] < v["n"] or str(v["verdict"]).startswith("WRONG-ACCEPT"))]

    out = runs / ("results-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print("== golden run · %s · %s (%s)" % (res["ts"], engine["engine_id"], engine["runner"]))
    print("eşik %.4f (%s) · %d kimlik / %d şablon · atlanan kare: %d"
          % (threshold, "taban" if th_stats.get("fallback") else "veriden", len(templates),
             res["n_templates"], len(skipped)))
    pf, pv = res["per_frame"], res["per_visit"]
    fn = pf["fnir_rank1"]
    print("kare başı: rank-1 %d/%d · FNIR@rank-1 %s · median %.0f ms (srv)"
          % (pf["rank1"], pf["n"], "%.3f" % fn if fn is not None else "ölçülemedi (yüz çıkan kare yok)",
             pf["median_ms"] or 0))
    print("ziyaret başı: doğru %d · yanlış red %d · YANLIŞ KABUL %d · unknown: doğru red %d / yanlış kabul %d"
          % (pv["correct"], pv["false_reject"], pv["wrong_accept"],
             pv["unknown_correct_reject"], pv["unknown_false_accept"]))
    print("genuine p10 %.4f / median %.4f · impostor p90 %.4f / max %.4f · ayrışma: %s"
          % (res["genuine"]["p10"] or 0, res["genuine"]["median"] or 0,
             res["impostor"]["p90"] or 0, res["impostor"]["max"] or 0,
             _sep(res)))
    nf = [v["visit"] for v in visits if v["verdict"] == "no-frames"]
    for v in nf:
        print("  YÜZSÜZ ziyaret: %s (karelerde yüz çıkmadı — set hatası, kapı ölçümü değil)" % v)
    for c in res["confused"]:
        print("  karışan: %s (gerçek %s) → %s · marj %s" % (c["visit"], c["truth"], c["verdict"], c["margin"]))
    print("yazıldı: %s" % out)
    print(diff_latest(runs))


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 1) if xs else None


def _p(xs, q):
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, q)), 4) if xs else None


def _min(xs):
    return round(min(xs), 4) if xs else None


def _max(xs):
    return round(max(xs), 4) if xs else None


def _sep(res):
    g, i = res["genuine"], res["impostor"]
    if not g["n"] or not i["n"]:
        return "ölçülemedi (tek taraflı veri)"
    return "impostor max %.4f < genuine min %.4f → TEMİZ" % (i["max"], g["min"]) \
        if i["max"] < g["min"] else "impostor max %.4f ≥ genuine min %.4f → ÇAKIŞMA" % (i["max"], g["min"])


def diff_latest(runs):
    files = sorted(p for p in runs.glob("results-*.json"))
    if len(files) < 1:
        return "diff: önceki koşum yok (ilk koşum)"
    if len(files) < 2:
        return "diff: önceki koşum yok (tek koşum)"
    a = json.loads(files[-2].read_text(encoding="utf-8"))
    b = json.loads(files[-1].read_text(encoding="utf-8"))
    lines = ["diff: %s → %s" % (a["ts"], b["ts"])]
    if a["engine"]["engine_id"] != b["engine"]["engine_id"]:
        lines.append("  motor DEĞİŞTİ: %s → %s" % (a["engine"]["engine_id"], b["engine"]["engine_id"]))
    if a["threshold"] != b["threshold"]:
        lines.append("  eşik: %.4f → %.4f" % (a["threshold"], b["threshold"]))
    for k in ("fnir_rank1", "median_ms"):
        va, vb = a["per_frame"][k], b["per_frame"][k]
        if va != vb:
            lines.append("  kare-başı %s: %s → %s" % (k, va if va is not None else "-",
                                                     vb if vb is not None else "-"))
    for k in ("correct", "false_reject", "wrong_accept", "unknown_false_accept"):
        va, vb = a["per_visit"][k], b["per_visit"][k]
        if va != vb:
            lines.append("  ziyaret-başı %s: %s → %s" % (k, va, vb))
    changed = [v["visit"] for v in b["visits"] for w in a["visits"]
               if v["visit"] == w["visit"] and v["verdict"] != w["verdict"]]
    for c in sorted(set(changed)):
        w = [x["verdict"] for x in a["visits"] if x["visit"] == c][0]
        v = [x["verdict"] for x in b["visits"] if x["visit"] == c][0]
        lines.append("  ziyaret '%s': %s → %s" % (c, w, v))
    return "\n".join(lines) if len(lines) > 1 else "diff: önceki koşumla değişiklik yok ✅"


if __name__ == "__main__":
    main()
