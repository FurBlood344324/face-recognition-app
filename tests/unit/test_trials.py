"""trials.py + pad_session/pad_eval are pure: synthetic rows, no box. `python test_trials.py`."""
import os
import sys

import _bootstrap  # noqa: F401  (puts the project root on sys.path)
import trials

sys.path.insert(0, os.path.join(_bootstrap.ROOT, "scripts"))
import pad_eval  # noqa: E402
import pad_session  # noqa: E402


def att(aid, t0, t1, kind="attack", pai="replay_photo", subject="P", end="end"):
    return [{"type": "attempt", "event": "start", "aid": aid, "kind": kind, "pai": pai,
             "subject": subject, "rx_ts": t0},
            {"type": "attempt", "event": end, "aid": aid, "rx_ts": t1}]


def dec(t, decision, reason, identity="P", identified=True, thr=0.4):
    # browser ts deliberately far from rx_ts: windows must use the box clock
    return {"type": "decision", "decision": decision, "reason": reason, "identity": identity,
            "identified": identified, "threshold": thr, "ts": t + 999999, "rx_ts": t}


def vote(t, pad, name="P", above=True):
    return {"type": "vote", "name": name, "above": above, "pad": pad, "ts": t + 999999, "rx_ts": t}


rows = []
rows += att("a1", 100, 200) + [vote(150, 0.30), dec(160, "deny", "liveness")]
rows += att("a2", 300, 400) + [vote(350, 0.70), dec(360, "allow", "majority")]      # attack got in
rows += att("a3", 500, 600) + [dec(550, "deny", "below_threshold", identity=None, identified=False)]
rows += att("a4", 700, 800)                                                           # no decision
rows += att("v1", 900, 950, end="void") + [dec(920, "allow", "majority")]            # voided: ignored
rows += att("b1", 1000, 1100, kind="bona_fide", pai="") + [vote(1050, 0.8), dec(1060, "allow", "majority")]
rows += att("b2", 1200, 1300, kind="bona_fide", pai="") + [dec(1250, "deny", "liveness")]
rows += [dict(dec(170, "allow", "majority"), src="upload")]                          # upload in a1's window: ignored
rows += [dec(1500, "allow", "majority")]                                              # outside any attempt

rep = trials.evaluate(rows)
by = {o["aid"]: o for o in rep["attempts"]}
assert set(by) == {"a1", "a2", "a3", "a4", "b1", "b2"}, sorted(by)
assert [by[k]["outcome"] for k in ("a1", "a2", "a3", "a4")] == ["deny", "allow", "deny", "none"]
assert by["a1"]["pad_med"] == 0.30 and by["a1"]["reasons"] == ["liveness"] and by["a1"]["target_seen"]
assert not by["a3"]["target_seen"]
assert not by["a2"]["allow_no_pad"] and by["b1"]["pad_med"] == 0.8
sp = {(s["kind"], s["pai"]): s for s in rep["species"]}
atk, bf = sp[("attack", "replay_photo")], sp[("bona_fide", "bona_fide")]
assert (atk["n"], atk["allow"], atk["deny"], atk["none"], atk["errors"]) == (4, 1, 2, 1, 1)
assert atk["liveness_deny"] == 1 and atk["target_seen"] == 2
assert (bf["n"], bf["errors"]) == (2, 1) and rep["apcer_max"]["pai"] == "replay_photo"
assert rep["warnings"] == [] and rep["thresholds"] == [0.4], rep["warnings"]

# allow without any pad evidence = the fail-open path, flagged
r2 = att("x", 0, 10) + [vote(5, None), dec(6, "allow", "majority")]
assert trials.evaluate(r2)["attempts"][0]["allow_no_pad"]

# no_liveness (service has PAD, no score reached the door) is a broken path: warned, not hidden
r6 = att("n", 0, 10) + [dec(5, "deny", "no_liveness")]
assert any("no_liveness" in w for w in trials.evaluate(r6)["warnings"])

# unpaired / overlapping stamps are excluded, never guessed
r3 = [att("o1", 0, 10)[0]] + att("o2", 5, 20) + [att("z", 0, 0)[1]] + [att("open", 30, 0)[0]]
a, probs = trials.pair_attempts(r3)
assert [x["aid"] for x in a] == ["o2"] and len(probs) == 3, probs

# threshold changed mid-session and missing rx_ts both warn
r4 = att("t1", 0, 10) + [dec(5, "deny", "liveness", thr=0.4)] + att("t2", 20, 30) + [dec(25, "deny", "liveness", thr=0.5)]
assert any("eşik değişti" in w for w in trials.evaluate(r4)["warnings"])
r5 = [dict(r, ts=r["rx_ts"]) for r in r4]
del r5[1]["rx_ts"]
assert any("rx_ts" in w for w in trials.evaluate(r5)["warnings"])

# Clopper-Pearson upper bound: k=0 is the exact rule of three; monotone in k
assert abs(trials.upper95(0, 30) - (1 - 0.05 ** (1 / 30.0))) < 1e-6
assert 0.09 < trials.upper95(0, 30) < 0.1 and trials.upper95(1, 30) > trials.upper95(0, 30)
assert abs(trials.upper95(5, 20) - 0.4556) < 1e-3          # reference: scipy beta.ppf(0.95, 6, 15)
assert trials.upper95(3, 3) == 1.0 and trials.upper95(0, 0) is None

# pad_session: Enter/Enter = attempt, v = void, q = stop; rows carry the block fields
sent, answers = [], iter(["", "", "", "v", "", "", "q"])
a = pad_session.parse_args(["--kind", "attack", "--pai", "print_matte", "--subject", "P", "--n", "5"])
done, voided = pad_session.run(a, send=sent.append, ask=lambda _: next(answers), out=lambda *_: None)
assert (done, voided) == (2, 1), (done, voided)
assert [r["event"] for r in sent] == ["start", "end", "start", "void", "start", "end"]
assert sent[0]["pai"] == "print_matte" and sent[0]["kind"] == "attack" and sent[0]["aid"] == sent[1]["aid"]
assert pad_session.parse_args(["--kind", "bona_fide", "--subject", "P"]).pai == "bona_fide"

# pad_eval renders without names and names the worst species
lines = []
pad_eval.render(rep, show_attempts=True, out=lines.append)
text = "\n".join(lines)
assert "APCER (en kötü saldırı türü): replay_photo = 25.0%" in text, text
assert "BPCER: 50.0%" in text and "\"P\"" not in text
print("trials ok: pairing, outcomes, bounds, session stamps, report")
