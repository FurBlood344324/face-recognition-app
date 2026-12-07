"""metrics_report.liveness_summary is pure: rows in, counts out. `python3 test_metrics_report.py`."""
import os
import sys

import _bootstrap  # noqa: F401  (puts the project root on sys.path)

sys.path.insert(0, os.path.join(_bootstrap.ROOT, "scripts"))
try:
    import metrics_report as mr
except ImportError as e:  # numpy missing on a bare interpreter
    print("SKIP  %s" % e)
    sys.exit(0)


def dec(i, decision, reason, pm):
    return {"type": "decision", "id": i, "decision": decision, "reason": reason, "pad_med": pm}


def fb(i, verdict):
    return {"type": "feedback", "ref": i, "verdict": verdict}


decs = [dec(1, "allow", "majority", 0.98),      # live, passed
        dec(2, "deny", "liveness", 0.01),       # attack, stopped
        dec(3, "deny", "liveness", 0.40),       # live, rejected (near the threshold)
        dec(4, "allow", "majority", 0.95),      # allow marked wrong: ambiguous, kept apart
        dec(5, "deny", "no_majority", None),    # identity deny: not a liveness decision
        dec(6, "allow", "majority", 0.90),      # unlabelled
        dec(7, "allow", "majority", None)]      # browser-local, no PAD: ignored
fbs = [fb(1, "correct"), fb(2, "correct"), fb(3, "correct"), fb(3, "wrong"),  # relabel: last wins
       fb(4, "wrong"), fb(5, "wrong")]
L = mr.liveness_summary(decs, fbs)
assert L["n"] == 5, L
assert L["live_pass"] == [0.98] and L["attack_stop"] == [0.01], L
assert L["live_reject"] == [0.40], L
assert L["allow_wrong"] == [0.95], L
assert L["unlabelled"] == 1 and L["near"] == 1, L
assert mr.liveness_summary([], []) ["n"] == 0
print("test_metrics_report ok: liveness split by label, relabel last-wins, identity denies out")
