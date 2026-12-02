"""Put the project root on sys.path before any test imports the code under test.

Every test used to insert its own directory into sys.path, which worked only while the test
files sat next to app.py/wire.py/source.py. They live in tests/ now, so the parent goes on the
path instead -- from one place, instead of five copies of the same two lines.

Import this first in a test that imports project modules:

    from _bootstrap import ROOT, FIXTURES, fixtures_available

Run a test directly (`python3 tests/test_wire.py`) or the whole suite (`python3 -m unittest
discover -s tests`); both see this file because the test's own directory is sys.path[0].

`python3 -I` deliberately disables all of that (isolated mode ignores sys.path[0] too), so the
tests that need these imports are not written for -I.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))   # tests/<layer>
ROOT = os.path.dirname(os.path.dirname(HERE))       # the project root, two levels up
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Face images are personal data and are not in the repo, so the two tests that need them skip
# rather than fail when the folder is absent. Point YUZ_FIXTURES at a folder of your own.
FIXTURES = os.environ.get("YUZ_FIXTURES", os.path.join(ROOT, "fixtures"))


def fixtures_available():
    """True when FIXTURES holds at least one image the camera-less tests can analyse."""
    if not os.path.isdir(FIXTURES):
        return False
    return any(n.lower().endswith((".jpg", ".jpeg", ".png")) for n in os.listdir(FIXTURES))
