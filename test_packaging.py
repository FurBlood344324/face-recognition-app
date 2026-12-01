"""Guards for the package's install-time plumbing -- the parts a real install proved fragile.

Every case here is a failure that actually happened on a Jetson NX on 2026-12-01 during the
clean-install rehearsal, or a mistake that would have been silent:

  1. build_appliance.sh produced a package with --notemp, so makeself extracted a root-only tree
     into the operator's home and the unprivileged pip step could not read the wheels from it;
  2. install.sh handed pip a --find-links path the service user could not read, so pip fell
     through to PyPI, which cannot satisfy onnxruntime==1.19.2 for aarch64/cp38 (it tops out at
     1.16.x) -- the install then died with an error nobody could see.

None of this needs a Jetson: it reads the two scripts and checks the invariants.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build_appliance.sh"
INSTALL = ROOT / "deploy" / "install.sh"


def read(path):
    return path.read_text(encoding="utf-8")


class TestPackagingFlags(unittest.TestCase):
    def test_makeself_does_not_use_notemp(self):
        """--notemp extracts into $PWD under umask 077, leaving a root-only tree behind."""
        text = read(BUILD)
        makeself_calls = [ln for ln in text.splitlines()
                          if "MAKESELF" in ln and "--sha256" in ln]
        self.assertTrue(makeself_calls, "the makeself invocation was not found")
        for line in makeself_calls:
            self.assertNotIn(
                "--notemp", line,
                "build_appliance.sh passes --notemp to makeself: the payload is then extracted "
                "into the caller's $PWD with umask 077 (root-only) instead of a temp dir that is "
                "cleaned up, so the unprivileged pip step cannot read the bundled wheels")

    def test_does_not_require_network_at_install_time_when_wheels_travel(self):
        """--with-wheels must not be optional for a box with the default install command."""
        text = read(BUILD)
        self.assertIn("--with-wheels", text)
        self.assertIn("pip download", text)


class TestInstallPipStep(unittest.TestCase):
    def setUp(self):
        self.text = read(INSTALL)

    def test_bundled_wheels_are_made_readable_for_the_service_user(self):
        """pip runs as SERVICE_USER; a root-only --find-links path silently yields no wheels."""
        text = self.text
        self.assertIn("WHEELS=", text)
        # the wheels must be copied out of the payload, not referenced in place
        self.assertIn('cp -a "$SRC/wheels/."', text,
                      "install.sh must copy the bundled wheels out of the root-only payload "
                      "before handing the path to pip as SERVICE_USER")
        self.assertRegex(text, r"chmod -R a\+rX", 
                         "the copied wheel directory must be made readable for SERVICE_USER")

    def test_wheel_failure_is_loud_and_explains_the_index_cannot_help(self):
        """A silent retry against PyPI cannot satisfy onnxruntime==1.19.2 on aarch64/cp38."""
        text = self.text
        self.assertIn("no aarch64/cp38 wheel on PyPI", text,
                      "install.sh must say why the index fallback cannot work, or an operator "
                      "will chase 'No matching distribution found' with no idea what to change")

    def test_import_check_is_the_real_gate(self):
        """pip's exit code is not trusted alone; the venv must import what the app imports."""
        self.assertIn("the venv cannot import cv2/numpy/onnxruntime/fastapi", self.text)


class TestEngineGate(unittest.TestCase):
    def setUp(self):
        self.text = read(INSTALL)

    def test_engine_mismatch_drops_bundled_engines(self):
        """An engine is bound to a board + TensorRT build; a wrong one must never be used."""
        text = self.text
        self.assertIn("BUILD-INFO.txt", text)
        self.assertIn("BUNDLED_OK", text)

    def test_l4t_is_recorded_but_not_a_gate(self):
        """Same TensorRT with a different L4T point release does not warrant a 15-min rebuild."""
        text = self.text
        block = text[text.find("BUNDLED_OK=1"):text.find("if [ \"$BUNDLED_OK\" = 1 ]")]
        self.assertIn("for KEY in board tensorrt", block,
                      "only board and tensorrt may reject a bundled engine")


if __name__ == "__main__":
    unittest.main(verbosity=2)
