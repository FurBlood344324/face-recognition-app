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

ROOT = Path(__file__).resolve().parents[2]  # tests/unit/ -> project root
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


class TestBuildInputs(unittest.TestCase):
    def setUp(self):
        self.text = read(BUILD)

    def test_wide_detector_is_required(self):
        """det_wide defaults to true: without the wide model every frame silently falls back.

        The build used to check only the two core models, so a package could ship without the
        640x384 detector and still install -- the service would simply stop using it, which is
        an accuracy loss nobody sees.
        """
        block = self.text[self.text.find("for m in retinaface_mnet_v2.static.onnx"):]
        block = block[:block.find("done")]
        self.assertIn("640x384", block,
                      "build_appliance.sh must require retinaface_mnet_v2_640x384.static.onnx")

    def test_missing_model_error_says_how_to_get_it(self):
        """The models are not in the repo; a bare 'missing file' sends the reader hunting."""
        self.assertIn("docs/models.md", self.text,
                      "the missing-model error must point at the page that explains the export")


class TestRouteSurface(unittest.TestCase):
    """The split of app.py into app.py + sources.py must not lose a route.

    A router that is defined but never included answers 404 while the module still imports
    cleanly, so "it imports" proves nothing. This asserts the URL surface itself, against the
    list the client actually calls.
    """

    EXPECTED = {
        "/v1/analyze", "/v1/detect", "/v1/embed", "/v1/health", "/v1/stats",
        "/v1/gallery", "/v1/zone", "/v1/metrics", "/v1/metrics/frame", "/v1/padcap",
        "/v1/sources", "/v1/sources/{name}/frame", "/v1/sources/{name}/analyze",
        "/v1/sources/{name}/stream", "/v1/sources/{name}/video",
    }

    def test_every_route_is_registered(self):
        try:
            from starlette.testclient import TestClient  # noqa: F401
            import app as A
        except Exception as e:  # torch/onnx not installed in a shell-only CI job
            raise unittest.SkipTest("app.py is not importable here (%s)" % str(e)[:60])
        paths = {p for p in A.app.openapi()["paths"] if p.startswith("/v1")}
        missing = self.EXPECTED - paths
        self.assertFalse(missing, "routes disappeared from the app: %s" % sorted(missing))

    def test_sources_module_is_separate_and_included(self):
        text = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("include_router", text,
                      "app.py no longer registers the sources router")
        self.assertTrue((ROOT / "sources.py").is_file(),
                        "sources.py is missing -- the camera routes had nowhere to go")


class TestOperatorScripts(unittest.TestCase):
    def test_every_operator_script_ships_in_the_package(self):
        """A box has no git checkout: if a script is not in the payload, it does not exist.

        deploy/restore.sh was written after the packaging list and would have been left behind,
        so an operator would have had to copy it by hand -- exactly the local dependency this
        package is supposed to remove.
        """
        text = read(BUILD)
        block = text[text.find("cp deploy/install.sh"):]
        block = block[:block.find("|| true")]
        for script in ("install.sh", "uninstall.sh", "migrate-existing.sh",
                       "rollback.sh", "restore.sh"):
            self.assertIn(script, block, "deploy/%s is not copied into the package" % script)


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


class TestUnitFile(unittest.TestCase):
    def setUp(self):
        self.text = read(ROOT / "deploy" / "face-recognition-app.service")

    def test_atomically_written_files_are_not_bind_mounted(self):
        """gallery.json and zone.json are saved as tmp + rename over the old file.

        A file-level ReadWritePaths entry makes systemd bind-mount that file onto itself, and a
        rename onto a mount point fails with EBUSY. That is what happened from 2026-12-02 on:
        every POST /v1/gallery and /v1/zone returned 500 ("Device or resource busy:
        gallery.json.tmp -> gallery.json"), the page swallowed it, and a deleted identity came
        back on reload (log 0384). Only directories may be listed.
        """
        tokens = []
        for line in self.text.splitlines():
            if line.startswith("ReadWritePaths=") or (tokens and line.startswith(" ")):
                tokens += line.replace("ReadWritePaths=", "").replace("\\", " ").split()
        self.assertTrue(tokens, "ReadWritePaths= not found")
        for token in tokens:
            self.assertFalse(token.lstrip("-").endswith(".json"),
                             "%r is a file: a bind-mounted file cannot be replaced by rename "
                             "(EBUSY), list its directory or nothing" % token)
        self.assertIn("ProtectSystem=full", self.text,
                      "the prefix stays writable only under ProtectSystem=full, not strict")


class TestSharedLeaves(unittest.TestCase):
    def setUp(self):
        self.text = read(INSTALL)

    def test_pad_is_not_a_shared_symlink_leaf(self):
        """pad/ is both code and data: it carries the ONNX sources the build needs.

        Symlinking it would hide those sources; keeping it per release would put the built
        liveness engine inside a tree that pruning deletes. It therefore has to be a real
        directory in the release, with the built engine in the shared tree.
        """
        line = [ln for ln in self.text.splitlines() if ln.startswith("SHARED=")]
        self.assertTrue(line, "SHARED= not found")
        self.assertNotIn("pad", line[0].split('"')[1].split(),
                         "pad/ must not be a shared symlink leaf")

    def test_engine_build_is_told_where_to_put_the_liveness_engine(self):
        """build_engines.sh defaults to pad/ relative to the release; the installer must override."""
        self.assertIn("PAD_ENGINE_DIR=", self.text,
                      "install.sh must pass PAD_ENGINE_DIR so the built liveness engine lands "
                      "in the shared tree instead of the prunable release directory")
        # build_engines.sh travels inside app/, not at the payload root
        build = read(ROOT / "build_engines.sh")
        self.assertIn("PAD_ENGINE_DIR=", build,
                      "build_engines.sh must honour PAD_ENGINE_DIR, otherwise the liveness "
                      "engine is written next to its sources inside the prunable release")


class TestLivenessEngineSurvivesUpgrade(unittest.TestCase):
    def test_engine_is_carried_out_of_a_release_about_to_be_pruned(self):
        """An install that wrote the engine into releases/<ver>/pad/ must not lose it.

        With the engine gone the door keeps working and liveness turns itself off silently --
        the worst failure mode for a security product, because nothing looks broken.
        """
        text = read(INSTALL)
        block = text[text.find('install -d -m 0755 "$PREFIX/metrics"'):]
        block = block[:block.find("# cut over")]
        self.assertIn("carried the liveness engine", block,
                      "install.sh must move a liveness engine found in an old release's pad/ "
                      "into the shared tree before pruning that release")


class TestConfigPaths(unittest.TestCase):
    def setUp(self):
        self.text = read(INSTALL)

    def test_client_path_follows_the_running_release(self):
        """client/ is code: under the release layout it is not at the prefix root at all."""
        self.assertIn('"current/client"', self.text,
                      "the client path must resolve inside current/, not at the prefix root")

    def test_paths_are_rewritten_on_every_install(self):
        """A stale path into a pruned release breaks the box silently."""
        # the python block must run unconditionally, not only when config.json was just created
        block = self.text[self.text.find('step "config"'):self.text.find('step "operator data"')]
        self.assertIn("python3 - ", block)
        self.assertIn("EXISTING_CONF", block,
                      "the config step must distinguish 'just created' from 'already there' and "
                      "still rewrite the paths block in both cases")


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
