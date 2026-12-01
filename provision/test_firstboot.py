#!/usr/bin/env python3
"""Tests for provision/firstboot.sh -- the per-device step an image cannot do.

The point of these tests is the failure side, not the happy path: an image goes to a batch,
so the script must refuse a wrong serial, refuse a broken identity file before writing
anything, and never print a camera password. A root-owned install is simulated with a
throwaway prefix and a fake serial file, so no Jetson and no root are needed.
"""
import json
import os
import pathlib
import subprocess
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE / "firstboot.sh"


class FirstBootTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self.prefix = root / "opt" / "face-recognition-app"
        self.conf = root / "etc" / "face-recognition-app"
        self.prefix.mkdir(parents=True)
        self.conf.mkdir(parents=True)
        (self.conf / "config.json").write_text(json.dumps({
            "service": {"port": 8765, "runner": "tensorrt"},
            "recognition": {"threshold": 0.4024, "pad_enabled": True},
        }, indent=2))
        (self.prefix / "sources.json").write_text("{}\n")
        self.serial_file = root / "serial"
        self.serial_file.write_text("1420122042157\0")
        self.stick = root / "media" / "usb" / "face-recognition"
        self.stick.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def run_script(self, *args, stick_file=None, name=None):
        env = dict(os.environ)
        env["FRA_SERIAL_FILE"] = str(self.serial_file)
        # the stick globs are absolute paths; point them at the throwaway tree
        env["FRA_STICK_DIR"] = str(self.stick)
        env["PREFIX"] = str(self.prefix)
        env["CONF_DIR"] = str(self.conf)
        cmd = ["bash", str(SCRIPT), *args]
        return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)

    def write_identity(self, doc, name=None):
        target = self.stick / (name or "1420122042157.json")
        target.write_text(json.dumps(doc, indent=2))
        return target

    # ------------------------------------------------------------------ tests
    def test_serial_is_reported(self):
        out = self.run_script("--serial")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "1420122042157")

    def test_wrong_serial_is_refused_and_nothing_is_written(self):
        ident = self.write_identity({"serial": "999", "sources": {"a": "rtsp://x/"}})
        out = self.run_script("--identity", str(ident))
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("is for serial 999", out.stdout + out.stderr)
        self.assertEqual(json.loads((self.prefix / "sources.json").read_text()), {})

    def test_broken_json_is_refused_before_any_write(self):
        ident = self.stick / "1420122042157.json"
        ident.write_text("{not json")
        out = self.run_script()
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("not valid JSON", out.stdout + out.stderr)
        self.assertEqual(json.loads((self.prefix / "sources.json").read_text()), {})
        self.assertFalse((self.prefix / ".provisioned").exists())

    def test_source_without_url_is_refused(self):
        ident = self.write_identity({"sources": {"cam": {"user": "u"}}})
        out = self.run_script()
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("has no url", out.stdout + out.stderr)
        self.assertEqual(json.loads((self.prefix / "sources.json").read_text()), {})

    def test_full_identity_is_applied_and_marked(self):
        ident = self.write_identity({
            "serial": "1420122042157",
            "config": {"recognition": {"threshold": 0.5}, "service": {"threads": 6}},
            "sources": {"kapi1": {"url": "rtsp://10.0.0.1:554/", "user": "u", "password": "p",
                                  "role": "recognition"}},
            "zone": [[0, 0], [10, 0], [10, 10], [0, 10]],
        })
        out = self.run_script("--identity", str(ident))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        cfg = json.loads((self.conf / "config.json").read_text())
        # deep merge: the file carried two keys, the rest of the config survives
        self.assertEqual(cfg["recognition"]["threshold"], 0.5)
        self.assertTrue(cfg["recognition"]["pad_enabled"])
        self.assertEqual(cfg["service"]["threads"], 6)
        self.assertEqual(cfg["service"]["port"], 8765)
        src = json.loads((self.prefix / "sources.json").read_text())
        self.assertEqual(src["kapi1"]["role"], "recognition")
        self.assertEqual(oct((self.prefix / "sources.json").stat().st_mode & 0o777), "0o600")
        zone = json.loads((self.prefix / "zone.json").read_text())
        self.assertEqual(len(zone["points"]), 4)
        marker = (self.prefix / ".provisioned").read_text()
        self.assertIn("serial=1420122042157", marker)
        self.assertNotIn("rtsp://", marker)

    def test_password_is_never_printed(self):
        ident = self.write_identity({
            "sources": {"kapi1": {"url": "rtsp://10.0.0.1:554/", "user": "u",
                                  "password": "SUPERSECRET"}},
        })
        # neither the rehearsal nor the real run may put the password on stdout/stderr
        for args in (("--dry-run",), ()):
            out = self.run_script(*(args + ("--identity", str(ident))))
            self.assertNotIn("SUPERSECRET", out.stdout + out.stderr)

    def test_dry_run_writes_nothing(self):
        ident = self.write_identity({"sources": {"kapi1": "rtsp://10.0.0.2:554/"}})
        out = self.run_script("--dry-run", "--identity", str(ident))
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual(json.loads((self.prefix / "sources.json").read_text()), {})
        self.assertFalse((self.prefix / ".provisioned").exists())

    def test_second_run_is_a_no_op(self):
        ident = self.write_identity({"sources": {"kapi1": "rtsp://10.0.0.1:554/"}})
        first = self.run_script("--identity", str(ident))
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        # change the file: a provisioned box must not silently re-apply a different identity
        ident.write_text(json.dumps({"sources": {"other": "rtsp://10.9.9.9:554/"}}))
        second = self.run_script("--identity", str(ident))
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertIn("already provisioned", second.stdout)
        src = json.loads((self.prefix / "sources.json").read_text())
        self.assertIn("kapi1", src)

    def test_missing_identity_keeps_the_box_on_defaults(self):
        out = self.run_script()
        self.assertEqual(out.returncode, 2, out.stdout + out.stderr)
        self.assertIn("no identity for serial 1420122042157", out.stdout + out.stderr)
        self.assertEqual(json.loads((self.prefix / "sources.json").read_text()), {})
        self.assertFalse((self.prefix / ".provisioned").exists())

    def test_shared_device_json_is_used_when_no_serial_file_exists(self):
        ident = self.stick / "device.json"
        ident.write_text(json.dumps({"sources": {"kapi1": "rtsp://10.0.0.3:554/"}}))
        out = self.run_script()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        src = json.loads((self.prefix / "sources.json").read_text())
        self.assertIn("kapi1", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
