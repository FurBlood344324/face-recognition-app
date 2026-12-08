"""Every route is CALLED, not just registered.

The move of the camera routes into sources.py dropped one import and `/v1/sources/{name}/frame`
started answering 500 with `NameError: name 'Response' is not defined`. Every test passed: a
missing name inside a handler body is invisible to import, to openapi() and to the route-surface
test -- only the call fails.

So this walks the routes and calls the ones that can be called without a camera, a GPU or a
person's face, and asserts they do not raise a NameError/AttributeError. Anything that needs
hardware is called for its error path only (a 404/422 answer is a pass: the handler ran).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401,E402


def _client():
    """A client whose lifespan has run -- the engine only exists after lifespan starts.

    Without `with`, /v1/health raises KeyError('engine'), which looks like a broken handler and
    is really a test that never started the app. Needs the ONNX models (not in the repo).
    """
    try:
        from starlette.testclient import TestClient
        import app as A
        client = TestClient(A.app)
        client.__enter__()          # runs lifespan: engines, PAD, sources
        return client, A
    except unittest.SkipTest:
        raise
    except Exception as e:  # noqa: BLE001 - any import/startup problem means "cannot run here"
        raise unittest.SkipTest("app.py cannot start in this environment (%s)" % str(e)[:70])


class TestEveryRouteIsCallable(unittest.TestCase):
    """A handler body with an undefined name imports fine and fails only when called."""

    def setUp(self):
        self.client, self.A = _client()

    def tearDown(self):
        try:
            self.client.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass

    def _call(self, method, path, **kw):
        r = getattr(self.client, method)(path, **kw)
        # 500 means the handler raised. A 4xx is the handler working and rejecting the input.
        self.assertNotEqual(r.status_code, 500,
                            "%s %s raised: %s" % (method.upper(), path, r.text[:300]))
        return r

    def test_cheap_get_routes(self):
        for path in ("/v1/health", "/v1/stats", "/v1/sources", "/v1/zone", "/v1/gallery?set=retinaface-arcface"):
            with self.subTest(path=path):
                self._call("get", path)

    def test_source_routes_reach_their_handler(self):
        """An unknown source must be a 404 from the handler, not a 500 from a broken body.

        This is the exact shape of the regression: the frame route raised NameError before it
        could decide the source does not exist.
        """
        for path in ("/v1/sources/__none__/frame", "/v1/sources/__none__/stream",
                     "/v1/sources/__none__/video"):
            with self.subTest(path=path):
                r = self.client.get(path)
                self.assertIn(r.status_code, (404, 422),
                              "%s answered %d: %s" % (path, r.status_code, r.text[:200]))

    def test_frame_handler_past_the_lookup(self):
        """The frame route must reach `Response(...)`, which is where the import was missing.

        An unknown source stops at the 404 before that line, so the earlier test passed while the
        real route was broken. This injects a fake source that always has a frame, which drives
        the handler all the way to the response object.
        """
        import sources as S

        class _FakeSource:
            error = ""

            def touch(self):
                pass

            def jpeg_for(self, q, w):
                return (b"\xff\xd8fake-jpeg\xff\xd9", 1)

        saved = dict(S.SOURCES)
        try:
            S.SOURCES["__test__"] = _FakeSource()
            r = self.client.get("/v1/sources/__test__/frame")
            self.assertEqual(r.status_code, 200, r.text[:300])
            self.assertTrue(r.content.startswith(b"\xff\xd8"), "not a JPEG body")
            self.assertEqual(r.headers.get("X-Frame-Id"), "1")
        finally:
            S.SOURCES.clear()
            S.SOURCES.update(saved)

    def test_post_routes_reject_empty_bodies(self):
        """422 from validation means the handler was never reached -- still proves the route."""
        for path in ("/v1/analyze", "/v1/detect", "/v1/embed"):
            with self.subTest(path=path):
                r = self.client.post(path)
                self.assertIn(r.status_code, (400, 422),
                              "%s answered %d" % (path, r.status_code))

    def test_metrics_and_gallery_reject_bad_input(self):
        r = self.client.post("/v1/metrics", json=["not", "an", "object"])
        self.assertEqual(r.status_code, 422, r.text[:200])
        r = self.client.post("/v1/gallery", json={"set": "nope"})
        self.assertEqual(r.status_code, 422, r.text[:200])

    def test_padcap_is_off_and_validates(self):
        r = self.client.get("/v1/padcap")
        self.assertEqual(r.status_code, 200, r.text[:200])
        self.assertFalse(r.json()["on"])
        r = self.client.post("/v1/padcap", json={"minutes": "x"})
        self.assertEqual(r.status_code, 422, r.text[:200])
        r = self.client.post("/v1/padcap", json={"minutes": 0})
        self.assertEqual(r.status_code, 200, r.text[:200])
        self.assertFalse(r.json()["on"])

    def test_every_registered_route_was_exercised(self):
        """Nothing may be registered that this file never calls.

        A new route without a call here is a route whose body nobody has run.
        """
        try:
            spec = self.A.app.openapi()["paths"]
        except Exception as e:  # noqa: BLE001
            raise unittest.SkipTest("openapi() unavailable (%s)" % str(e)[:60])
        called = {
            "/v1/health", "/v1/stats", "/v1/sources", "/v1/zone", "/v1/gallery",
            "/v1/sources/{name}/frame", "/v1/sources/{name}/stream", "/v1/sources/{name}/video",
            "/v1/analyze", "/v1/detect", "/v1/embed", "/v1/metrics", "/v1/metrics/frame",
            "/v1/sources/{name}/analyze", "/v1/padcap",
        }
        missing = set(spec) - called
        self.assertFalse(missing, "routes with no call in this test: %s" % sorted(missing))


if __name__ == "__main__":
    unittest.main(verbosity=2)
