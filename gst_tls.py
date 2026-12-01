"""GL dispatcher preload for the gst decoder path on the Jetson.

`nvv4l2decoder` and `nvvideoconvert` link against `libGLdispatch.so.0`. If numpy/uvicorn (or
anything else that claims static TLS) is imported first, loading those plugins fails with

    cannot allocate memory in static TLS block

and the pipeline silently comes up without a decoder. Loading libGLdispatch with RTLD_GLOBAL
*before* those imports reserves its TLS slot up front. Only the gst path does this: with
FRA_DECODER unset nothing here runs and the opencv path is byte-for-byte the old behaviour.

Call `preload()` at the very top of a process, before `import cv2` / `import numpy`.
"""
import ctypes
import os
import sys

PATHS = ("/lib/aarch64-linux-gnu/libGLdispatch.so.0",
         "/usr/lib/aarch64-linux-gnu/libGLdispatch.so.0")

_WARNED = False


def wanted():
    # config.json + FRA_DECODER + legacy YUZ_DECODER, in that precedence order. Read here
    # rather than through source.py: this module runs before cv2/numpy claim TLS space, so
    # it must not import anything heavy.
    try:
        import config as cfgmod
        raw = cfgmod.cfg("FRA_DECODER", "decoder", "")
    except Exception:
        raw = os.environ.get("FRA_DECODER") or os.environ.get("YUZ_DECODER") or ""
    return str(raw).strip().lower() == "gst"


def preload():
    """Load libGLdispatch RTLD_GLOBAL when FRA_DECODER=gst. Idempotent, never raises.

    Returns True if the library is mapped (now or already), False if there was nothing to
    load on this machine (a PC build has no such file; that is not an error).
    """
    global _WARNED
    if not wanted():
        return False
    # only when the gst plugins are present: otherwise nothing needed this library
    if not os.path.exists(PATHS[0]) and not os.path.exists(PATHS[1]):
        return False
    for path in PATHS:
        if not os.path.exists(path):
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            return True
        except OSError as e:
            if not _WARNED:
                _WARNED = True
                sys.stderr.write("source: cannot preload %s (%s); the gst decoder may be unavailable\n"
                                 % (path, str(e)[:120]))
                sys.stderr.flush()
            return False
    return False
