import cv2
import numpy as np

# ArcFace 112x112 reference for (left eye, right eye, nose, left mouth, right mouth)
REFERENCE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def similarity(src, dst):
    """Least-squares similarity transform src->dst (Umeyama), 2x3 matrix. Same estimate as skimage's."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T.dot(s0) / n
    u, sv, vt = np.linalg.svd(cov)
    sign = np.ones(2)
    if np.linalg.det(cov) < 0:
        sign[1] = -1
    r = u.dot(np.diag(sign)).dot(vt)
    var_s = (s0 ** 2).sum() / n
    scale = (sv * sign).sum() / var_s
    t = mu_d - scale * r.dot(mu_s)
    m = np.zeros((2, 3))
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def align_face(image, kps, size=112):
    """Warp `image` so the 5 landmarks land on the ArcFace template; returns a size x size BGR crop."""
    kps = np.asarray(kps, dtype=np.float32)
    if kps.shape != (5, 2):
        raise ValueError("need 5 landmarks, got shape %s" % (kps.shape,))
    ratio = float(size) / 112.0
    m = similarity(kps, REFERENCE * ratio)
    return cv2.warpAffine(image, m, (size, size), borderValue=0.0)
