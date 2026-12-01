import itertools
import math

import cv2
import numpy as np

MEAN = np.array([104, 117, 123], dtype=np.float32)
_MEAN_T = tuple(float(v) for v in MEAN)


def anchors(width, height):
    steps = [8, 16, 32]
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    out = []
    for k, step in enumerate(steps):
        fh, fw = math.ceil(height / step), math.ceil(width / step)
        # row-major, the order the ONNX Reshape flattens (y outer, x inner). uniface's own generator
        # swaps the two and only gets away with it because its default is square; at 640x384 the
        # priors land on the wrong cells and every box comes out transposed (test_facecore.py).
        for i, j in itertools.product(range(fh), range(fw)):
            for ms in min_sizes[k]:
                out += [(j + 0.5) * step / width, (i + 0.5) * step / height, ms / width, ms / height]
    return np.array(out, dtype=np.float32).reshape(-1, 4)


def letterbox(img, size):
    """Aspect-preserving resize onto a zero canvas, top-left aligned. Returns (canvas, factor)."""
    w, h = size
    ratio = float(img.shape[0]) / img.shape[1]
    if ratio > h / float(w):
        nh = h
        nw = int(nh / ratio)
    else:
        nw = w
        nh = int(nw * ratio)
    factor = float(nh) / img.shape[0]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
    return canvas, factor


def to_tensor(canvas, size):
    """BGR uint8 canvas -> NCHW float32 == (canvas.astype(f32) - MEAN).transpose(2,0,1)[None].

    The canvas must already be `size`: blobFromImage would otherwise resample it bilinearly and
    change the numbers silently, so that case is refused instead.
    """
    dnn = getattr(cv2, "dnn", None)
    if dnn is not None:
        if canvas.shape[1::-1] != tuple(size):
            raise ValueError("canvas %s does not match detector size %s" % (canvas.shape[:2], tuple(size)))
        # one fused pass: no uint8->f32 astype, no strided transpose, no ascontiguousarray copy
        return dnn.blobFromImage(canvas, 1.0, size, _MEAN_T, swapRB=False, crop=False)
    img = canvas.astype(np.float32) - MEAN
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def nms(dets, thr):
    x1, y1, x2, y2, sc = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = sc.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thr)[0] + 1]
    return keep


class RetinaFace:
    """runner: tensor (1,3,H,W) float32 -> [loc, conf, landmarks] (graph order)."""

    def __init__(self, runner, size=(640, 640), threshold=0.5, nms_threshold=0.4, pre_topk=5000, post_topk=750):
        self.runner, self.size = runner, size
        self.threshold, self.nms_threshold = threshold, nms_threshold
        self.pre_topk, self.post_topk = pre_topk, post_topk
        self.priors = anchors(size[0], size[1])
        w, h = size
        self._box_scale = np.array([w, h] * 2)      # int64 on purpose: same promotion as before
        self._lm_scale = np.array([w, h] * 5)

    def detect(self, img, threshold=None):
        """-> list of dicts {bbox:[x1,y1,x2,y2], kps:[[x,y]*5], score}, in `img` pixels."""
        thr = self.threshold if threshold is None else threshold
        canvas, factor = letterbox(img, self.size)
        tensor = to_tensor(canvas, self.size)
        outs = [np.asarray(o).reshape(-1, np.asarray(o).shape[-1]) for o in self.runner(np.ascontiguousarray(tensor))]
        # runners may return outputs in another order (TensorRT sorts bindings): tell them by width
        by_width = dict((o.shape[-1], o) for o in outs)
        if sorted(by_width) != [2, 4, 10]:
            raise ValueError("unexpected detector outputs: %s" % [o.shape for o in outs])
        loc, conf, lms = by_width[4], by_width[2], by_width[10]
        scores = conf[:, 1]
        keep_idx = np.flatnonzero(scores > thr)
        if keep_idx.size == 0:
            return []
        # decode only the priors that survived the score threshold (was: all of them, ~16800)
        scores = scores[keep_idx]
        loc, lms = loc[keep_idx], lms[keep_idx]
        p = self.priors[keep_idx]
        cxcy = p[:, :2] + loc[:, :2] * 0.1 * p[:, 2:]
        wh = p[:, 2:] * np.exp(loc[:, 2:] * 0.2)
        boxes = np.concatenate([cxcy - wh / 2, cxcy + wh / 2], axis=1)
        lm = lms.reshape(-1, 5, 2)
        lm = (p[:, None, :2] + lm * 0.1 * p[:, None, 2:]).reshape(-1, 10)
        boxes = boxes * self._box_scale / factor
        lm = lm * self._lm_scale / factor
        order = scores.argsort()[::-1][: self.pre_topk]
        boxes, lm, scores = boxes[order], lm[order], scores[order]
        dets = np.hstack((boxes, scores[:, None])).astype(np.float32, copy=False)
        keep = nms(dets, self.nms_threshold)[: self.post_topk]
        out = []
        for i in keep:
            out.append({"bbox": [float(v) for v in dets[i, :4]],
                        "kps": lm[i].reshape(5, 2).astype(np.float32).tolist(),
                        "score": float(dets[i, 4])})
        return out
