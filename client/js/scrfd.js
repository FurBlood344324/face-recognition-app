// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * SCRFD 10G, transcribed from `uniface/detection/scrfd.py`.
 *
 * The decoder is different from RetinaFace's in every step that matters: the
 * anchors are per-stride squares with two per location, the predictions are
 * already distances from the anchor centre scaled by the stride, and the
 * letterbox is the other helper (`resize_image`, zero padded, no mean).
 * Sharing one decoder between the two detectors would be wrong.
 */

import { letterbox, toNchw } from './imaging.js';
import { nonMaxSuppression } from './retinaface.js';

/** Anchor centres for one stride, in model pixels, two anchors deep. */
export function anchorCenters(featureHeight, featureWidth, stride, numAnchors = 2) {
  const centers = new Float32Array(featureHeight * featureWidth * numAnchors * 2);
  let at = 0;
  for (let y = 0; y < featureHeight; y += 1) {
    for (let x = 0; x < featureWidth; x += 1) {
      const cx = x * stride;
      const cy = y * stride;
      for (let anchor = 0; anchor < numAnchors; anchor += 1) {
        centers[at] = cx;
        centers[at + 1] = cy;
        at += 2;
      }
    }
  }
  return centers;
}

/** `distance2bbox`: the model predicts left/top/right/bottom offsets from the anchor. */
export function distanceToBbox(centers, distances, count) {
  const out = new Float32Array(count * 4);
  for (let i = 0; i < count; i += 1) {
    const cx = centers[i * 2];
    const cy = centers[i * 2 + 1];
    out[i * 4] = cx - distances[i * 4];
    out[i * 4 + 1] = cy - distances[i * 4 + 1];
    out[i * 4 + 2] = cx + distances[i * 4 + 2];
    out[i * 4 + 3] = cy + distances[i * 4 + 3];
  }
  return out;
}

/** `distance2kps`: five landmark offsets, each as a pair. */
export function distanceToKeypoints(centers, distances, count, points = 5) {
  const out = new Float32Array(count * points * 2);
  for (let i = 0; i < count; i += 1) {
    const cx = centers[i * 2];
    const cy = centers[i * 2 + 1];
    for (let point = 0; point < points; point += 1) {
      // `uniface.common.distance2kps` walks the flat distance array in twos and
      // always adds the anchor's x to the even entry and its y to the odd one.
      out[(i * points + point) * 2] = cx + distances[i * points * 2 + point * 2];
      out[(i * points + point) * 2 + 1] = cy + distances[i * points * 2 + point * 2 + 1];
    }
  }
  return out;
}

const STRIDES = [8, 16, 32];

/**
 * The whole detection pass, matching `SCRFD.detect` with the lab's defaults:
 * 640 letterbox (`resize_image`, zero pad), `(x - 127.5) / 127.5` with no RB
 * swap, threshold 0.5, NMS 0.4.
 *
 * The graph emits nine outputs in a fixed order: three score maps for strides
 * 8/16/32, then three box maps, then three keypoint maps. The decoder reads
 * them by position because that is what the model ships.
 */
export async function detectScrfd({
  session,
  image,
  ort,
  inputName,
  outputNames,
  inputSize = 640,
  threshold = 0.5,
  nmsThreshold = 0.4,
}) {
  const feedName = inputName || session.inputName || session.inputNames?.[0];
  const boxed = letterbox(image, inputSize, inputSize);
  const tensor = toNchw(boxed, [127.5, 127.5, 127.5], [127.5, 127.5, 127.5], false);
  const outputs = await session.run({
    [feedName]: new ort.Tensor('float32', tensor, [1, 3, inputSize, inputSize]),
  });
  // This graph names its outputs "448", "471", "494", ... and JavaScript
  // enumerates integer-like keys in ascending numeric order, not insertion
  // order. `Object.values` therefore handed back the score map as the box map
  // and produced 885 faces. Read by name, in graph order.
  const names = outputNames || Object.keys(outputs);
  const values = names.map((name) => outputs[name].data);

  const scores = [];
  const boxes = [];
  const landmarks = [];
  for (let level = 0; level < STRIDES.length; level += 1) {
    const stride = STRIDES[level];
    const scoreMap = values[level];
    const boxMap = values[STRIDES.length + level];
    const kpsMap = values[2 * STRIDES.length + level];
    const featureHeight = Math.trunc(inputSize / stride);
    const featureWidth = Math.trunc(inputSize / stride);
    const count = featureHeight * featureWidth * 2;
    const centers = anchorCenters(featureHeight, featureWidth, stride);

    const scaledBoxes = new Float32Array(boxMap.length);
    for (let i = 0; i < boxMap.length; i += 1) scaledBoxes[i] = boxMap[i] * stride;
    const scaledKps = new Float32Array(kpsMap.length);
    for (let i = 0; i < kpsMap.length; i += 1) scaledKps[i] = kpsMap[i] * stride;

    const decodedBoxes = distanceToBbox(centers, scaledBoxes, count);
    const decodedKps = distanceToKeypoints(centers, scaledKps, count);

    for (let i = 0; i < count; i += 1) {
      // Score maps ship as `[count, 1]`; the face score is the first element.
      const score = scoreMap[i];
      if (!(score >= threshold)) continue;
      scores.push(score);
      boxes.push(
        decodedBoxes[i * 4] / boxed.resizeFactor,
        decodedBoxes[i * 4 + 1] / boxed.resizeFactor,
        decodedBoxes[i * 4 + 2] / boxed.resizeFactor,
        decodedBoxes[i * 4 + 3] / boxed.resizeFactor,
      );
      const points = [];
      for (let point = 0; point < 5; point += 1) {
        points.push([
          decodedKps[(i * 5 + point) * 2] / boxed.resizeFactor,
          decodedKps[(i * 5 + point) * 2 + 1] / boxed.resizeFactor,
        ]);
      }
      landmarks.push(points);
    }
  }

  if (!scores.length) return [];

  // `detect` sorts every candidate by score first, then suppresses.
  const order = Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const flat = new Float32Array(order.length * 5);
  const sortedLandmarks = [];
  order.forEach((source, index) => {
    flat[index * 5] = boxes[source * 4];
    flat[index * 5 + 1] = boxes[source * 4 + 1];
    flat[index * 5 + 2] = boxes[source * 4 + 2];
    flat[index * 5 + 3] = boxes[source * 4 + 3];
    flat[index * 5 + 4] = scores[source];
    sortedLandmarks.push(landmarks[source]);
  });

  const keep = nonMaxSuppression(flat, nmsThreshold);
  return keep.map((index) => ({
    bbox: Array.from(flat.slice(index * 5, index * 5 + 4)),
    confidence: flat[index * 5 + 4],
    landmarks: sortedLandmarks[index],
  }));
}
