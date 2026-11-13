// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * RetinaFace: anchors, box and landmark decoding, NMS.
 *
 * These are transcriptions of `uniface/common.py` and
 * `uniface/detection/retinaface.py`, not reinterpretations: the parity harness
 * compares the resulting boxes against the Python detector on the same photo,
 * so any drift in a constant shows up as a box that no longer overlaps.
 */

import { letterbox, toNchw } from './imaging.js';

/** `uniface.common.generate_anchors` for the static 640x640 case. */
export function generateAnchors(imageWidth = 640, imageHeight = 640) {
  const steps = [8, 16, 32];
  const minSizes = [
    [16, 32],
    [64, 128],
    [256, 512],
  ];
  const anchors = [];
  for (let k = 0; k < steps.length; k += 1) {
    const step = steps[k];
    // Python uses math.ceil on both axes of (width, height).
    const mapHeight = Math.ceil(imageWidth / step);
    const mapWidth = Math.ceil(imageHeight / step);
    for (let i = 0; i < mapHeight; i += 1) {
      for (let j = 0; j < mapWidth; j += 1) {
        for (const minSize of minSizes[k]) {
          const skx = minSize / imageHeight;
          const sky = minSize / imageWidth;
          const cx = (j + 0.5) * step / imageHeight;
          const cy = (i + 0.5) * step / imageWidth;
          anchors.push(cx, cy, skx, sky);
        }
      }
    }
  }
  return new Float32Array(anchors);
}

/** `uniface.common.decode_boxes`, with the default variances [0.1, 0.2]. */
export function decodeBoxes(loc, priors, variances = [0.1, 0.2]) {
  const count = loc.length / 4;
  const out = new Float32Array(count * 4);
  for (let i = 0; i < count; i += 1) {
    const p = i * 4;
    const priorCx = priors[p];
    const priorCy = priors[p + 1];
    const priorW = priors[p + 2];
    const priorH = priors[p + 3];

    const cx = priorCx + loc[p] * variances[0] * priorW;
    const cy = priorCy + loc[p + 1] * variances[0] * priorH;
    const w = priorW * Math.exp(loc[p + 2] * variances[1]);
    const h = priorH * Math.exp(loc[p + 3] * variances[1]);

    out[p] = cx - w / 2;
    out[p + 1] = cy - h / 2;
    out[p + 2] = cx + w / 2;
    out[p + 3] = cy + h / 2;
  }
  return out;
}

/** `uniface.common.decode_landmarks`: 10 values per prior, 5 points. */
export function decodeLandmarks(predictions, priors, variances = [0.1, 0.2]) {
  const count = predictions.length / 10;
  const out = new Float32Array(count * 10);
  for (let i = 0; i < count; i += 1) {
    const p = i * 4;
    const l = i * 10;
    for (let point = 0; point < 5; point += 1) {
      const offset = l + point * 2;
      out[offset] = priors[p] + predictions[offset] * variances[0] * priors[p + 2];
      out[offset + 1] = priors[p + 1] + predictions[offset + 1] * variances[0] * priors[p + 3];
    }
  }
  return out;
}

/**
 * `uniface.common.non_max_suppression`.
 *
 * The Python version adds one pixel to each side when computing areas and
 * intersections (`+1`), so this does too: dropping the `+1` changes which of
 * two near-identical boxes survives and shows up as a parity miss.
 *
 * @param {Float32Array|number[][]} detections rows `[x1, y1, x2, y2, score]`.
 * @param {number} threshold IoU threshold.
 * @returns {number[]} retained indices, highest score first.
 */
export function nonMaxSuppression(detections, threshold) {
  const count = detections.length / 5;
  const row = (index, column) => detections[index * 5 + column];
  const order = Array.from({ length: count }, (_, i) => i)
    .sort((a, b) => row(b, 4) - row(a, 4));

  const areas = new Float64Array(count);
  for (let i = 0; i < count; i += 1) {
    areas[i] = (row(i, 2) - row(i, 0) + 1) * (row(i, 3) - row(i, 1) + 1);
  }

  const keep = [];
  let pending = order;
  while (pending.length > 0) {
    const best = pending[0];
    keep.push(best);
    if (pending.length === 1) break;
    const rest = pending.slice(1);
    const survivors = [];
    for (const candidate of rest) {
      const xx1 = Math.max(row(best, 0), row(candidate, 0));
      const yy1 = Math.max(row(best, 1), row(candidate, 1));
      const xx2 = Math.min(row(best, 2), row(candidate, 2));
      const yy2 = Math.min(row(best, 3), row(candidate, 3));
      const w = Math.max(0, xx2 - xx1 + 1);
      const h = Math.max(0, yy2 - yy1 + 1);
      const intersection = w * h;
      const union = areas[best] + areas[candidate] - intersection;
      const overlap = union <= 0 ? 0 : intersection / union;
      if (overlap <= threshold) survivors.push(candidate);
    }
    pending = survivors;
  }
  return keep;
}

/**
 * The whole detection pass, matching `RetinaFace.detect` with defaults: 640
 * letterbox, mean subtraction `[104, 117, 123]`, BGR without a swap, score
 * threshold 0.5, NMS 0.4, pre-NMS 5000, post-NMS 750.
 *
 * @param {object} options
 * @param {{inputName: string, run: (input: any) => Promise<any[]>}} options.session
 * @param {import('./imaging.js').BgrImage} options.image
 * @returns {Promise<Array<{bbox: number[], confidence: number, landmarks: number[][]}>>}
 */
export async function detectRetinaFace({
  session,
  image,
  ort,
  inputName,
  inputSize = 640,
  threshold = 0.5,
  nmsThreshold = 0.4,
}) {
  // Callers pass either my shelf entry (`inputName`) or a raw ort session
  // (`inputNames`); resolve once here so every caller cannot get it wrong.
  const feedName = inputName || session.inputName || session.inputNames?.[0];
  const boxed = letterbox(image, inputSize, inputSize);
  const tensor = toNchw(boxed, [104, 117, 123], [1, 1, 1], false);
  const outputs = await session.run({
    [feedName]: new ort.Tensor('float32', tensor, [1, 3, inputSize, inputSize]),
  });
  const values = Object.values(outputs).map((tensor_) => tensor_.data);
  const [loc, score, landmark] = values;

  const priors = generateAnchors(inputSize, inputSize);
  const boxes = decodeBoxes(loc, priors);
  const landmarksRaw = decodeLandmarks(landmark, priors);

  // `_scale_detections`: normalised coordinates times the padded canvas size,
  // divided by the letterbox factor.
  const scale = new Float32Array([boxed.width, boxed.height, boxed.width, boxed.height]);
  const count = boxes.length / 4;
  const detections = [];
  const keptLandmarks = [];
  for (let i = 0; i < count; i += 1) {
    const faceScore = score[i * 2 + 1];
    if (faceScore <= threshold) continue;
    const bbox = [
      (boxes[i * 4] * scale[0]) / boxed.resizeFactor,
      (boxes[i * 4 + 1] * scale[1]) / boxed.resizeFactor,
      (boxes[i * 4 + 2] * scale[2]) / boxed.resizeFactor,
      (boxes[i * 4 + 3] * scale[3]) / boxed.resizeFactor,
    ];
    const points = [];
    for (let point = 0; point < 5; point += 1) {
      points.push([
        (landmarksRaw[i * 10 + point * 2] * scale[0]) / boxed.resizeFactor,
        (landmarksRaw[i * 10 + point * 2 + 1] * scale[1]) / boxed.resizeFactor,
      ]);
    }
    detections.push([...bbox, faceScore]);
    keptLandmarks.push(points);
  }

  if (detections.length === 0) return [];

  // Sort by score, keep the pre-NMS top-k, suppress, then the post-NMS top-k.
  const flat = new Float32Array(detections.flat());
  const order = Array.from({ length: detections.length }, (_, i) => i)
    .sort((a, b) => flat[b * 5 + 4] - flat[a * 5 + 4])
    .slice(0, 5000);
  const sorted = new Float32Array(order.length * 5);
  const sortedLandmarks = [];
  order.forEach((source, index) => {
    sorted.set(flat.subarray(source * 5, source * 5 + 5), index * 5);
    sortedLandmarks.push(keptLandmarks[source]);
  });

  const keep = nonMaxSuppression(sorted, nmsThreshold).slice(0, 750);
  return keep.map((index) => ({
    bbox: Array.from(sorted.slice(index * 5, index * 5 + 4)),
    confidence: sorted[index * 5 + 4],
    landmarks: sortedLandmarks[index],
  }));
}
