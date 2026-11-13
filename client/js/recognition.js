// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * ArcFace and AgeGender, transcribed from uniface.
 *
 * Both take an aligned or box-cropped face, so the crop is done by
 * `imaging.js` and the network only normalises and runs. The mean/std and the
 * swapRB flag are uniface's: ArcFace swaps BGR to RGB internally
 * (`PreprocessConfig` with a scalar mean), AgeGender swaps too.
 */

import { alignFace, bboxCenterAlignment, toNchw } from './imaging.js';

/**
 * `ArcFace.preprocess`: resize to 112, BGR to RGB, `(x - 127.5) / 127.5`.
 * The scalar branch of uniface goes through `cv2.dnn.blobFromImage` with
 * `swapRB=True`, which is the same arithmetic.
 */
export function arcfaceInput(aligned, size = 112) {
  return toNchw(aligned, [127.5, 127.5, 127.5], [127.5, 127.5, 127.5], true);
}

/**
 * A 512-d L2-normalised embedding for one face, from its 5 landmarks.
 *
 * @param {object} options
 * @param {{inputName: string, run: Function}} options.session
 * @param {import('./imaging.js').BgrImage} options.image
 * @param {number[][]} options.landmarks 5 points, `[x, y]` each.
 */
export async function recognizeFace({ session, image, landmarks, ort, inputName, size = 112 }) {
  const feedName = inputName || session.inputName || session.inputNames?.[0];
  const aligned = alignFace(image, landmarks, size);
  const tensor = arcfaceInput(aligned, size);
  const outputs = await session.run({
    [feedName]: new ort.Tensor('float32', tensor, [1, 3, size, size]),
  });
  const raw = Object.values(outputs)[0].data;
  let norm = 0;
  for (let i = 0; i < raw.length; i += 1) norm += raw[i] * raw[i];
  norm = Math.sqrt(norm) || 1;
  const embedding = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i += 1) embedding[i] = raw[i] / norm;
  return { embedding, aligned };
}

/**
 * `AgeGender.preprocess`: centre the box, scale so the long side times 1.5
 * fills the input, then BGR to RGB with no mean subtraction.
 */
export function ageGenderInput(image, bbox, size) {
  const width = bbox[2] - bbox[0];
  const height = bbox[3] - bbox[1];
  const center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2];
  // uniface: scale = input_size[1] / (max(width, height) * 1.5)
  const scale = size / (Math.max(width, height) * 1.5);
  const aligned = bboxCenterAlignment(image, center, size, scale);
  return toNchw(aligned, [0, 0, 0], [1, 1, 1], true);
}

/**
 * `AgeGender.postprocess`: two gender logits then a normalised age, and the
 * label uniface prints (`DemographyResult`, 0 female, 1 male).
 */
export function ageGenderPostprocess(prediction) {
  // `uniface` uses `np.argmax` over the two logits. Comparing the first value
  // against the second (`>=`) is not the same thing: with logits
  // `[-2.46, 2.46]` argmax is index 1 (Male), while `-2.46 >= 2.46` is false
  // and claimed Female for every face. Take the maximum, not a threshold.
  const gender = prediction[1] > prediction[0] ? 1 : 0;
  const age = Math.round(prediction[2] * 100);
  return { gender, sex: gender === 1 ? 'Male' : 'Female', age };
}

export async function ageGenderPredict({ session, image, bbox, ort, inputName, size = 96 }) {
  const feedName = inputName || session.inputName || session.inputNames?.[0];
  const tensor = ageGenderInput(image, bbox, size);
  const outputs = await session.run({
    [feedName]: new ort.Tensor('float32', tensor, [1, 3, size, size]),
  });
  const prediction = Object.values(outputs)[0].data;
  return ageGenderPostprocess(prediction);
}

/**
 * Emotion, from the ONNX export of `affecnet7.script`.
 *
 * The TorchScript archive cannot be loaded by ort-web, so the page ships
 * `affecnet7.onnx`. `scripts/check_emotion_export.py` proves on the sample
 * photo that this export reproduces the original: worst logit delta 3.3e-6
 * with no label change, so the numbers on this card are the library's numbers.
 *
 * Preprocessing is `Emotion.preprocess`: aligned 112, BGR to RGB, `/255`, then
 * the ImageNet mean and std.
 */
export const EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Fear', 'Disgust', 'Angry'];

const EMOTION_MEAN = [0.485, 0.456, 0.406];
const EMOTION_STD = [0.229, 0.224, 0.225];

export function emotionInput(aligned, size = 112) {
  const { data } = aligned;
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0, p = 0; i < data.length; i += 3, p += 1) {
    out[p] = (data[i + 2] / 255 - EMOTION_MEAN[0]) / EMOTION_STD[0];
    out[plane + p] = (data[i + 1] / 255 - EMOTION_MEAN[1]) / EMOTION_STD[1];
    out[2 * plane + p] = (data[i] / 255 - EMOTION_MEAN[2]) / EMOTION_STD[2];
  }
  return out;
}

/** `Emotion.postprocess`: softmax, argmax, label and its probability. */
export function emotionPostprocess(logits) {
  let maximum = -Infinity;
  for (const value of logits) maximum = Math.max(maximum, value);
  let total = 0;
  const probabilities = [];
  for (const value of logits) {
    const exponent = Math.exp(value - maximum);
    probabilities.push(exponent);
    total += exponent;
  }
  let best = 0;
  for (let i = 1; i < probabilities.length; i += 1) {
    if (probabilities[i] > probabilities[best]) best = i;
  }
  return {
    emotion: EMOTION_LABELS[best],
    confidence: probabilities[best] / total,
    index: best,
  };
}

export async function predictEmotion({ session, image, landmarks, ort, inputName, size = 112 }) {
  const feedName = inputName || session.inputName || session.inputNames?.[0];
  const aligned = alignFace(image, landmarks, size);
  const tensor = emotionInput(aligned, size);
  const outputs = await session.run({
    [feedName]: new ort.Tensor('float32', tensor, [1, 3, size, size]),
  });
  return emotionPostprocess(Object.values(outputs)[0].data);
}
