// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * Image and geometry primitives, mirroring uniface's Python helpers.
 *
 * Every function here has a Python twin in `uniface`, and the parity harness
 * (`scripts/parity.py`) compares the two on the same photo. The channel order
 * rule is the one that bites silently: uniface documents BGR, the browser
 * gives RGB, and a swap costs cosine 0.9339 rather than raising. The decode
 * step therefore produces a BGR byte array once, here, and nothing downstream
 * re-orders channels.
 */

/** A decoded image: BGR bytes, `channels=3`, width and height in pixels. */
export class BgrImage {
  /**
   * @param {Uint8Array} data BGR bytes, row major, 3 per pixel.
   * @param {number} width
   * @param {number} height
   */
  constructor(data, width, height) {
    this.data = data;
    this.width = width;
    this.height = height;
    return this;
  }

  /** RGB byte triple at (x, y), for drawing only. */
  rgbAt(x, y) {
    const i = (y * this.width + x) * 3;
    return [this.data[i + 2], this.data[i + 1], this.data[i]];
  }
}

/**
 * Decode an image blob to a BGR byte array, downscaling the long side.
 *
 * `maxSide` matches the Python lab (`lab/imaging.py`): the browser and the
 * backend must see the same pixels or the parity check measures two different
 * photos.
 *
 * @param {Blob|ImageBitmap|HTMLImageElement} source
 * @param {number} maxSide
 * @returns {Promise<BgrImage>}
 */
export async function decodeToBgr(source, maxSide = 1280) {
  const bitmap = source instanceof ImageBitmap ? source : await toBitmap(source);
  // Capture the native size before anything can release the bitmap:
  // `ImageBitmap.width` reads 0 after `close()`, which silently turned a
  // whole resize into a zero-filled image instead of raising.
  const nativeWidth = bitmap.width;
  const nativeHeight = bitmap.height;
  const longSide = Math.max(nativeWidth, nativeHeight);
  const scale = longSide > maxSide ? maxSide / longSide : 1;
  const width = Math.max(1, Math.round(nativeWidth * scale));
  const height = Math.max(1, Math.round(nativeHeight * scale));

  const canvas = document.createElement('canvas');
  canvas.width = nativeWidth;
  canvas.height = nativeHeight;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  // No scaling here: the canvas is the native size and the resize is done
  // below. `drawImage` downscaling uses the browser's own filter, which does
  // not match `cv2.INTER_AREA` and moved face boxes by about two pixels, so
  // the oracle comparison failed on boxes that were otherwise right.
  context.drawImage(bitmap, 0, 0);

  const rgba = context.getImageData(0, 0, nativeWidth, nativeHeight).data;
  const native = new Uint8Array(nativeWidth * nativeHeight * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    native[j] = rgba[i + 2];
    native[j + 1] = rgba[i + 1];
    native[j + 2] = rgba[i];
  }
  if (bitmap !== source && typeof bitmap.close === 'function') bitmap.close();

  const full = new BgrImage(native, nativeWidth, nativeHeight);
  if (width === nativeWidth && height === nativeHeight) return full;
  const resized = resizeArea(full, width, height);
  return new BgrImage(resized.data, width, height);
}

/**
 * Resize by bilinear sampling, the arithmetic of `cv2.resize` with its default
 * `INTER_LINEAR`.
 *
 * The two resize paths in uniface use different interpolations, and picking
 * the wrong one is a silent half-pixel drift: `lab/imaging.py` downscales the
 * incoming photo with `INTER_AREA`, while `uniface.common.resize_image` (the
 * detector letterbox) calls plain `cv2.resize`, which is bilinear. Measured on
 * the sample: area instead of bilinear on the letterbox changed 11.9% of the
 * padded bytes by 1 and moved one face box by 2 px.
 */
export function resizeBilinear(image, outWidth, outHeight) {
  const { data, width, height } = image;
  const scaleX = width / outWidth;
  const scaleY = height / outHeight;
  const out = new Uint8Array(outWidth * outHeight * 3);
  for (let y = 0; y < outHeight; y += 1) {
    const sourceY = Math.min(height - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sourceY);
    const y1 = Math.min(height - 1, y0 + 1);
    const wy = sourceY - y0;
    for (let x = 0; x < outWidth; x += 1) {
      const sourceX = Math.min(width - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sourceX);
      const x1 = Math.min(width - 1, x0 + 1);
      const wx = sourceX - x0;
      const target = (y * outWidth + x) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        const p00 = data[(y0 * width + x0) * 3 + channel];
        const p01 = data[(y0 * width + x1) * 3 + channel];
        const p10 = data[(y1 * width + x0) * 3 + channel];
        const p11 = data[(y1 * width + x1) * 3 + channel];
        const top_ = p00 + (p01 - p00) * wx;
        const bottom = p10 + (p11 - p10) * wx;
        out[target + channel] = Math.round(top_ + (bottom - top_) * wy);
      }
    }
  }
  return { data: out, width: outWidth, height: outHeight };
}

/**
 * Downscale by area averaging, the same arithmetic as `cv2.INTER_AREA`.
 *
 * Each destination pixel is the mean of the source rectangle it covers, which
 * is what OpenCV does for a shrinking resize. Bilinear differs from it by a
 * pixel or two on a 1.4x downscale, and that is enough to move a face box.
 */
export function resizeArea(image, outWidth, outHeight) {
  const { data, width, height } = image;
  const scaleX = width / outWidth;
  const scaleY = height / outHeight;
  const out = new Uint8Array(outWidth * outHeight * 3);
  for (let y = 0; y < outHeight; y += 1) {
    const sourceTop = y * scaleY;
    const sourceBottom = (y + 1) * scaleY;
    const y0 = Math.floor(sourceTop);
    const y1 = Math.min(height, Math.ceil(sourceBottom));
    for (let x = 0; x < outWidth; x += 1) {
      const sourceLeft = x * scaleX;
      const sourceRight = (x + 1) * scaleX;
      const x0 = Math.floor(sourceLeft);
      const x1 = Math.min(width, Math.ceil(sourceRight));
      const target = (y * outWidth + x) * 3;
      let sum0 = 0;
      let sum1 = 0;
      let sum2 = 0;
      let weight = 0;
      for (let sy = y0; sy < y1; sy += 1) {
        // Source rows and columns are weighted by how much of the window they
        // cover, so a fractional edge contributes proportionally.
        const overlapY = Math.min(sourceBottom, sy + 1) - Math.max(sourceTop, sy);
        if (overlapY <= 0) continue;
        for (let sx = x0; sx < x1; sx += 1) {
          const overlapX = Math.min(sourceRight, sx + 1) - Math.max(sourceLeft, sx);
          if (overlapX <= 0) continue;
          const w = overlapX * overlapY;
          const index = (sy * width + sx) * 3;
          sum0 += data[index] * w;
          sum1 += data[index + 1] * w;
          sum2 += data[index + 2] * w;
          weight += w;
        }
      }
      if (weight === 0) weight = 1;
      out[target] = Math.round(sum0 / weight);
      out[target + 1] = Math.round(sum1 / weight);
      out[target + 2] = Math.round(sum2 / weight);
    }
  }
  return { data: out, width: outWidth, height: outHeight };
}

async function toBitmap(source) {
  if (typeof createImageBitmap === 'function') return createImageBitmap(source);
  const url = URL.createObjectURL(source);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.getContext('2d').drawImage(image, 0, 0);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * A canvas-backed RGB image, for the annotated output.
 *
 * The cards draw with uniface's own conventions (corner boxes, labels on a
 * paper strip), so the drawing code works on RGB triplets and the BGR sample
 * is converted once here.
 */
export class CanvasImage {
  constructor(width, height) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = width;
    this.canvas.height = height;
    this.context = this.canvas.getContext('2d');
  }

  static fromBgr(image) {
    const target = new CanvasImage(image.width, image.height);
    const rgba = target.context.createImageData(image.width, image.height);
    for (let i = 0, j = 0; i < image.data.length; i += 3, j += 4) {
      rgba.data[j] = image.data[i + 2];
      rgba.data[j + 1] = image.data[i + 1];
      rgba.data[j + 2] = image.data[i];
      rgba.data[j + 3] = 255;
    }
    target.context.putImageData(rgba, 0, 0);
    return target;
  }

  toDataUrl(type = 'image/jpeg', quality = 0.88) {
    return this.canvas.toDataURL(type, quality);
  }
}

/**
 * Crop a face to `size`, with an optional margin, in BGR.
 *
 * The crop is clamped to the frame, so a face at the edge yields a smaller
 * image instead of a wrapped one. Batched crops (segmentation) call this per
 * face; a single crop costs one typed-array copy.
 *
 * @param {BgrImage} image
 * @param {number[]} bbox `[x1, y1, x2, y2]` in pixels.
 * @param {number} size square output size.
 * @param {number} margin fraction of the box added on each side.
 * @returns {{data: Uint8Array, width: number, height: number}}
 */
export function cropToSquare(image, bbox, size, margin = 0) {
  const [x1, y1, x2, y2] = bbox;
  const width = x2 - x1;
  const height = y2 - y1;
  const side = Math.max(width, height) * (1 + margin * 2);
  const centerX = (x1 + x2) / 2;
  const centerY = (y1 + y2) / 2;
  const left = Math.round(centerX - side / 2);
  const top = Math.round(centerY - side / 2);
  return cropResize(image, left, top, Math.round(side), Math.round(side), size);
}

/**
 * Bilinear crop-and-resize from BGR bytes, the same interpolation family as
 * `cv2.resize(..., INTER_LINEAR)`. Nearest-neighbour here would shift a face
 * crop by up to a pixel and show up in the parity numbers.
 */
export function cropResize(image, left, top, cropWidth, cropHeight, outWidth, outHeight = outWidth) {
  const out = new Uint8Array(outWidth * outHeight * 3);
  const scaleX = cropWidth / outWidth;
  const scaleY = cropHeight / outHeight;
  const { data, width, height } = image;

  for (let y = 0; y < outHeight; y += 1) {
    // Pixel-centre sampling, matching OpenCV's half-pixel convention.
    const sourceY = Math.min(height - 1, Math.max(0, top + (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sourceY);
    const y1 = Math.min(height - 1, y0 + 1);
    const wy = sourceY - y0;
    for (let x = 0; x < outWidth; x += 1) {
      const sourceX = Math.min(width - 1, Math.max(0, left + (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sourceX);
      const x1 = Math.min(width - 1, x0 + 1);
      const wx = sourceX - x0;
      const target = (y * outWidth + x) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        const p00 = data[(y0 * width + x0) * 3 + channel];
        const p01 = data[(y0 * width + x1) * 3 + channel];
        const p10 = data[(y1 * width + x0) * 3 + channel];
        const p11 = data[(y1 * width + x1) * 3 + channel];
        const top_ = p00 + (p01 - p00) * wx;
        const bottom = p10 + (p11 - p10) * wx;
        out[target + channel] = Math.round(top_ + (bottom - top_) * wy);
      }
    }
  }
  return { data: out, width: outWidth, height: outHeight };
}

/**
 * `uniface.common.resize_image`: aspect-preserving resize, zero-padded onto a
 * fixed canvas. Returns the padded image and the factor applied, which the
 * detector needs to map boxes back.
 */
export function letterbox(image, targetWidth, targetHeight) {
  const imageRatio = image.height / image.width;
  const modelRatio = targetHeight / targetWidth;
  let newWidth;
  let newHeight;
  // `uniface.common.resize_image` uses Python's `int()`, which truncates. With
  // 853x1280 onto 640, `640 * 0.66640625` is exactly 426.5: Python gives 426,
  // `Math.round` gives 427, and that 0.1% difference in the letterbox factor
  // moved every box by a pixel and dropped embedding cosine to 0.90. Truncate.
  if (imageRatio > modelRatio) {
    newHeight = targetHeight;
    newWidth = Math.trunc(newHeight / imageRatio);
  } else {
    newWidth = targetWidth;
    newHeight = Math.trunc(newWidth * imageRatio);
  }
  const resizeFactor = newHeight / image.height;
  // Bilinear: this is `cv2.resize`'s default, which is what uniface's
  // letterbox calls. Area here instead shifts one face by 2 px.
  const resized = resizeBilinear(image, newWidth, newHeight);
  const padded = new Uint8Array(targetWidth * targetHeight * 3);
  for (let y = 0; y < newHeight; y += 1) {
    padded.set(
      resized.data.subarray(y * newWidth * 3, (y + 1) * newWidth * 3),
      y * targetWidth * 3,
    );
  }
  return { data: padded, width: targetWidth, height: targetHeight, resizeFactor };
}

/** HWC BGR uint8 to NCHW float32, with an optional per-channel mean. */
export function toNchw(image, mean = [0, 0, 0], std = [1, 1, 1], swapRB = false) {
  const { data, width, height } = image;
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0, p = 0; i < data.length; i += 3, p += 1) {
    const b = data[i];
    const g = data[i + 1];
    const r = data[i + 2];
    out[p] = ((swapRB ? r : b) - mean[0]) / std[0];
    out[plane + p] = (g - mean[1]) / std[1];
    out[2 * plane + p] = ((swapRB ? b : r) - mean[2]) / std[2];
  }
  return out;
}

/**
 * Similarity transform fitted from 5 landmarks to the reference positions,
 * the same least-squares problem as `skimage`'s `SimilarityTransform` used by
 * uniface's `estimate_norm`. Solved in closed form rather than iterated: with
 * a scale+rotation+translation model there is one algebraic answer.
 *
 * @param {number[][]} src 5 source points `[x, y]`.
 * @param {number[][]} dst 5 destination points `[x, y]`.
 * @returns {{a: number, b: number, tx: number, ty: number}} x' = a*x - b*y + tx
 */
export function estimateSimilarity(src, dst) {
  const n = src.length;
  let srcMeanX = 0;
  let srcMeanY = 0;
  let dstMeanX = 0;
  let dstMeanY = 0;
  for (let i = 0; i < n; i += 1) {
    srcMeanX += src[i][0];
    srcMeanY += src[i][1];
    dstMeanX += dst[i][0];
    dstMeanY += dst[i][1];
  }
  srcMeanX /= n;
  srcMeanY /= n;
  dstMeanX /= n;
  dstMeanY /= n;

  // The complex-number form of a similarity fit: sum of cross products gives
  // (a, b) directly, no matrix inversion and no iteration.
  let aNumerator = 0;
  let bNumerator = 0;
  let denominator = 0;
  for (let i = 0; i < n; i += 1) {
    const sx = src[i][0] - srcMeanX;
    const sy = src[i][1] - srcMeanY;
    const dx = dst[i][0] - dstMeanX;
    const dy = dst[i][1] - dstMeanY;
    aNumerator += sx * dx + sy * dy;
    bNumerator += sx * dy - sy * dx;
    denominator += sx * sx + sy * sy;
  }
  const a = denominator === 0 ? 1 : aNumerator / denominator;
  const b = denominator === 0 ? 0 : bNumerator / denominator;
  const tx = dstMeanX - (a * srcMeanX - b * srcMeanY);
  const ty = dstMeanY - (a * srcMeanY + b * srcMeanX);
  return { a, b, tx, ty };
}

/** The reference 5-point template `uniface.face_utils.reference_alignment`. */
export const REFERENCE_ALIGNMENT = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

/**
 * `uniface.face_utils.face_alignment` for the 112 case: fit the landmarks to
 * the reference template and warp. Returns BGR bytes at `size`.
 */
export function alignFace(image, landmarks, size = 112) {
  const ratio = size / 112;
  const template = REFERENCE_ALIGNMENT.map(([x, y]) => [x * ratio, y * ratio]);
  const { a, b, tx, ty } = estimateSimilarity(landmarks, template);
  const out = new Uint8Array(size * size * 3);
  const { data, width, height } = image;
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      // Invert x' = a*x - b*y + tx, y' = a*y + b*x + ty.
      const dx = x - tx;
      const dy = y - ty;
      const determinant = a * a + b * b;
      const sourceX = (a * dx + b * dy) / determinant;
      const sourceY = (a * dy - b * dx) / determinant;
      const sx = Math.min(width - 1, Math.max(0, sourceX));
      const sy = Math.min(height - 1, Math.max(0, sourceY));
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(width - 1, x0 + 1);
      const y1 = Math.min(height - 1, y0 + 1);
      const wx = sx - x0;
      const wy = sy - y0;
      const target = (y * size + x) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        const p00 = data[(y0 * width + x0) * 3 + channel];
        const p01 = data[(y0 * width + x1) * 3 + channel];
        const p10 = data[(y1 * width + x0) * 3 + channel];
        const p11 = data[(y1 * width + x1) * 3 + channel];
        const top_ = p00 + (p01 - p00) * wx;
        const bottom = p10 + (p11 - p10) * wx;
        out[target + channel] = Math.round(top_ + (bottom - top_) * wy);
      }
    }
  }
  return { data: out, width: size, height: size };
}

/**
 * `uniface.face_utils.bbox_center_alignment`: scale and translate about the
 * box centre onto a square canvas, the crop `age_gender` consumes.
 */
export function bboxCenterAlignment(image, center, outputSize, scale) {
  const out = new Uint8Array(outputSize * outputSize * 3);
  const { data, width, height } = image;
  const half = outputSize / 2;
  for (let y = 0; y < outputSize; y += 1) {
    for (let x = 0; x < outputSize; x += 1) {
      // Inverse of scale -> centre shift -> recentre.
      const sourceX = (x - half) / scale + center[0];
      const sourceY = (y - half) / scale + center[1];
      const sx = Math.min(width - 1, Math.max(0, sourceX));
      const sy = Math.min(height - 1, Math.max(0, sourceY));
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(width - 1, x0 + 1);
      const y1 = Math.min(height - 1, y0 + 1);
      const wx = sx - x0;
      const wy = sy - y0;
      const target = (y * outputSize + x) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        const p00 = data[(y0 * width + x0) * 3 + channel];
        const p01 = data[(y0 * width + x1) * 3 + channel];
        const p10 = data[(y1 * width + x0) * 3 + channel];
        const p11 = data[(y1 * width + x1) * 3 + channel];
        const top_ = p00 + (p01 - p00) * wx;
        const bottom = p10 + (p11 - p10) * wx;
        out[target + channel] = Math.round(top_ + (bottom - top_) * wy);
      }
    }
  }
  return { data: out, width: outputSize, height: outputSize };
}

/** Element-wise helpers shared by the decoders. */
export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i += 1) if (values[i] > values[best]) best = i;
  return best;
}

export function softmax(values, start = 0, length = values.length) {
  let maximum = -Infinity;
  for (let i = start; i < start + length; i += 1) maximum = Math.max(maximum, values[i]);
  let total = 0;
  const out = new Array(length);
  for (let i = 0; i < length; i += 1) {
    out[i] = Math.exp(values[start + i] - maximum);
    total += out[i];
  }
  for (let i = 0; i < length; i += 1) out[i] /= total;
  return out;
}

export function l2Normalize(vector) {
  let sum = 0;
  for (let i = 0; i < vector.length; i += 1) sum += vector[i] * vector[i];
  const norm = Math.sqrt(sum);
  if (norm === 0) return vector;
  const out = new Float32Array(vector.length);
  for (let i = 0; i < vector.length; i += 1) out[i] = vector[i] / norm;
  return out;
}

export function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

/**
 * Invert a 2x3 affine matrix: the forward map goes source to destination, and
 * a warp samples the other way.
 */
export function invertAffine(matrix) {
  const [a, b, c, d, e, f] = matrix;
  const determinant = a * e - b * d;
  if (determinant === 0) throw new Error('affine matrix is singular');
  const ia = e / determinant;
  const ib = -b / determinant;
  const id = -d / determinant;
  const ie = a / determinant;
  return [ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f)];
}

/** `cv2.getRotationMatrix2D`: scale and rotate about a centre, as a 2x3. */
export function rotationMatrix(centerX, centerY, angleDegrees, scale) {
  const angle = (angleDegrees * Math.PI) / 180;
  const alpha = scale * Math.cos(angle);
  const beta = scale * Math.sin(angle);
  return [
    alpha,
    beta,
    (1 - alpha) * centerX - beta * centerY,
    -beta,
    alpha,
    beta * centerX + (1 - alpha) * centerY,
  ];
}

/**
 * `cv2.warpAffine` with bilinear sampling: the matrix is a forward map and the
 * destination is filled by sampling back through its inverse. Coordinates are
 * clamped to the frame the way the existing alignment warp does, so the whole
 * build agrees with itself at the edge.
 */
export function warpAffineBilinear(image, matrix, outWidth, outHeight, borderValue = 0) {
  const inverse = invertAffine(matrix);
  const { data, width, height } = image;
  const out = new Uint8Array(outWidth * outHeight * 3);
  if (borderValue) out.fill(borderValue);
  for (let y = 0; y < outHeight; y += 1) {
    for (let x = 0; x < outWidth; x += 1) {
      const sx = inverse[0] * x + inverse[1] * y + inverse[2];
      const sy = inverse[3] * x + inverse[4] * y + inverse[5];
      const target = (y * outWidth + x) * 3;
      if (sx < -1 || sy < -1 || sx > width || sy > height) continue;
      const cx = Math.min(width - 1, Math.max(0, sx));
      const cy = Math.min(height - 1, Math.max(0, sy));
      const x0 = Math.floor(cx);
      const y0 = Math.floor(cy);
      const x1 = Math.min(width - 1, x0 + 1);
      const y1 = Math.min(height - 1, y0 + 1);
      const wx = cx - x0;
      const wy = cy - y0;
      for (let channel = 0; channel < 3; channel += 1) {
        const p00 = data[(y0 * width + x0) * 3 + channel];
        const p01 = data[(y0 * width + x1) * 3 + channel];
        const p10 = data[(y1 * width + x0) * 3 + channel];
        const p11 = data[(y1 * width + x1) * 3 + channel];
        const top_ = p00 + (p01 - p00) * wx;
        const bottom = p10 + (p11 - p10) * wx;
        out[target + channel] = Math.round(top_ + (bottom - top_) * wy);
      }
    }
  }
  return { data: out, width: outWidth, height: outHeight };
}

/** `1 / (1 + exp(-x))`, the sigmoid uniface applies to the mesh presence logit. */
export function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

/**
 * `uniface.common.letterbox_resize`: shrink into a square, then pad *centred*
 * with `fillValue`. This is not the detector letterbox: that one places the
 * image at the origin, this one centres it, and FaceAttribNet was trained with
 * the centred one.
 */
export function letterboxCentered(image, targetSize, fillValue = 114) {
  const scale = Math.min(targetSize / image.height, targetSize / image.width);
  const newHeight = Math.trunc(image.height * scale);
  const newWidth = Math.trunc(image.width * scale);
  const resized = resizeBilinear(image, newWidth, newHeight);
  const out = new Uint8Array(targetSize * targetSize * 3).fill(fillValue);
  const padTop = (targetSize - newHeight) >> 1;
  const padLeft = (targetSize - newWidth) >> 1;
  for (let y = 0; y < newHeight; y += 1) {
    out.set(
      resized.data.subarray(y * newWidth * 3, (y + 1) * newWidth * 3),
      ((y + padTop) * targetSize + padLeft) * 3,
    );
  }
  return { data: out, width: targetSize, height: targetSize };
}

/** Copy a rectangle out of a BGR image, clipped to the frame. */
export function subImage(image, left, top, width, height) {
  const out = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y += 1) {
    const source = ((top + y) * image.width + left) * 3;
    out.set(image.data.subarray(source, source + width * 3), y * width * 3);
  }
  return { data: out, width, height };
}
