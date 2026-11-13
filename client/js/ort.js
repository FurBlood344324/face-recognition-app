// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * The onnxruntime-web namespace, as an ES module.
 *
 * The vendored `ort.min.js` is a UMD bundle that assigns a global `ort`, not
 * an ES module, so `import ... from './ort.min.js'` fails without saying why
 * (a module script that throws while resolving leaves the page silent). The
 * page loads the bundle with a classic tag before this file, and everything
 * else imports from here, so there is one way to reach the runtime.
 */

const ort = globalThis.ort;

if (!ort) {
  throw new Error(
    'onnxruntime-web did not load: vendor/ort.min.js must be included as a classic script before the module',
  );
}

export default ort;
export const env = ort.env;
export const Tensor = ort.Tensor;
export const InferenceSession = ort.InferenceSession;
