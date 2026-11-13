// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * The model shelf: fetch on demand, one session per weight, LRU of two.
 *
 * Nothing is fetched until a card asks. The first click on a card pays the
 * download and the session build; later clicks reuse both, and the browser
 * cache makes a reload cheap. Which sessions are resident is shown on the
 * page, because the memory cost is real and the Python lab made the same
 * trade explicit.
 */


export class ModelShelf {
  /**
   * @param {object} options
   * @param {string} options.base where `models/` and `ort/` live.
   * @param {object} options.ort the onnxruntime-web namespace.
   * @param {(state: object) => void} [options.onProgress]
   */
  constructor({ base, ort, onProgress, onEvict }) {
    this.base = base;
    this.ort = ort;
    this.onProgress = onProgress || (() => {});
    this.onEvict = onEvict || (() => {});
    this.sessions = new Map();
    this.loading = new Map();
    this.order = [];
    this.bytesFetched = 0;
    // Three, not two: at 12 cards one click sequence usually wants a detector,
    // an embedding model and one attribute head, and a two-slot shelf evicted
    // the detector between every pair of clicks. Measured cost is on the page
    // in the memory line rather than hidden.
    this.limit = 3;
  }

  setOrtEnvironment() {
    this.ort.env.wasm.wasmPaths = `${this.base}ort/`;
    // 4173 sends no COOP/COEP, so SharedArrayBuffer is absent and threads are
    // not available. Asking for one thread is honest about that rather than
    // letting the runtime warn on every session.
    this.ort.env.wasm.numThreads = 1;
    this.ort.env.logLevel = 'error';
  }

  /** What is resident, oldest first, for the page's status line. */
  resident() {
    return this.order.map((key) => this.sessions.get(key)?.label || key);
  }

  /**
   * A live session for one weight file, fetching it on first use.
   *
   * @param {string} key the cache key, e.g. `retinaface_mnet_v2`.
   * @param {object} spec `{file, bytes, label}` from the card registry.
   * @returns {Promise<{session: object, inputName: string, loadMs: number, fetched: number}>}
   */
  async session(key, spec, { onBytes } = {}) {
    const existing = this.sessions.get(key);
    if (existing) {
      this.touch(key);
      return { ...existing, loadMs: 0, fetched: 0 };
    }
    // Two cards that click at once must share one download, not race.
    if (this.loading.has(key)) return this.loading.get(key);

    const task = this.load(key, spec, onBytes);
    this.loading.set(key, task);
    try {
      return await task;
    } finally {
      this.loading.delete(key);
    }
  }

  async load(key, spec, onBytes) {
    const started = performance.now();
    const url = `${this.base}models/${spec.file}`;
    this.onProgress({ key, phase: 'fetch', loaded: 0, total: spec.bytes, label: spec.label });

    const response = await fetch(url);
    if (!response.ok) throw new Error(`${spec.file}: HTTP ${response.status}`);
    const total = Number(response.headers.get('content-length')) || spec.bytes || 0;
    const body = total > 0 && response.body ? await readWithProgress(response, total, (loaded) => {
      this.bytesFetched = loaded;
      this.onProgress({ key, phase: 'fetch', loaded, total, label: spec.label });
      if (onBytes) onBytes(loaded, total);
    }) : new Uint8Array(await response.arrayBuffer());

    this.onProgress({ key, phase: 'compile', loaded: body.length, total: body.length, label: spec.label });
    const session = await this.ort.InferenceSession.create(body, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    // The graph's own spatial size, read from metadata rather than hardcoded:
    // FaceMesh is 192, PIPNet 256, the 106-point head 192, and one shared
    // constant would silently mis-scale two of them.
    const inputMeta = session.inputMetadata ? session.inputMetadata[0] : null;
    const dims = inputMeta && inputMeta.dimensions ? inputMeta.dimensions : [];
    const inputSize = typeof dims[2] === 'number' && dims[2] > 0 ? dims[2] : 0;
    const entry = {
      session,
      inputName: session.inputNames[0],
      outputNames: session.outputNames,
      inputSize,
      label: spec.label,
      bytes: body.length,
      loadMs: performance.now() - started,
      fetched: body.length,
    };
    this.sessions.set(key, entry);
    this.touch(key);
    this.evict();
    return entry;
  }

  touch(key) {
    this.order = this.order.filter((existing) => existing !== key);
    this.order.push(key);
  }

  evict() {
    while (this.order.length > this.limit) {
      const dropped = this.order.shift();
      const entry = this.sessions.get(dropped);
      // Releasing the session releases its wasm heap; the bytes stay in the
      // browser's HTTP cache, so a second use refetches nothing over the wire.
      if (entry?.session?.release) entry.session.release();
      this.sessions.delete(dropped);
      // Say it out loud. Silently dropping a 49 MB session and reloading it on
      // the next click looks like a hang, and the user cannot tell that apart
      // from a broken card.
      if (entry) this.onEvict({ key: dropped, label: entry.label, bytes: entry.bytes });
    }
  }

  /** Bytes of the sessions currently resident, for the memory line. */
  residentBytes() {
    let total = 0;
    for (const key of this.order) total += this.sessions.get(key)?.bytes || 0;
    return total;
  }
}

/** Read a response body as bytes, reporting progress as chunks arrive. */
async function readWithProgress(response, total, onChunk) {
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onChunk(loaded);
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

/** Human-readable bytes, for the progress line. */
export function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
