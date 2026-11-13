// Copyright 2025-2026 the yuz authors -- MIT. Ported from uniface.
//
// Licensed under the MIT License.

/**
 * `uniface.stores.FAISS`, in the browser.
 *
 * uniface's store is `faiss.IndexFlatIP` plus a metadata list: an exact,
 * brute-force inner-product index. Vectors must already be L2-normalised, so
 * inner product is cosine. Real FAISS does not run in a page, but IndexFlatIP
 * is only this loop, so the port is the same algorithm and gives the same
 * answers, not an approximation.
 *
 * Semantics copied from `uniface/stores/faiss.py`:
 *  - `add` appends one vector and one metadata object, in step.
 *  - `search` returns the single best match; the match is accepted only when
 *    `similarity > threshold` (strict), otherwise `metadata` is null but the
 *    similarity is still returned. An empty index gives `{null, 0}`.
 *  - `remove(key, value)` drops every entry whose `metadata[key] === value`,
 *    keeps survivors in order, and returns how many went. The count is the
 *    proof of removal: a key that matches nothing returns 0.
 *  - `save`/`load` persist index and metadata together; `load` is false when
 *    nothing was stored.
 */
export class VectorStore {
  /** @param {{embeddingSize?: number}} [options] */
  constructor({ embeddingSize = 512 } = {}) {
    this.embeddingSize = embeddingSize;
    this.data = new Float32Array(0);   // contiguous, row-major: ntotal x embeddingSize
    this.metadata = [];
  }

  get size() { return this.metadata.length; }

  /** Grow the buffer by doubling, so a bulk import is not quadratic. */
  _reserve(rows) {
    const need = rows * this.embeddingSize;
    if (this.data.length >= need) return;
    const grown = new Float32Array(Math.max(need, this.data.length * 2));
    grown.set(this.data);
    this.data = grown;
  }

  /** @param {Float32Array|number[]} embedding L2-normalised. @param {object} metadata JSON-serialisable. */
  add(embedding, metadata) {
    if (embedding.length !== this.embeddingSize) {
      throw new Error(`embedding is ${embedding.length}-d, store is ${this.embeddingSize}-d`);
    }
    this._reserve(this.metadata.length + 1);
    this.data.set(embedding, this.metadata.length * this.embeddingSize);
    this.metadata.push(metadata);
  }

  /**
   * Best match for one query: `IndexFlatIP.search(vec, 1)` then the threshold.
   * @returns {{metadata: object|null, similarity: number, index: number}}
   */
  search(embedding, threshold = 0.4) {
    const n = this.metadata.length;
    if (n === 0) return { metadata: null, similarity: 0, index: -1 };
    const d = this.embeddingSize;
    const rows = this.data;
    let best = -Infinity;
    let at = -1;
    for (let i = 0; i < n; i += 1) {
      let s = 0;
      const base = i * d;
      for (let j = 0; j < d; j += 1) s += rows[base + j] * embedding[j];
      if (s > best) { best = s; at = i; }
    }
    return best > threshold
      ? { metadata: this.metadata[at], similarity: best, index: at }
      : { metadata: null, similarity: best, index: at };
  }

  /** @returns {number} how many entries were removed (0 when nothing matched). */
  remove(key, value) {
    const d = this.embeddingSize;
    const keep = [];
    for (let i = 0; i < this.metadata.length; i += 1) {
      if (this.metadata[i][key] !== value) keep.push(i);
    }
    const removed = this.metadata.length - keep.length;
    if (removed === 0) return 0;
    const next = new Float32Array(keep.length * d);
    keep.forEach((from, to) => next.set(this.data.subarray(from * d, (from + 1) * d), to * d));
    this.data = next;
    this.metadata = keep.map((i) => this.metadata[i]);
    return removed;
  }

  clear() {
    this.data = new Float32Array(0);
    this.metadata = [];
  }

  /** Structured-clone friendly: IndexedDB stores the typed array as is. */
  toJSON() {
    return {
      embeddingSize: this.embeddingSize,
      vectors: this.data.slice(0, this.metadata.length * this.embeddingSize),
      metadata: this.metadata,
    };
  }

  /** @returns {boolean} false when the payload is empty or does not fit this store. */
  load(payload) {
    if (!payload || !payload.vectors || !Array.isArray(payload.metadata)) return false;
    if (payload.embeddingSize !== this.embeddingSize) return false;
    if (payload.vectors.length !== payload.metadata.length * this.embeddingSize) {
      throw new Error('vector store payload: vector count does not match metadata count');
    }
    this.data = Float32Array.from(payload.vectors);
    this.metadata = payload.metadata.slice();
    return true;
  }

  toString() {
    return `VectorStore(embeddingSize=${this.embeddingSize}, vectors=${this.size})`;
  }
}
