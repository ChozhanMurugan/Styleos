/**
 * catalog.js
 *
 * Loads catalog.json and item_vectors.bin from /public at runtime.
 * catalog.json  → array of { id, name, category, sub, color, price, img }
 * item_vectors.bin → Int8Array, shape [N, D], row-major
 *
 * Falls back to the SYNTHETIC catalog when the real assets are absent,
 * so the prototype runs without any trained model.
 */

import { SYNTHETIC_CATALOG, SYNTHETIC_VECTORS, DIM } from './syntheticData.js'

let _catalog = null
let _vectors = null  // Float32Array [N * D]
let _dim = DIM

export async function loadCatalog() {
  if (_catalog) return { catalog: _catalog, vectors: _vectors, dim: _dim }

  try {
    const [catRes, vecRes] = await Promise.all([
      fetch('/catalog.json'),
      fetch('/item_vectors.bin'),
    ])

    if (!catRes.ok || !vecRes.ok) throw new Error('assets missing')

    _catalog = await catRes.json()
    const buf = await vecRes.arrayBuffer()
    const int8 = new Int8Array(buf)
    _dim = buf.byteLength / _catalog.length

    // Dequantize int8 → float32  (scale = 1/127)
    _vectors = new Float32Array(int8.length)
    for (let i = 0; i < int8.length; i++) _vectors[i] = int8[i] / 127

  } catch {
    console.info('[engine] Real assets not found — using synthetic catalog.')
    _catalog = SYNTHETIC_CATALOG
    _vectors = SYNTHETIC_VECTORS
    _dim = DIM
  }

  return { catalog: _catalog, vectors: _vectors, dim: _dim }
}

export function getItemVector(idx) {
  const v = new Float32Array(_dim)
  for (let d = 0; d < _dim; d++) v[d] = _vectors[idx * _dim + d]
  return v
}
