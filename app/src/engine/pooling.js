/**
 * pooling.js
 *
 * User-tower input: pool item embeddings from session picks, then run
 * through the user-tower MLP (ONNX).  Falls back to plain mean-pooling
 * when the ONNX model is absent (prototype mode).
 *
 * API
 *   buildUserVector(pickedVectors, onnxSession?)  → Float32Array [D]
 *   l2Norm(v)                                     → Float32Array [D]  (in-place safe)
 */

export function l2Norm(v) {
  let sq = 0
  for (let i = 0; i < v.length; i++) sq += v[i] * v[i]
  const inv = 1 / (Math.sqrt(sq) + 1e-9)
  const out = new Float32Array(v.length)
  for (let i = 0; i < v.length; i++) out[i] = v[i] * inv
  return out
}

/** Plain mean-pool of an array of Float32Arrays, then L2-normalize. */
function meanPool(vecs) {
  const D = vecs[0].length
  const out = new Float32Array(D)
  for (const v of vecs) for (let d = 0; d < D; d++) out[d] += v[d]
  for (let d = 0; d < D; d++) out[d] /= vecs.length
  return l2Norm(out)
}

/**
 * Build the user query vector from the current session picks.
 *
 * @param {Float32Array[]} pickedVectors  – item embeddings the user tapped
 * @param {object|null}    session        – onnxruntime-web InferenceSession (optional)
 * @param {number}         dim            – embedding dimension
 * @returns {Float32Array}
 */
export async function buildUserVector(pickedVectors, session, dim) {
  if (!pickedVectors.length) {
    // Return the zero vector (will give uniform cosine scores)
    return new Float32Array(dim)
  }

  // Pool picks → fixed-size input regardless of session length
  const pooled = meanPool(pickedVectors)

  if (!session) {
    // Prototype mode: pooled mean IS the user vector
    return pooled
  }

  // Real mode: run the trained user-tower MLP
  try {
    const { Tensor } = await import('onnxruntime-web')
    const input = new Tensor('float32', pooled, [1, dim])
    const result = await session.run({ user_history: input })
    const raw = result.user_embedding.data  // Float32Array
    return l2Norm(raw)
  } catch (err) {
    console.warn('[engine] ONNX inference failed, falling back to mean pool:', err)
    return pooled
  }
}
