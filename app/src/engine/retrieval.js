/**
 * retrieval.js
 *
 * Brute-force cosine nearest-neighbour search over the item catalog.
 * At d=64 with ~2 K items this completes in <2 ms on any device — no FAISS needed.
 *
 * API
 *   topK(userVec, vectors, catalog, k, tau, excludeIds?)
 *   → [{ item, score, pct }]   sorted best-first
 *
 * The temperature τ is applied as  score = dot(u, v) / τ  before softmax,
 * matching the InfoNCE training objective and the vMF interpretation (κ ≈ 1/τ).
 * We return raw dot scores *and* softmax probabilities (pct) so the UI can
 * display live perplexity (effective candidates = exp(H)).
 */

export function topK(userVec, vectors, catalog, k = 12, tau = 0.07, excludeIds = new Set()) {
  const D = userVec.length
  const N = catalog.length

  const scores = new Float32Array(N)
  let maxS = -Infinity

  for (let i = 0; i < N; i++) {
    if (excludeIds.has(catalog[i].id)) { scores[i] = -Infinity; continue }
    let dot = 0
    for (let d = 0; d < D; d++) dot += userVec[d] * vectors[i * D + d]
    scores[i] = dot / tau
    if (scores[i] > maxS) maxS = scores[i]
  }

  // Numerically stable softmax for pct
  let expSum = 0
  const expScores = new Float32Array(N)
  for (let i = 0; i < N; i++) {
    if (!isFinite(scores[i])) { expScores[i] = 0; continue }
    expScores[i] = Math.exp(scores[i] - maxS)
    expSum += expScores[i]
  }

  // Gather top-K by dot score
  const indices = Array.from({ length: N }, (_, i) => i)
    .filter(i => isFinite(scores[i]))
    .sort((a, b) => scores[b] - scores[a])
    .slice(0, k)

  return indices.map(i => ({
    item: catalog[i],
    score: scores[i] * tau,          // un-temperature'd dot product
    pct:  (expScores[i] / expSum) * 100,
  }))
}

/**
 * Soft-max perplexity = exp(Shannon entropy of the distribution).
 * Measures effective candidates — surfaced on the τ slider.
 */
export function softmaxPerplexity(results) {
  const probs = results.map(r => r.pct / 100).filter(p => p > 0)
  const H = -probs.reduce((s, p) => s + p * Math.log(p + 1e-12), 0)
  return Math.exp(H)
}
