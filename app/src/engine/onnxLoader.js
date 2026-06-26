/**
 * onnxLoader.js
 *
 * Lazily loads the user-tower ONNX model from /public/user_tower.onnx.
 * Returns null silently when the asset is absent (prototype mode).
 */

let _session = null
let _attempted = false

export async function loadUserTower() {
  if (_attempted) return _session
  _attempted = true

  try {
    const ort = await import('onnxruntime-web')
    // Point the WASM backend at the CDN copy (avoids bundling 3 MB of WASM)
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/'
    _session = await ort.InferenceSession.create('/user_tower.onnx', {
      executionProviders: ['wasm'],
    })
    console.info('[engine] user_tower.onnx loaded ✓')
  } catch {
    console.info('[engine] user_tower.onnx not found — prototype (mean-pool) mode.')
    _session = null
  }

  return _session
}
