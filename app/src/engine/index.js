/**
 * index.js — engine public surface
 */
export { loadCatalog, getItemVector } from './catalog.js'
export { buildUserVector, l2Norm }    from './pooling.js'
export { topK, softmaxPerplexity }    from './retrieval.js'
export { loadUserTower }              from './onnxLoader.js'
export { getSyntheticUmap }           from './syntheticData.js'
