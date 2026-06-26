/**
 * syntheticData.js
 *
 * A curated 48-item synthetic style-space catalog, each item represented
 * as a unit vector in d=16 dims (hand-crafted clusters).
 * Swapped out for real H&M embeddings after training.
 */

export const DIM = 16

// ── helpers ──────────────────────────────────────────────────────────────────
function norm(v) {
  const sq = v.reduce((s, x) => s + x * x, 0)
  const inv = 1 / Math.sqrt(sq)
  return v.map(x => x * inv)
}

function randVec(seed) {
  // Deterministic LCG so the synthetic catalog is stable across reloads
  let s = seed | 0
  const v = []
  for (let i = 0; i < DIM; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) | 0
    v.push(((s >> 16) & 0xffff) / 32767.5 - 1)
  }
  return norm(v)
}

// ── cluster centroids (hand-chosen to spread the sphere) ─────────────────────
const CLUSTERS = {
  minimal:   norm([1,1,0,0,-1,0,0,0, 0,0, 0, 0, 0, 0, 0, 0]),
  streetwear:norm([0,0,1,1, 0,1,0,0, 0,0,-1, 0, 0, 0, 0, 0]),
  feminine:  norm([0,-1,0,0,1,0,1,0, 0,0, 0, 1, 0, 0, 0, 0]),
  athletic:  norm([0,0,-1,0,0,0,0,1, 1,0, 0, 0, 1, 0, 0, 0]),
  formal:    norm([-1,0,0,1,0,0,0,0, 0,1, 0, 0, 0, 1, 0, 0]),
  boho:      norm([0,1,0,-1,0,0,1,0, 0,0, 1, 0, 0, 0, 1, 0]),
}

function blend(centroid, seed, strength = 0.6) {
  const r = randVec(seed)
  return norm(centroid.map((c, i) => c * strength + r[i] * (1 - strength)))
}

// ── catalog definition ────────────────────────────────────────────────────────
const RAW = [
  // Minimal
  { id:'m1', name:'White Linen Shirt',    category:'Tops',    sub:'Shirts',   color:'White',  price:39, cluster:'minimal',  seed:1 },
  { id:'m2', name:'Straight Leg Chinos',  category:'Bottoms', sub:'Trousers', color:'Sand',   price:55, cluster:'minimal',  seed:2 },
  { id:'m3', name:'Crew Neck Tee',        category:'Tops',    sub:'T-Shirts', color:'White',  price:19, cluster:'minimal',  seed:3 },
  { id:'m4', name:'Tailored Shorts',      category:'Bottoms', sub:'Shorts',   color:'Stone',  price:45, cluster:'minimal',  seed:4 },
  { id:'m5', name:'Minimal Canvas Bag',   category:'Bags',    sub:'Totes',    color:'Beige',  price:29, cluster:'minimal',  seed:5 },
  { id:'m6', name:'White Sneakers',       category:'Shoes',   sub:'Sneakers', color:'White',  price:89, cluster:'minimal',  seed:6 },
  { id:'m7', name:'Cotton Overshirt',     category:'Tops',    sub:'Shirts',   color:'Ecru',   price:65, cluster:'minimal',  seed:7 },
  { id:'m8', name:'Slim Trousers',        category:'Bottoms', sub:'Trousers', color:'Black',  price:79, cluster:'minimal',  seed:8 },
  // Streetwear
  { id:'s1', name:'Graphic Hoodie',       category:'Tops',    sub:'Hoodies',  color:'Grey',   price:69, cluster:'streetwear',seed:11},
  { id:'s2', name:'Cargo Pants',          category:'Bottoms', sub:'Trousers', color:'Olive',  price:85, cluster:'streetwear',seed:12},
  { id:'s3', name:'Chunky Sneakers',      category:'Shoes',   sub:'Sneakers', color:'Multi',  price:129,cluster:'streetwear',seed:13},
  { id:'s4', name:'Bomber Jacket',        category:'Outerwear',sub:'Jackets', color:'Black',  price:149,cluster:'streetwear',seed:14},
  { id:'s5', name:'Cap',                  category:'Accessories',sub:'Hats',  color:'Black',  price:25, cluster:'streetwear',seed:15},
  { id:'s6', name:'Oversized Tee',        category:'Tops',    sub:'T-Shirts', color:'Washed', price:35, cluster:'streetwear',seed:16},
  { id:'s7', name:'Track Pants',          category:'Bottoms', sub:'Joggers',  color:'Navy',   price:59, cluster:'streetwear',seed:17},
  { id:'s8', name:'Utility Vest',         category:'Tops',    sub:'Vests',    color:'Khaki',  price:79, cluster:'streetwear',seed:18},
  // Feminine
  { id:'f1', name:'Floral Midi Dress',    category:'Dresses', sub:'Midi',     color:'Rose',   price:89, cluster:'feminine',  seed:21},
  { id:'f2', name:'Lace Blouse',          category:'Tops',    sub:'Blouses',  color:'Cream',  price:59, cluster:'feminine',  seed:22},
  { id:'f3', name:'Wrap Skirt',           category:'Bottoms', sub:'Skirts',   color:'Terracotta',price:55,cluster:'feminine',seed:23},
  { id:'f4', name:'Strappy Heels',        category:'Shoes',   sub:'Heels',    color:'Nude',   price:109,cluster:'feminine',  seed:24},
  { id:'f5', name:'Pearl Earrings',       category:'Accessories',sub:'Jewellery',color:'White',price:19,cluster:'feminine',  seed:25},
  { id:'f6', name:'Puff Sleeve Top',      category:'Tops',    sub:'Blouses',  color:'Lilac',  price:49, cluster:'feminine',  seed:26},
  { id:'f7', name:'Satin Slip Dress',     category:'Dresses', sub:'Mini',     color:'Champagne',price:99,cluster:'feminine', seed:27},
  { id:'f8', name:'Platform Sandals',     category:'Shoes',   sub:'Sandals',  color:'Tan',    price:79, cluster:'feminine',  seed:28},
  // Athletic
  { id:'a1', name:'Seamless Sports Bra',  category:'Sportswear',sub:'Tops',   color:'Teal',   price:39, cluster:'athletic',  seed:31},
  { id:'a2', name:'Leggings',             category:'Sportswear',sub:'Bottoms',color:'Black',  price:59, cluster:'athletic',  seed:32},
  { id:'a3', name:'Running Jacket',       category:'Sportswear',sub:'Jackets',color:'Neon',   price:119,cluster:'athletic',  seed:33},
  { id:'a4', name:'Trail Runners',        category:'Shoes',   sub:'Running',  color:'Grey',   price:139,cluster:'athletic',  seed:34},
  { id:'a5', name:'Sports Shorts',        category:'Sportswear',sub:'Bottoms',color:'Navy',   price:35, cluster:'athletic',  seed:35},
  { id:'a6', name:'Gym Bag',              category:'Bags',    sub:'Duffels',  color:'Black',  price:49, cluster:'athletic',  seed:36},
  { id:'a7', name:'Compression Top',      category:'Sportswear',sub:'Tops',   color:'Charcoal',price:45,cluster:'athletic',  seed:37},
  { id:'a8', name:'Cycling Shorts',       category:'Sportswear',sub:'Bottoms',color:'Black',  price:55, cluster:'athletic',  seed:38},
  // Formal
  { id:'fo1',name:'Blazer',               category:'Outerwear',sub:'Blazers', color:'Navy',   price:199,cluster:'formal',    seed:41},
  { id:'fo2',name:'Dress Shirt',          category:'Tops',    sub:'Shirts',   color:'White',  price:79, cluster:'formal',    seed:42},
  { id:'fo3',name:'Slim Trousers',        category:'Bottoms', sub:'Trousers', color:'Charcoal',price:99,cluster:'formal',    seed:43},
  { id:'fo4',name:'Oxford Shoes',         category:'Shoes',   sub:'Formal',   color:'Black',  price:189,cluster:'formal',    seed:44},
  { id:'fo5',name:'Silk Tie',             category:'Accessories',sub:'Ties',  color:'Burgundy',price:39,cluster:'formal',    seed:45},
  { id:'fo6',name:'Briefcase',            category:'Bags',    sub:'Briefcases',color:'Brown', price:159,cluster:'formal',    seed:46},
  { id:'fo7',name:'Wool Coat',            category:'Outerwear',sub:'Coats',   color:'Camel',  price:299,cluster:'formal',    seed:47},
  { id:'fo8',name:'Loafers',              category:'Shoes',   sub:'Formal',   color:'Tan',    price:149,cluster:'formal',    seed:48},
  // Boho
  { id:'b1', name:'Embroidered Blouse',   category:'Tops',    sub:'Blouses',  color:'White',  price:65, cluster:'boho',      seed:51},
  { id:'b2', name:'Maxi Skirt',           category:'Bottoms', sub:'Skirts',   color:'Ochre',  price:75, cluster:'boho',      seed:52},
  { id:'b3', name:'Raffia Tote',          category:'Bags',    sub:'Totes',    color:'Natural',price:45, cluster:'boho',      seed:53},
  { id:'b4', name:'Suede Ankle Boots',    category:'Shoes',   sub:'Boots',    color:'Tan',    price:139,cluster:'boho',      seed:54},
  { id:'b5', name:'Layered Necklace',     category:'Accessories',sub:'Jewellery',color:'Gold',price:29, cluster:'boho',      seed:55},
  { id:'b6', name:'Kimono Cardigan',      category:'Tops',    sub:'Cardigans',color:'Print',  price:89, cluster:'boho',      seed:56},
  { id:'b7', name:'Linen Trousers',       category:'Bottoms', sub:'Trousers', color:'Rust',   price:69, cluster:'boho',      seed:57},
  { id:'b8', name:'Woven Belt',           category:'Accessories',sub:'Belts', color:'Multi',  price:19, cluster:'boho',      seed:58},
]

// Build Float32 vector store
const vec32 = new Float32Array(RAW.length * DIM)
RAW.forEach(({ cluster, seed }, i) => {
  const v = blend(CLUSTERS[cluster], seed)
  for (let d = 0; d < DIM; d++) vec32[i * DIM + d] = v[d]
})

export const SYNTHETIC_CATALOG = RAW.map(({ cluster, seed, ...item }) => ({
  ...item,
  img: null,  // replaced with real thumbnails post-training
}))

export const SYNTHETIC_VECTORS = vec32

// 2-D UMAP-style coords computed analytically via PCA (for the Taste Map)
// Real deployment reads /umap_coords.json produced by 05_export.ipynb
export function getSyntheticUmap() {
  const coords = {}
  const clusterPos = {
    minimal:   [ 0.15,  0.20],
    streetwear:[-0.30,  0.25],
    feminine:  [ 0.35, -0.20],
    athletic:  [-0.20, -0.30],
    formal:    [-0.10,  0.40],
    boho:      [ 0.30,  0.10],
  }
  RAW.forEach(({ id, cluster, seed }) => {
    // Small jitter
    let s = (seed * 1664525 + 1013904223) | 0
    const jx = (((s >> 16) & 0xffff) / 65535 - 0.5) * 0.18
    s = (Math.imul(s, 1664525) + 1013904223) | 0
    const jy = (((s >> 16) & 0xffff) / 65535 - 0.5) * 0.18
    const [cx, cy] = clusterPos[cluster]
    coords[id] = [cx + jx, cy + jy]
  })
  return coords
}
