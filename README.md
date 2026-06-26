# StyleOS — Two-Tower Fashion Recommender

> **Thesis:** We learn two embedding functions — a user tower and an item tower — that map heterogeneous features onto a shared unit hypersphere, trained with a contrastive objective that is a provable lower bound on the mutual information $I(\text{user};\text{item})$. We then precompute item vectors and serve top-$K$ retrieval entirely in the browser, wrapped in a Frutiger-Aero "shopping OS" whose assistant, **AQUA**, *is* the engine.

One idea — *a learned spherical geometry where closeness means relevance* — runs from the loss function all the way to the serving layer.

**[→ Live demo](#)** · [Training notebooks](training/) · [App source](app/src/)

---

## The math (five areas, each tied to a concrete component)

### 1. Information theory → the loss

Training uses InfoNCE / sampled softmax. With $N$ positive pairs in a batch:

$$\mathcal{L}_{\text{NCE}} = -\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(s(u_i,v_i)/\tau)}{\sum_{j}\exp(s(u_i,v_j)/\tau)}$$

This **maximises a lower bound on mutual information**:

$$I(\text{user};\text{item}) \;\ge\; \log N - \mathcal{L}_{\text{NCE}}$$

*Implementation:* [`training/src/losses.py`](training/src/losses.py) — `InfoNCELoss`, `mutual_info_lower_bound`

### 2. Probability / importance sampling → debiasing

In-batch negatives oversample popular items. The **logQ correction** subtracts the log-sampling-probability from each logit:

$$s'(u_i,v_j) = s(u_i,v_j) - \log Q(v_j)$$

(Yi et al., 2019)  
*Implementation:* `compute_log_q()` in [`losses.py`](training/src/losses.py)

### 3. Geometry / potential theory → analysis

Contrastive learning decomposes into **alignment** and **uniformity** (Wang & Isola, 2020):

$$\mathcal{L}_{\text{align}}(u,v) = \mathbb{E}\left[-2\,u \cdot v\right]$$
$$\mathcal{L}_{\text{unif}}(z) = \log\mathbb{E}\left[\exp(-2\|z_i - z_j\|^2)\right]$$

Both are tracked during training; see [04_geometry.ipynb](training/04_geometry.ipynb) for the curves.

### 4. Directional statistics → interpretation

L2-normalised embeddings with a dot product define a **von Mises–Fisher** model on $S^{d-1}$; temperature maps to concentration $\kappa \approx 1/\tau$.  
*This is the math behind the Mood slider:* low $\tau$ → high $\kappa$ → Focused. High $\tau$ → low $\kappa$ → Exploratory.

### 5. Linear algebra → the baseline

A linear ID-only two-tower *is* matrix factorisation. By **Eckart–Young–Mirsky**, the optimal rank-$d$ factorisation is truncated SVD. We ship MF as the baseline ([02_baseline_mf.ipynb](training/02_baseline_mf.ipynb)) and show the neural towers beating it.

---

## Architecture

```
        USER TOWER                     ITEM TOWER
 ┌───────────────────────┐     ┌───────────────────────┐
 │ hist items → pool     │(1°) │ item_id → embed       │
 │ demographics → embed  │(∅)  │ category → embed      │
 └──────────┬────────────┘     │ price → log-scale     │
            │ concat           │ text → projection     │
            ▼                  └──────────┬────────────┘
        MLP [256→128→d]                   │ concat
            │                             ▼
       L2 normalize → u ∈ Sᵈ⁻¹    MLP [256→128→d]
            └──────────────────┐ ┌───── L2 normalize → v ∈ Sᵈ⁻¹
                               ▼ ▼
                     score(u,v) = uᵀv / τ
```

---

## In-browser serving (no backend)

The host cannot run PyTorch. A two-tower model is built for this:

- **Item embeddings are precomputed.** ~2K items at $d=64$, int8-quantised → **< 128 KB**.
- **The user tower is a tiny MLP** exported to ONNX, run client-side via `onnxruntime-web`.
- **Retrieval is brute-force cosine in JavaScript** — instant for a few thousand items.

```
OFFLINE (Kaggle, PyTorch)          BROWSER (recruiter's device)
─────────────────────────          ──────────────────────────────
train two-tower on H&M    ──►      load item_vectors.bin + catalog.json
  → item_vectors.bin (int8)        load user_tower.onnx (onnxruntime-web)
  → user_tower.onnx                session picks → pool → user tower → u
  → umap_coords.json               cosine(u, all items) → top-K
  → ~2K product thumbnails         render recommendations + taste map
```

**Result:** no backend, no cold starts, $0 hosting, and the trained network runs live in the visitor's browser.

---

## Dataset

**H&M Personalized Fashion Recommendations** ([Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data))
- ~1.3M customers, ~105K articles, ~31M transactions over 2 years
- Customer metadata + article metadata + text descriptions + product images

*Used under competition terms as an educational portfolio piece. Only a small curated image subset is hosted.*

**Critical: temporal split, never random.** Train on the past; validate/test on a held-out future window.

---

## Results

| Model | Recall@10 | NDCG@10 | MAP@10 | Coverage |
|---|---|---|---|---|
| MF baseline (SVD) | — | — | — | — |
| Neural two-tower | — | — | — | — |

*(Fill in after training. See [`04_geometry.ipynb`](training/04_geometry.ipynb) for geometry plots.)*

---

## Repository structure

```
styleos/
├── README.md               ← you are here
├── training/               ← runs on Kaggle / Colab
│   ├── 01_eda.ipynb
│   ├── 02_baseline_mf.ipynb
│   ├── 03_two_tower.ipynb
│   ├── 04_geometry.ipynb
│   └── 05_export.ipynb
│   └── src/
│       ├── data.py         ← temporal split, HMDataset, LabelEncoder
│       ├── towers.py       ← UserTower, ItemTower, MatrixFactorisation
│       ├── losses.py       ← InfoNCELoss, logQ, alignment/uniformity
│       ├── train.py        ← training loop
│       ├── evaluate.py     ← Recall/NDCG/MAP@K, coverage, novelty
│       └── export.py       ← item_vectors.bin, ONNX, UMAP
└── app/                    ← Vite + React → Render Static Site
    ├── public/
    │   ├── item_vectors.bin
    │   ├── catalog.json
    │   ├── umap_coords.json
    │   ├── user_tower.onnx
    │   └── thumbs/
    └── src/
        ├── StyleOS.jsx     ← OS shell, state orchestration
        ├── engine/         ← catalog, pooling, retrieval, ONNX loader
        └── components/     ← Rack, Recommendations, TasteMap, MoodSlider, AquaOrb
```

---

## Running locally

```bash
# App (prototype mode — no model needed)
cd app
npm install
npm run dev
# → http://localhost:5173

# Training (Kaggle recommended — free T4 GPU, dataset pre-mounted)
# Open training/03_two_tower.ipynb in a Kaggle Notebook
```

## Deploy to Render Static Site

1. Push to GitHub.
2. Render → New → Static Site → connect repo.
3. Build command: `cd app && npm install && npm run build`
4. Publish directory: `app/dist`
5. That's it. Free tier, CDN-backed, never spins down.

---

## References

- Oord, Li, Vinyals (2018) — *Contrastive Predictive Coding* (InfoNCE)
- Poole et al. (2019) — *On Variational Bounds of Mutual Information*
- Yi et al. (2019) — *Sampling-Bias-Corrected Neural Modeling* (logQ)
- Wang & Isola (2020) — *Alignment and Uniformity on the Hypersphere*
- Covington, Adams, Sargin (2016) — *Deep Neural Networks for YouTube Recommendations*
- Li et al. (2019) — *Multi-Interest Network with Dynamic Routing* (MIND)
- Schnabel et al. (2016) — *Recommendations as Treatments* (IPW)
- Krichene & Rendle (2020) — *On Sampled Metrics for Item Recommendation*
