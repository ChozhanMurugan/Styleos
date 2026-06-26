# StyleOS — Two-Tower Fashion Recommender

> **Thesis:** We learn two embedding functions — a user tower and an item tower — that map heterogeneous features onto a shared unit hypersphere, trained with a contrastive objective that is a provable lower bound on the mutual information $I(\text{user};\text{item})$. We then precompute item vectors and serve top-$K$ retrieval entirely in the browser, wrapped in a Frutiger-Aero "shopping OS" whose assistant, **AQUA**, *is* the engine.

One idea — *a learned spherical geometry where closeness means relevance* — runs from the loss function all the way to the serving layer.

**[→ Live demo](#)** · [Training notebooks](training/) · [App source](app/src/)

---

## What is this, in plain language?

StyleOS is a **fashion recommendation system that runs entirely in your browser** — no
server, no backend, no cold starts. It's dressed up as a playful Frutiger-Aero "shopping
operating system" with an assistant called **AQUA**.

The interesting part is *how* it works:

1. **Offline (on Kaggle, with PyTorch)** we train a *two-tower* neural network on real H&M
   shopping data. One tower turns a shopper (their purchase history + demographics) into a
   point on a sphere; the other turns each product into a point on the same sphere.
   The model learns to place a shopper *near* the products they'll like.
2. **We then "bake" the results**: every product's position is precomputed and saved as a
   tiny binary file, and the (small) shopper-tower is exported to ONNX.
3. **In the browser**, when a visitor clicks a few products, JavaScript pools those into a
   "taste vector", runs the shopper-tower with `onnxruntime-web`, and finds the nearest
   products by cosine similarity — instantly, on their own device.

So the same idea — *a learned geometry where "close" means "relevant"* — runs from the
loss function all the way to the pixels. The sections below explain the math and the
engineering; if you just want to run it, jump to [Running locally](#running-locally) or
[Training on Kaggle](#training-on-kaggle-step-by-step).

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
# App (prototype mode — runs on synthetic data, no trained model needed)
cd app
npm install
npm run dev
# → http://localhost:5173
```

The app ships with a synthetic-data fallback (`app/src/engine/syntheticData.js`), so it
runs and looks complete **before** you've trained anything. Once you've trained and
exported the real assets (below), drop them into `app/public/` and the app uses them
automatically.

---

## Training on Kaggle (step by step)

Training is done on **Kaggle** because it provides a free T4 GPU and the H&M dataset is
already hosted there. The notebooks are designed to run top-to-bottom in order.

### One-time setup

1. **Add the competition data.** In a new Kaggle Notebook → *Add Input* → search
   **"H&M Personalized Fashion Recommendations"** → add the competition dataset.
2. **Upload the training source as a Kaggle Dataset.** The notebooks import from a
   `src/` package. Zip the `training/src/` folder and upload it as a private Dataset named
   **`styleos-src`** (use forward-slash paths inside the zip):
   ```bash
   # from the repo root, on your machine:
   python -c "import zipfile,os; s='training/src'; z=zipfile.ZipFile('styleos-src.zip','w',zipfile.ZIP_DEFLATED); [z.write(os.path.join(r,f),'src/'+os.path.relpath(os.path.join(r,f),s).replace(os.sep,'/')) for r,d,fs in os.walk(s) for f in fs]; z.close()"
   ```
   Then *Add Input* → *Your Datasets* → `styleos-src`.
3. **Enable the GPU.** Notebook settings → Accelerator → **GPU T4** (or P100).

> **Note on Kaggle paths:** inputs mount under a nested layout, e.g.
> `/kaggle/input/competitions/h-and-m-personalized-fashion-recommendations/` and
> `/kaggle/input/datasets/<username>/styleos-src/src/`. The first cell of each notebook
> auto-resolves these and force-refreshes the `src/` package, so just run it as-is.

### Run the notebooks in order

| Notebook | What it does | Output |
|---|---|---|
| `01_eda.ipynb` | Exploratory data analysis | (plots) |
| `02_baseline_mf.ipynb` | SVD matrix-factorisation baseline | `mf_metrics.json` |
| `03_two_tower.ipynb` | **Main two-tower training loop** | `checkpoint_epoch*.pt`, `train_history.json`, `nn_metrics.json` |
| `04_geometry.ipynb` | Alignment/uniformity curves, UMAP | geometry plots, `umap_coords.json` |
| `05_export.ipynb` | Export browser assets | `item_vectors.bin`, `catalog.json`, `umap_coords.json`, `user_tower.onnx` |

### After training — wire the model into the app

1. Download the four export assets from `05_export.ipynb`'s output.
2. Place them in `app/public/`:
   - `item_vectors.bin`
   - `catalog.json`
   - `umap_coords.json`
   - `user_tower.onnx`
3. Add product thumbnails to `app/public/thumbs/` as `<article_id>.jpg`.
4. Restart `npm run dev` — the app now serves real recommendations.

### Iterating on `src/` code

If you change anything under `training/src/`, rebuild the zip (command above), upload it
as a **new version** of the `styleos-src` dataset, then **restart the Kaggle kernel** and
re-run the first cell so the fresh code is picked up.

---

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
