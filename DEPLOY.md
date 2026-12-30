# Deploying Miasma (Render Free + Vercel — 100% Free, No Credit Card)

This repository is configured for **Split Cloud Deployment** at **$0/month**:
- **Backend (FastAPI + 70 XGBoost models):** **Render Free** (`512 MB` RAM, `750 hrs/month`, native Docker via `render.yaml`, no credit card needed)
- **Frontend (React + Vite):** **Vercel** (Global static CDN, HTTPS out of the box)

---

## How Miasma Fits Safely in Render's `512 MB` Free RAM
- **35 India-12 models** (`39.58 MB` on disk) stay warm in RAM at startup (`~220 MB` base footprint).
- **35 Global-122 models** (`158.40 MB` on disk) load on demand through a bounded **LRU cache** (`MODEL_LOADING_MODE=lazy`, `GLOBAL_MODEL_CACHE_SIZE=7` in `Dockerfile` & `render.yaml`) whenever someone searches outside India — keeping all `70` models available while capping RAM around **`~270–310 MB`** (`< 512 MB`).
- *(Note: Render Free spins down after 15 minutes with no visitors and wakes up in ~45–50s on the first request.)*

---

## Deployment Files in Repo
- [render.yaml](render.yaml) — One-click Render Blueprint (`runtime: docker`, `plan: free`, `healthCheckPath: /`, `PORT=10000`, `MODEL_LOADING_MODE=lazy`).
- [Dockerfile](Dockerfile) — Lean `python:3.11-slim` runtime (`libgomp1`, non-root `uid 1000`, single `--workers 1` async loop, `OMP_NUM_THREADS=1`).
- [.dockerignore](.dockerignore) — Excludes `frontend_react/`, `colab/`, training CSVs, and `~172 MB` of offline benchmarks (keeps only `fair_2x2_showdown.csv` & `cpcb_cache.json`).
- [frontend_react/vercel.json](frontend_react/vercel.json) — Configures SPA routing and immutable asset caching on Vercel.

---

## Step 1 — Commit & Push to GitHub

*(Git LFS `.gitattributes` was intentionally removed and the staging index reset so Render pulls real `.joblib` binaries instead of LFS pointers.)*

Create an empty repository on GitHub (e.g. `https://github.com/<YOU>/miasma.git`), then run in `Miasa/`:

```bash
git add .
git commit -m "Deploy-ready Miasma: Render 512MB lazy LRU + Vercel"
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

---

## Step 2 — Deploy the Backend on Render (Do This First)

1. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Blueprint** (or **Web Service**).
2. Connect your GitHub account and select your `miasma` repository — Render automatically reads [render.yaml](render.yaml)!
3. When prompted for the `sync: false` secrets/vars (copy API keys from your local `.env` — never commit `.env`):
   - `WAQI_API_TOKEN` = *(from `.env`)*
   - `OPENAQ_API_KEY` = *(from `.env`)*
   - `DATA_GOV_IN_API_KEY` = *(from `.env`)*
   - `CORS_ORIGINS` = `http://localhost:5173` *(you will update this in Step 4 after Vercel gives your live URL)*
4. Also update `NOMINATIM_USER_AGENT` if desired (e.g., `MiasmaAir/2.2 (https://github.com/<YOU>/miasma)`).
5. Click **Apply / Deploy** and wait for the Docker build to finish (~3–4 min).
6. Open your Render URL (`https://<your-service>.onrender.com/`) and confirm you see:
   `"status": "ok"`, `"loaded_models": 35`, `"global_loaded_models": 35`.

---

## Step 3 — Deploy the Frontend on Vercel

1. Go to [vercel.com/new](https://vercel.com/new) and **Import** your `miasma` GitHub repository.
2. Configure **Build & Development Settings**:
   - **Root Directory:** `frontend_react` *(click Edit and select `frontend_react`)*
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Open **Environment Variables** **BEFORE** clicking Deploy and add:
   - **Name:** `VITE_API_URL`
   - **Value:** `https://<your-service>.onrender.com` *(exact Render URL, NO trailing `/`)*
4. Click **Deploy** and copy your live Vercel URL (e.g. `https://miasma-air.vercel.app`).

---

## Step 4 — Wire CORS & Verify Live Production App

1. Return to Render **Dashboard → `miasma-api` → Environment**.
2. Update **`CORS_ORIGINS`** to include your exact Vercel domain (no trailing `/`):
   ```text
   https://miasma-air.vercel.app,http://localhost:5173
   ```
3. Save changes (Render restarts cleanly in ~15–20s).
4. Open `https://miasma-air.vercel.app` in an Incognito browser window and verify:
   - Header shows green **`70 Models`**
   - Searching **Delhi** (India-12) and **Tokyo** or **London** (Global-122 lazy LRU) returns live 8-day forecasts
   - **Air Map**, **Stations**, and **CleanPath (`Worli → BKC`)** all load cleanly.
