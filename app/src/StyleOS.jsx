/**
 * StyleOS.jsx — the "shopping operating system" shell.
 *
 * Layout
 * ┌─────────────────────────────────────────────────────────────────────┐
 * │  OS title bar                                          [● ● ●]      │
 * ├──────────────────────────┬──────────────────┬──────────────────────┤
 * │                          │  AQUA orb +      │  Recommendations     │
 * │    The Rack (catalog)    │  telemetry        │  top-K results       │
 * │                          │                  │                      │
 * ├──────────────────────────┴──────────────────┴──────────────────────┤
 * │                    Taste Map (full-width)                           │
 * ├─────────────────────────────────────────────────────────────────────┤
 * │  Dock: Mood slider τ + engine mode badge                            │
 * └─────────────────────────────────────────────────────────────────────┘
 */
import React, {
  useState, useEffect, useCallback, useRef, useDeferredValue,
} from 'react'

import {
  loadCatalog, getItemVector, buildUserVector, topK,
  softmaxPerplexity, loadUserTower, getSyntheticUmap,
} from './engine/index.js'

import Rack            from './components/Rack.jsx'
import Recommendations from './components/Recommendations.jsx'
import TasteMap        from './components/TasteMap.jsx'
import MoodSlider      from './components/MoodSlider.jsx'
import { TAU_DEF }     from './components/MoodSlider.jsx'
import AquaOrb         from './components/AquaOrb.jsx'

const TOP_K = 12

export default function StyleOS() {
  // ── Engine state ────────────────────────────────────────────────────
  const [catalog,    setCatalog]    = useState([])
  const [vectors,    setVectors]    = useState(null)   // Float32Array
  const [dim,        setDim]        = useState(16)
  const [umapCoords, setUmapCoords] = useState(null)
  const [onnxSession,setOnnxSession]= useState(null)
  const [engineReady,setEngineReady]= useState(false)

  // ── UI state ────────────────────────────────────────────────────────
  const [picked,     setPicked]     = useState([])
  const [tau,        setTau]        = useState(TAU_DEF)
  const [filter,     setFilter]     = useState(null)
  const [results,    setResults]    = useState([])
  const [computing,  setComputing]  = useState(false)
  const [perplexity, setPerplexity] = useState(null)
  const [pearlCoord, setPearlCoord] = useState(null)

  const deferredPicked = useDeferredValue(picked)
  const deferredTau    = useDeferredValue(tau)

  // ── Load engine on mount ────────────────────────────────────────────
  useEffect(() => {
    async function init() {
      const [{ catalog: cat, vectors: vecs, dim: d }, session] = await Promise.all([
        loadCatalog(),
        loadUserTower(),
      ])
      setCatalog(cat)
      setVectors(vecs)
      setDim(d)
      setOnnxSession(session)

      // UMAP coords — try real file first, fall back to synthetic
      try {
        const res = await fetch('/umap_coords.json')
        if (res.ok) {
          setUmapCoords(await res.json())
        } else {
          throw new Error('no file')
        }
      } catch {
        setUmapCoords(getSyntheticUmap())
      }

      setEngineReady(true)
    }
    init()
  }, [])

  // ── Recompute recommendations when picks or τ change ───────────────
  const computeRef = useRef(0)

  useEffect(() => {
    if (!engineReady || !vectors) return

    const run = ++computeRef.current
    setComputing(true)

    async function compute() {
      const pickedVecs = deferredPicked.map(item => {
        const idx = catalog.findIndex(c => c.id === item.id)
        return idx >= 0 ? getItemVector(idx) : null
      }).filter(Boolean)

      const userVec = await buildUserVector(pickedVecs, onnxSession, dim)

      if (run !== computeRef.current) return  // stale

      const pickedIds = new Set(deferredPicked.map(i => i.id))
      const recs = topK(userVec, vectors, catalog, TOP_K, deferredTau, pickedIds)
      const plex = softmaxPerplexity(recs)

      setResults(recs)
      setPerplexity(plex)

      // Pearl position: mean UMAP of picked items (or result centroid)
      if (umapCoords) {
        const positions = deferredPicked
          .map(item => umapCoords[item.id])
          .filter(Boolean)
        if (positions.length) {
          const x = positions.reduce((s, p) => s + p[0], 0) / positions.length
          const y = positions.reduce((s, p) => s + p[1], 0) / positions.length
          setPearlCoord([x, y])
        }
      }

      setComputing(false)
    }

    compute()
  }, [deferredPicked, deferredTau, engineReady, vectors, catalog, dim, onnxSession, umapCoords])

  // ── Toggle picked item ──────────────────────────────────────────────
  const handleToggle = useCallback(item => {
    setPicked(prev => {
      const already = prev.find(p => p.id === item.id)
      return already ? prev.filter(p => p.id !== item.id) : [...prev, item]
    })
  }, [])

  // ── Mode badge ──────────────────────────────────────────────────────
  const modeBadge = onnxSession ? 'ONNX' : 'prototype'

  return (
    <div className="os-shell" role="main">
      {/* ── Title bar ──────────────────────────────────────────── */}
      <header className="os-titlebar glass" aria-label="StyleOS title bar">
        <div className="os-titlebar__controls" aria-hidden="true">
          <span className="os-btn os-btn--close" />
          <span className="os-btn os-btn--min" />
          <span className="os-btn os-btn--max" />
        </div>
        <div className="os-titlebar__title">
          <span className="os-titlebar__logo">StyleOS</span>
          <span className="micro os-titlebar__subtitle">Aqua Edition — Two-Tower Fashion Recommender</span>
        </div>
        <div className="os-titlebar__right">
          <span className={`os-badge ${engineReady ? 'ready' : 'loading'}`}>
            {engineReady ? `${modeBadge} ✓` : 'loading…'}
          </span>
        </div>
      </header>

      {/* ── Main content ───────────────────────────────────────── */}
      <div className="os-content">
        {/* Left: Rack */}
        <aside className="os-panel os-panel--rack glass" aria-label="The Rack">
          <Rack
            catalog={catalog}
            picked={picked}
            onToggle={handleToggle}
            filter={filter}
            onFilterChange={setFilter}
          />
        </aside>

        {/* Center: AQUA orb */}
        <aside className="os-panel os-panel--aqua glass" aria-label="AQUA assistant">
          <AquaOrb
            computing={computing}
            picked={picked}
            results={results}
            tau={tau}
          />
        </aside>

        {/* Right: Recommendations */}
        <section className="os-panel os-panel--recs glass" aria-label="Recommendations">
          <Recommendations
            results={results}
            loading={computing && picked.length > 0}
            picked={picked}
          />
        </section>
      </div>

      {/* ── Taste Map ──────────────────────────────────────────── */}
      <section className="os-tastemap glass" aria-label="Taste Map">
        <TasteMap
          catalog={catalog}
          umapCoords={umapCoords}
          results={results}
          pearlCoord={pearlCoord}
        />
      </section>

      {/* ── Dock ───────────────────────────────────────────────── */}
      <footer className="os-dock glass" aria-label="Dock">
        <MoodSlider
          tau={tau}
          onChange={setTau}
          perplexity={perplexity}
        />

        <div className="os-dock__info">
          <span className="micro">Engine</span>
          <span className="mono os-dock__detail">
            {catalog.length} items · d={dim} · K={TOP_K}
          </span>
          <span className="mono os-dock__detail" style={{ opacity:.5, fontSize:9 }}>
            InfoNCE · logQ debiasing · in-browser cosine retrieval
          </span>
        </div>

        <div className="os-dock__links">
          <a
            href="https://github.com/ChozhanMurugan/styleos"
            target="_blank"
            rel="noopener noreferrer"
            className="btn-aqua"
          >GitHub</a>
        </div>
      </footer>

      <style>{`
        .os-shell {
          width: 100vw;
          height: 100vh;
          display: flex;
          flex-direction: column;
          overflow: hidden;
          padding: 12px;
          gap: 8px;
          background: transparent;
        }

        /* ── Title bar ─────────────────────── */
        .os-titlebar {
          display: flex;
          align-items: center;
          gap: 12px;
          padding: 8px 14px;
          border-radius: var(--r-os);
          flex-shrink: 0;
          height: 42px;
        }
        .os-titlebar__controls {
          display: flex;
          gap: 6px;
          flex-shrink: 0;
        }
        .os-btn {
          width: 12px; height: 12px;
          border-radius: 50%;
          display: inline-block;
        }
        .os-btn--close { background: #ff5f57; }
        .os-btn--min   { background: #febc2e; }
        .os-btn--max   { background: #28c840; }
        .os-titlebar__title {
          flex: 1;
          display: flex;
          align-items: baseline;
          gap: 10px;
        }
        .os-titlebar__logo {
          font-size: 15px;
          font-weight: 700;
          letter-spacing: .04em;
          color: var(--ink);
        }
        .os-titlebar__subtitle { font-size: 9px; opacity:.6; }
        .os-titlebar__right { flex-shrink: 0; }
        .os-badge {
          font-family: var(--font-mono);
          font-size: 10px;
          padding: 3px 10px;
          border-radius: 999px;
          border: 1px solid rgba(14,165,200,.35);
        }
        .os-badge.ready   { background: rgba(123,192,67,.2); color: #3a7a10; }
        .os-badge.loading { background: rgba(127,212,245,.2); color: var(--accent); }

        /* ── Main content ──────────────────── */
        .os-content {
          display: grid;
          grid-template-columns: 1fr 180px 1fr;
          gap: 8px;
          flex: 1;
          min-height: 0;
          overflow: hidden;
        }
        .os-panel {
          border-radius: var(--r-panel);
          overflow: hidden;
          display: flex;
          flex-direction: column;
        }
        .os-panel--rack  { }
        .os-panel--aqua  { overflow: auto; }
        .os-panel--recs  { }

        /* ── Taste Map ─────────────────────── */
        .os-tastemap {
          border-radius: var(--r-panel);
          overflow: hidden;
          flex-shrink: 0;
          height: 200px;
        }

        /* ── Dock ──────────────────────────── */
        .os-dock {
          display: flex;
          align-items: center;
          gap: 20px;
          padding: 8px 20px;
          border-radius: var(--r-os);
          flex-shrink: 0;
        }
        .os-dock__info {
          flex: 1;
          display: flex;
          flex-direction: column;
          gap: 2px;
        }
        .os-dock__detail {
          font-size: 10px;
          color: var(--ink);
        }
        .os-dock__links {
          flex-shrink: 0;
        }

        /* ── Responsive ────────────────────── */
        @media (max-width: 768px) {
          .os-shell { padding: 8px; gap: 6px; }
          .os-content {
            grid-template-columns: 1fr;
            grid-template-rows: 1fr auto 1fr;
          }
          .os-panel--aqua { flex-direction: row; }
          .os-tastemap { height: 140px; }
        }
      `}</style>
    </div>
  )
}
