/**
 * TasteMap.jsx — the signature visualisation.
 *
 * A 2-D embedding map where:
 *  - Item bubbles are plotted at their UMAP coordinates.
 *  - The "pearl" (user vector) glides to its position.
 *  - Top-K recommendations are tethered to the pearl with glowing lines.
 *
 * In prototype mode, positions come from getSyntheticUmap().
 * Post-training, /public/umap_coords.json is loaded (same shape: {id: [x,y]}).
 */
import React, { useRef, useEffect, useCallback } from 'react'

const PAD   = 28     // canvas padding
const PEARL = 10     // pearl radius
const ITEM  = 5      // item bubble radius
const REC   = 8      // highlighted recommendation radius

function worldToCanvas(x, y, W, H) {
  // umap coords are in roughly [-0.6, 0.6]; map to canvas
  return [
    PAD + ((x + 0.7) / 1.4) * (W - 2 * PAD),
    PAD + ((y + 0.7) / 1.4) * (H - 2 * PAD),
  ]
}

function getCategoryColor(cat) {
  const map = {
    Tops:'#7FD4F5', Bottoms:'#7BC043', Dresses:'#F5A8C8',
    Outerwear:'#F5C87F', Shoes:'#C8A8F5', Bags:'#F5E07F',
    Sportswear:'#A8F5D4', Accessories:'#F5A87F',
  }
  return map[cat] ?? '#C9F0E8'
}

export default function TasteMap({ catalog, umapCoords, results, pearlCoord }) {
  const canvasRef = useRef(null)

  const draw = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas || !umapCoords) return
    const ctx = canvas.getContext('2d')
    const W = canvas.width
    const H = canvas.height

    ctx.clearRect(0, 0, W, H)

    const recIds = new Set(results.map(r => r.item.id))

    // ── Background bloom ──────────────────────────────────────────
    const grd = ctx.createRadialGradient(W/2, H/2, 0, W/2, H/2, W * 0.45)
    grd.addColorStop(0, 'rgba(14,165,200,.08)')
    grd.addColorStop(1, 'rgba(14,165,200,0)')
    ctx.fillStyle = grd
    ctx.fillRect(0, 0, W, H)

    // ── Item bubbles ──────────────────────────────────────────────
    catalog.forEach(item => {
      const pos = umapCoords[item.id]
      if (!pos) return
      const [cx, cy] = worldToCanvas(pos[0], pos[1], W, H)
      const isRec = recIds.has(item.id)
      const r = isRec ? REC : ITEM
      const col = getCategoryColor(item.category)

      ctx.beginPath()
      ctx.arc(cx, cy, r, 0, Math.PI * 2)
      ctx.fillStyle = isRec ? col : col + '88'
      ctx.fill()

      if (isRec) {
        ctx.strokeStyle = 'rgba(255,255,255,.8)'
        ctx.lineWidth = 1.5
        ctx.stroke()
      }
    })

    // ── Tether lines from pearl to recs ───────────────────────────
    if (pearlCoord) {
      const [px, py] = worldToCanvas(pearlCoord[0], pearlCoord[1], W, H)
      results.forEach((r, i) => {
        const pos = umapCoords[r.item.id]
        if (!pos) return
        const [ix, iy] = worldToCanvas(pos[0], pos[1], W, H)
        const alpha = Math.max(0.08, 0.5 - i * 0.04)
        ctx.beginPath()
        ctx.moveTo(px, py)
        ctx.lineTo(ix, iy)
        ctx.strokeStyle = `rgba(14,165,200,${alpha})`
        ctx.lineWidth = 1.5
        ctx.setLineDash([4, 4])
        ctx.stroke()
        ctx.setLineDash([])
      })

      // ── Pearl ─────────────────────────────────────────────────────
      const gPearl = ctx.createRadialGradient(px - 3, py - 3, 1, px, py, PEARL + 4)
      gPearl.addColorStop(0,   'rgba(255,255,255,.95)')
      gPearl.addColorStop(0.4, 'rgba(127,212,245,.85)')
      gPearl.addColorStop(1,   'rgba(14,165,200,.6)')
      ctx.beginPath()
      ctx.arc(px, py, PEARL, 0, Math.PI * 2)
      ctx.fillStyle = gPearl
      ctx.fill()
      ctx.strokeStyle = 'rgba(255,255,255,.9)'
      ctx.lineWidth = 2
      ctx.stroke()

      // Outer glow
      const gGlow = ctx.createRadialGradient(px, py, PEARL, px, py, PEARL + 14)
      gGlow.addColorStop(0, 'rgba(14,165,200,.3)')
      gGlow.addColorStop(1, 'rgba(14,165,200,0)')
      ctx.beginPath()
      ctx.arc(px, py, PEARL + 14, 0, Math.PI * 2)
      ctx.fillStyle = gGlow
      ctx.fill()
    }
  }, [catalog, umapCoords, results, pearlCoord])

  useEffect(() => {
    draw()
  }, [draw])

  // Resize observer
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ro = new ResizeObserver(() => {
      const { width, height } = canvas.parentElement.getBoundingClientRect()
      canvas.width  = Math.round(width)
      canvas.height = Math.round(height)
      draw()
    })
    ro.observe(canvas.parentElement)
    return () => ro.disconnect()
  }, [draw])

  return (
    <section className="taste-map" aria-label="Taste Map — embedding space visualisation">
      <div className="taste-map__header">
        <span className="micro">Taste Map</span>
        <span className="taste-map__legend">
          {['Tops','Bottoms','Dresses','Shoes','Bags'].map(cat => (
            <span key={cat} className="taste-map__legend-dot">
              <span style={{ background: getCategoryColor(cat), width:8, height:8, borderRadius:'50%', display:'inline-block', marginRight:3 }} />
              {cat}
            </span>
          ))}
        </span>
      </div>
      <div className="taste-map__canvas-wrap">
        <canvas ref={canvasRef} aria-hidden="true" />
        {!umapCoords && (
          <div className="taste-map__placeholder">
            <span className="mono" style={{ opacity:.4, fontSize:12 }}>
              Pick items to render the Taste Map
            </span>
          </div>
        )}
      </div>

      <style>{`
        .taste-map {
          display: flex;
          flex-direction: column;
          height: 100%;
        }
        .taste-map__header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 10px 14px 8px;
          border-bottom: 1px solid rgba(127,212,245,.3);
          flex-shrink: 0;
        }
        .taste-map__legend {
          display: flex;
          gap: 10px;
          align-items: center;
          flex-wrap: wrap;
        }
        .taste-map__legend-dot {
          display: flex;
          align-items: center;
          font-size: 10px;
          color: var(--ink);
          opacity: .7;
        }
        .taste-map__canvas-wrap {
          flex: 1;
          position: relative;
          overflow: hidden;
        }
        .taste-map__canvas-wrap canvas {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
        }
        .taste-map__placeholder {
          position: absolute;
          inset: 0;
          display: flex;
          align-items: center;
          justify-content: center;
        }
      `}</style>
    </section>
  )
}
