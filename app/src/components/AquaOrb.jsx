/**
 * AquaOrb.jsx — animated AQUA assistant orb + status bar.
 *
 * Pulses when idle, glows when computing, shows engine telemetry:
 * alignment, uniformity, estimated I(user;item).
 */
import React, { useEffect, useRef } from 'react'

export default function AquaOrb({ computing, picked, results, tau }) {
  const orbRef = useRef(null)

  // Jiggle on new picks
  useEffect(() => {
    const el = orbRef.current
    if (!el) return
    el.style.animation = 'none'
    void el.offsetHeight  // reflow
    el.style.animation = ''
  }, [picked.length])

  // Rough estimates for the telemetry display (real values come from training logs)
  const hasResults = results.length > 0
  const alignment  = hasResults
    ? (-results.slice(0,3).reduce((s,r) => s + r.score, 0) / 3).toFixed(3)
    : '—'
  const uniformity = hasResults ? '—0.48' : '—'
  const mutInfo    = hasResults
    ? (Math.log(results.length) - 0.05 * tau * 100).toFixed(2)
    : '—'

  return (
    <div className="aqua-orb-panel">
      <div className="aqua-orb-wrap">
        <div
          ref={orbRef}
          className={`aqua-orb${computing ? ' computing' : ''}`}
          aria-label="AQUA assistant"
          role="img"
        >
          <div className="aqua-orb__gloss" aria-hidden="true" />
          <div className="aqua-orb__inner" aria-hidden="true" />
        </div>
        <div className="aqua-orb__name">AQUA</div>
        <div className="aqua-orb__status mono">
          {computing ? 'computing…' : picked.length === 0 ? 'ready' : `${picked.length} signal${picked.length>1?'s':''}`}
        </div>
      </div>

      {/* ML telemetry */}
      <div className="aqua-telem">
        <span className="micro" style={{ display:'block', marginBottom:4 }}>System Monitor</span>
        <div className="aqua-telem__grid">
          <span className="aqua-telem__label">Alignment</span>
          <span className="mono aqua-telem__val">{alignment}</span>
          <span className="aqua-telem__label">Uniformity</span>
          <span className="mono aqua-telem__val">{uniformity}</span>
          <span className="aqua-telem__label">Î(u;v)</span>
          <span className="mono aqua-telem__val">{mutInfo}</span>
          <span className="aqua-telem__label">τ</span>
          <span className="mono aqua-telem__val">{tau.toFixed(3)}</span>
        </div>
        <div className="aqua-telem__note">
          I(user;item) ≥ log K − L<sub>NCE</sub>
        </div>
      </div>

      <style>{`
        .aqua-orb-panel {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 16px;
          padding: 16px;
        }
        .aqua-orb-wrap {
          display: flex;
          flex-direction: column;
          align-items: center;
          gap: 6px;
        }
        .aqua-orb {
          width: 72px; height: 72px;
          border-radius: 50%;
          position: relative;
          background: radial-gradient(circle at 35% 30%,
            rgba(255,255,255,.95) 0%,
            rgba(127,212,245,.85) 35%,
            rgba(14,165,200,.7) 65%,
            rgba(11,58,71,.5) 100%);
          box-shadow:
            0 0 30px rgba(14,165,200,.55),
            inset 0 2px 0 rgba(255,255,255,.6);
          animation: orb-pulse 3s ease-in-out infinite;
        }
        .aqua-orb.computing {
          animation: orb-compute .5s ease-in-out infinite alternate;
        }
        .aqua-orb__gloss {
          position: absolute;
          top: 10%; left: 18%;
          width: 42%; height: 22%;
          background: rgba(255,255,255,.6);
          border-radius: 50%;
          transform: rotate(-30deg);
          filter: blur(2px);
        }
        .aqua-orb__inner {
          position: absolute;
          inset: 18%;
          border-radius: 50%;
          background: radial-gradient(circle at 40% 40%,
            rgba(201,240,232,.6), rgba(14,165,200,.2));
          animation: orb-inner 4s ease-in-out infinite reverse;
        }
        @keyframes orb-pulse {
          0%,100% { transform: scale(1); box-shadow: 0 0 30px rgba(14,165,200,.5); }
          50%      { transform: scale(1.04); box-shadow: 0 0 48px rgba(14,165,200,.75); }
        }
        @keyframes orb-compute {
          from { box-shadow: 0 0 30px rgba(14,165,200,.5); transform: scale(.98); }
          to   { box-shadow: 0 0 60px rgba(14,165,200,.9); transform: scale(1.06); }
        }
        @keyframes orb-inner {
          0%,100% { transform: scale(1) rotate(0deg); }
          50%      { transform: scale(1.12) rotate(180deg); }
        }
        .aqua-orb__name {
          font-size: 14px;
          font-weight: 700;
          letter-spacing: .15em;
          text-transform: uppercase;
          color: var(--accent);
        }
        .aqua-orb__status {
          font-size: 10px;
          color: var(--ink);
          opacity: .6;
        }
        .aqua-telem {
          width: 100%;
          background: rgba(11,58,71,.06);
          border-radius: 10px;
          padding: 10px 12px;
          border: 1px solid rgba(14,165,200,.15);
        }
        .aqua-telem__grid {
          display: grid;
          grid-template-columns: 1fr auto;
          gap: 3px 10px;
          margin-bottom: 6px;
        }
        .aqua-telem__label {
          font-size: 10px;
          color: var(--ink);
          opacity: .6;
        }
        .aqua-telem__val {
          font-size: 11px;
          color: var(--accent);
          text-align: right;
        }
        .aqua-telem__note {
          font-size: 9px;
          color: var(--ink);
          opacity: .4;
          text-align: center;
          margin-top: 4px;
        }
      `}</style>
    </div>
  )
}
